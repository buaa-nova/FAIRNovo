"""Training and testing functionality for the de novo peptide sequencing
model."""

import glob
import hashlib
import logging
import os
import posixpath
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Iterable, List, Optional, Union

import lightning.pytorch as pl
import numpy as np
import torch
from ..depthcharge.data.hdf5 import SpectrumIndex, AnnotatedSpectrumIndex
from lightning.pytorch.strategies import DDPStrategy
from lightning.pytorch.callbacks import ModelCheckpoint

from ..config import Config
from ..data import ms_io
from ..denovo.dataloaders import DeNovoDataModule
from ..denovo.model import Spec2Pep

logger = logging.getLogger("fairnovo")

# Enable TensorFloat-32 (TF32) on supported hardware (Ampere+ GPUs).
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# Set high precision for float32 matrix multiplications (PyTorch 2.0+).
torch.set_float32_matmul_precision("high")


class ModelRunner:
    """A class to run FAIRNovo models.

    Parameters
    ----------
    config : Config object
        The FAIRNovo configuration.
    model_filename : str, optional
        The model filename is required for eval and de novo modes,
        but not for training a model from scratch.
    """

    def __init__(
        self,
        config: Config,
        model_filename: Optional[str] = None,
    ) -> None:
        """Initialize a ModelRunner"""
        self.config = config
        self.model_filename = model_filename

        # Initialized later:
        self.tmp_dir = None
        self.trainer = None
        self.model = None
        self.loaders = None
        self.writer = None

        # Configure checkpoints.
        if config.save_top_k is not None:
            if config.calculate_precision:
                self.callbacks = [
                    # Primary: track peptide precision (the actual target metric).
                    ModelCheckpoint(
                        dirpath=config.model_save_folder_path,
                        monitor="Peptide precision at coverage=1",
                        mode="max",
                        save_top_k=config.save_top_k,
                        filename="best-precision-{epoch}-{step}",
                    ),
                    # Secondary: also keep best by loss for intermediate checkpointing
                    # when calculate_precision is expensive or infrequent.
                    ModelCheckpoint(
                        dirpath=config.model_save_folder_path,
                        monitor="valid_CELoss",
                        mode="min",
                        save_top_k=2,
                        filename="best-loss-{epoch}-{step}",
                    ),
                ]
            else:
                self.callbacks = [
                    # Loss-only runs do not log peptide precision.
                    ModelCheckpoint(
                        dirpath=config.model_save_folder_path,
                        monitor="valid_CELoss",
                        mode="min",
                        save_top_k=config.save_top_k,
                        filename="best-loss-{epoch}-{step}",
                    ),
                ]
        else:
            self.callbacks = None

    @staticmethod
    def _load_encoder_from_checkpoint(
        model: Spec2Pep,
        checkpoint_path: str,
    ) -> None:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        state_dict = checkpoint.get("state_dict", checkpoint)
        encoder_state = {
            key.removeprefix("encoder."): value
            for key, value in state_dict.items()
            if key.startswith("encoder.")
        }
        if not encoder_state:
            raise RuntimeError(
                f"No encoder.* weights found in {checkpoint_path}"
            )
        missing, unexpected = model.encoder.load_state_dict(
            encoder_state,
            strict=False,
        )
        if missing or unexpected:
            logger.warning(
                "Encoder init from %s had missing=%s unexpected=%s",
                checkpoint_path,
                missing,
                unexpected,
            )
        else:
            logger.info("Initialized encoder from %s", checkpoint_path)

    def __enter__(self):
        """Enter the context manager"""
        self.tmp_dir = tempfile.TemporaryDirectory(dir=self.config.tmp_dir)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Cleanup on exit"""
        self.tmp_dir.cleanup()
        self.tmp_dir = None
        if self.writer is not None:
            self.writer.save()

    def train(
        self,
        train_peak_path: Iterable[str],
        valid_peak_path: Iterable[str],
    ) -> None:
        """Train the FAIRNovo model.

        Parameters
        ----------
        train_peak_path : iterable of str
            The path to the MS data files for training.
        valid_peak_path : iterable of str
            The path to the MS data files for validation.

        Returns
        -------
        self
        """
        self.initialize_trainer(train=True)
        self.initialize_model(train=True)

        train_index = self._get_index(train_peak_path, True, "training")
        logger.info("Training index: %s", train_index.path)
        if (
            self.config.dump_hdf5
            and pl.utilities.rank_zero.rank_zero_only.rank == 0
        ):
            logger.info("train_index:%s", train_index.path)
            # # 计算目标路径
            destination_path = posixpath.join(
                self.config.hdf5_dir, posixpath.basename(train_index.path)
            )
            try:
                shutil.copy(train_index.path, destination_path)  # 复制文件
                logger.info("File copied to: %s", destination_path)
            except Exception as e:
                logger.error("Failed to copy file: %s", str(e))

        valid_index = self._get_index(valid_peak_path, True, "validation")
        logger.info("valid_index:%s", valid_index.path)
        if (
            self.config.dump_hdf5
            and pl.utilities.rank_zero.rank_zero_only.rank == 0
        ):
            # 计算目标路径
            destination_path = posixpath.join(
                self.config.hdf5_dir, posixpath.basename(valid_index.path)
            )
            try:
                shutil.copy(valid_index.path, destination_path)  # 复制文件
                logger.info("File copied to: %s", destination_path)
            except Exception as e:
                logger.error("Failed to copy file: %s", str(e))
        self.initialize_data_module(train_index, valid_index)
        self.loaders.setup()
        if self.config.force_load_from_checkpoint:
            ckpt_path = None
        else:
            ckpt_path = self.model_filename

        self.trainer.fit(
            self.model,
            self.loaders.train_dataloader(),
            self.loaders.val_dataloader(),
            ckpt_path=ckpt_path,
        )

    def evaluate(self, peak_path: Iterable[str]) -> None:
        """Evaluate peptide sequence predictions from a trained FAIRNovo model.

        Parameters
        ----------
        peak_path : iterable of str
            The path with MS data files for predicting peptide sequences.

        Returns
        -------
        self
        """
        self.initialize_trainer(train=False)
        self.initialize_model(train=False)

        test_index = self._get_index(peak_path, True, "evaluation")
        self.initialize_data_module(test_index=test_index)
        self.loaders.setup(stage="test", annotated=True)
        self.trainer.validate(self.model, self.loaders.test_dataloader())

    def predict(self, peak_path: Iterable[str], output: str) -> None:
        """Predict peptide sequences with a trained FAIRNovo model.

        Parameters
        ----------
        peak_path : iterable of str
            The path with the MS data files for predicting peptide sequences.
        output : str
            Where should the output be saved?

        Returns
        -------
        self
        """
        self.writer = ms_io.MztabWriter(Path(output).with_suffix(".mztab"))
        self.writer.set_metadata(
            self.config,
            model=str(self.model_filename),
            config_filename=self.config.file,
        )

        self.initialize_trainer(train=False)
        self.initialize_model(train=False)
        self.model.out_writer = self.writer

        test_index = self._get_index(peak_path, False, "")
        self.writer.set_ms_run(test_index.ms_files)
        self.initialize_data_module(test_index=test_index)
        self.loaders.setup(stage="test", annotated=False)
        self.trainer.predict(self.model, self.loaders.test_dataloader())

    def initialize_trainer(self, train: bool) -> None:
        """Initialize the lightning Trainer.

        Parameters
        ----------
        train : bool
            Determines whether to set the trainer up for model training
            or evaluation / inference.
        """
        trainer_cfg = dict(
            accelerator=self.config.accelerator,
            devices="auto",
            # precision="bf16-mixed",
            # deterministic=False,
            enable_checkpointing=False,
        )

        if train:
            if self.config.devices is None:
                devices = "auto"
            else:
                devices = self.config.devices

            additional_cfg = dict(
                devices=devices,
                callbacks=self.callbacks,
                enable_checkpointing=self.config.save_top_k is not None,
                max_epochs=self.config.max_epochs,
                num_sanity_val_steps=self.config.num_sanity_val_steps,
                strategy=self._get_strategy(),
                val_check_interval=self.config.val_check_interval,
                check_val_every_n_epoch=None,
                limit_val_batches=getattr(self.config, "limit_val_batches", 1.0),
            )
            max_steps = getattr(self.config, "max_steps", None)
            if max_steps is not None:
                additional_cfg["max_steps"] = max_steps
            trainer_cfg.update(additional_cfg)

        self.trainer = pl.Trainer(**trainer_cfg)

    def initialize_model(self, train: bool) -> None:
        """Initialize the FAIRNovo model.

        Parameters
        ----------
        train : bool
            Determines whether to set the model up for model training or
            evaluation / inference.
        """
        model_params = dict(
            dim_model=self.config.dim_model,
            n_head=self.config.n_head,
            dim_feedforward=self.config.dim_feedforward,
            n_layers=self.config.n_layers,
            dropout=self.config.dropout,
            head_dropout=self.config.head_dropout,
            dim_intensity=self.config.dim_intensity,
            max_length=self.config.max_length,
            residues=self.config.residues,
            max_charge=self.config.max_charge,
            precursor_mass_tol=self.config.precursor_mass_tol,
            isotope_error_range=self.config.isotope_error_range,
            min_peptide_len=self.config.min_peptide_len,
            n_beams=self.config.n_beams,
            top_match=self.config.top_match,
            n_log=self.config.n_log,
            train_label_smoothing=self.config.train_label_smoothing,
            backbone_mask_schedule=self.config.backbone_mask_schedule,
            backbone_mask_min_prob=self.config.backbone_mask_min_prob,
            backbone_mask_max_prob=self.config.backbone_mask_max_prob,
            backbone_mask_ramp_end=self.config.backbone_mask_ramp_end,
            warmup_iters=self.config.warmup_iters,
            cosine_schedule_period_iters=self.config.cosine_schedule_period_iters,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            out_writer=self.writer,
            calculate_precision=self.config.calculate_precision,
            peak_dropout_prob=self.config.peak_dropout_prob,
            spectrum_aug_prob=self.config.spectrum_aug_prob,
            spectrum_aug_drop=self.config.spectrum_aug_drop,
            spectrum_aug_move=self.config.spectrum_aug_move,
            spectrum_aug_jitter=self.config.spectrum_aug_jitter,
            clean_spectrum_prob=self.config.clean_spectrum_prob,
            clean_spectrum_fragment_tol=self.config.clean_spectrum_fragment_tol,
            clean_spectrum_noise_keep_start=(
                self.config.clean_spectrum_noise_keep_start
            ),
            clean_spectrum_noise_keep_end=(
                self.config.clean_spectrum_noise_keep_end
            ),
            clean_spectrum_noise_warmup=(
                self.config.clean_spectrum_noise_warmup
            ),
            clean_spectrum_noise_ramp_end=(
                self.config.clean_spectrum_noise_ramp_end
            ),
            clean_spectrum_min_peaks=self.config.clean_spectrum_min_peaks,
            fragment_align_loss_weight=self.config.fragment_align_loss_weight,
            fragment_align_tol=self.config.fragment_align_tol,
            fragment_align_sigma=self.config.fragment_align_sigma,
            fragment_align_ions=self.config.fragment_align_ions,
            fragment_align_use_null=self.config.fragment_align_use_null,
            fragment_align_null_weight=self.config.fragment_align_null_weight,
            fragment_align_eval_beta=self.config.fragment_align_eval_beta,
            use_imitation=self.config.use_imitation,
            max_decoder_iters=self.config.max_decoder_iters,
            min_lr_factor=self.config.min_lr_factor,
            encoder_lr_factor=self.config.encoder_lr_factor,
            length_lr_factor=self.config.length_lr_factor,
            length_grad_scale=self.config.length_grad_scale,
            length_loss_factor=self.config.length_loss_factor,
            backbone_full_mask_word_loss_factor=(
                self.config.backbone_full_mask_word_loss_factor
            ),
            length_label_sigma=self.config.length_label_sigma,
            delete_fn_weight=self.config.delete_fn_weight,
            delete_keep_mask_threshold=self.config.delete_keep_mask_threshold,
            delete_focal_gamma=self.config.delete_focal_gamma,
            delete_focal_alpha=self.config.delete_focal_alpha,
            n_word_variants=self.config.n_word_variants,
            delete_length_sampling_enabled=(
                self.config.delete_length_sampling_enabled
            ),
            imitation_multi_error_mask=self.config.imitation_multi_error_mask,
            imitation_mass_constrained=self.config.imitation_mass_constrained,
            mass_constrained_decoding=self.config.mass_constrained_decoding,
            mass_beam_size=self.config.mass_beam_size,
            mass_refine_max_mask=self.config.mass_refine_max_mask,
            mass_aa_weight=self.config.mass_aa_weight,
            mass_len_weight=self.config.mass_len_weight,
            ms2_resolution=self.config.ms2_resolution,
            validation_oracle_length=self.config.validation_oracle_length,
            phase1_top_lengths=self.config.phase1_top_lengths,
            phase1_word_beam_size=self.config.phase1_word_beam_size,
            phase2_early_stop_patience=self.config.phase2_early_stop_patience,
        )

        # Reconfigurable non-architecture related parameters for a loaded model.
        loaded_model_params = dict(
            precursor_mass_tol=self.config.precursor_mass_tol,
            isotope_error_range=self.config.isotope_error_range,
            n_beams=self.config.n_beams,
            min_peptide_len=self.config.min_peptide_len,
            top_match=self.config.top_match,
            n_log=self.config.n_log,
            train_label_smoothing=self.config.train_label_smoothing,
            backbone_mask_schedule=self.config.backbone_mask_schedule,
            backbone_mask_min_prob=self.config.backbone_mask_min_prob,
            backbone_mask_max_prob=self.config.backbone_mask_max_prob,
            backbone_mask_ramp_end=self.config.backbone_mask_ramp_end,
            warmup_iters=self.config.warmup_iters,
            cosine_schedule_period_iters=self.config.cosine_schedule_period_iters,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            out_writer=self.writer,
            calculate_precision=self.config.calculate_precision,
            peak_dropout_prob=self.config.peak_dropout_prob,
            spectrum_aug_prob=self.config.spectrum_aug_prob,
            spectrum_aug_drop=self.config.spectrum_aug_drop,
            spectrum_aug_move=self.config.spectrum_aug_move,
            spectrum_aug_jitter=self.config.spectrum_aug_jitter,
            clean_spectrum_prob=self.config.clean_spectrum_prob,
            clean_spectrum_fragment_tol=self.config.clean_spectrum_fragment_tol,
            clean_spectrum_noise_keep_start=(
                self.config.clean_spectrum_noise_keep_start
            ),
            clean_spectrum_noise_keep_end=(
                self.config.clean_spectrum_noise_keep_end
            ),
            clean_spectrum_noise_warmup=(
                self.config.clean_spectrum_noise_warmup
            ),
            clean_spectrum_noise_ramp_end=(
                self.config.clean_spectrum_noise_ramp_end
            ),
            clean_spectrum_min_peaks=self.config.clean_spectrum_min_peaks,
            fragment_align_loss_weight=self.config.fragment_align_loss_weight,
            fragment_align_tol=self.config.fragment_align_tol,
            fragment_align_sigma=self.config.fragment_align_sigma,
            fragment_align_ions=self.config.fragment_align_ions,
            fragment_align_use_null=self.config.fragment_align_use_null,
            fragment_align_null_weight=self.config.fragment_align_null_weight,
            fragment_align_eval_beta=self.config.fragment_align_eval_beta,
            use_imitation=self.config.use_imitation,
            max_decoder_iters=self.config.max_decoder_iters,
            min_lr_factor=self.config.min_lr_factor,
            encoder_lr_factor=self.config.encoder_lr_factor,
            length_lr_factor=self.config.length_lr_factor,
            length_grad_scale=self.config.length_grad_scale,
            length_loss_factor=self.config.length_loss_factor,
            backbone_full_mask_word_loss_factor=(
                self.config.backbone_full_mask_word_loss_factor
            ),
            length_label_sigma=self.config.length_label_sigma,
            delete_fn_weight=self.config.delete_fn_weight,
            delete_keep_mask_threshold=self.config.delete_keep_mask_threshold,
            delete_focal_gamma=self.config.delete_focal_gamma,
            delete_focal_alpha=self.config.delete_focal_alpha,
            n_word_variants=self.config.n_word_variants,
            head_dropout=self.config.head_dropout,
            delete_length_sampling_enabled=(
                self.config.delete_length_sampling_enabled
            ),
            imitation_multi_error_mask=self.config.imitation_multi_error_mask,
            imitation_mass_constrained=self.config.imitation_mass_constrained,
            mass_constrained_decoding=self.config.mass_constrained_decoding,
            mass_beam_size=self.config.mass_beam_size,
            mass_refine_max_mask=self.config.mass_refine_max_mask,
            mass_aa_weight=self.config.mass_aa_weight,
            mass_len_weight=self.config.mass_len_weight,
            ms2_resolution=self.config.ms2_resolution,
            validation_oracle_length=self.config.validation_oracle_length,
            phase1_top_lengths=self.config.phase1_top_lengths,
            phase1_word_beam_size=self.config.phase1_word_beam_size,
            phase2_early_stop_patience=self.config.phase2_early_stop_patience,
        )

        if self.model_filename is None:
            # Train a model from scratch if no model file is provided.
            if train:
                self.model = Spec2Pep(**model_params)
                if self.config.encoder_init_checkpoint:
                    self._load_encoder_from_checkpoint(
                        self.model,
                        self.config.encoder_init_checkpoint,
                    )
                if self.config.freeze_encoder:
                    _apply_encoder_freeze(self.model)
                if self.config.freeze_layers > 0:
                    _apply_partial_freeze(
                        self.model,
                        freeze_layers=self.config.freeze_layers,
                    )
                if not self.config.use_imitation:
                    _freeze_stage1_unused_heads(self.model)
                return
            # Else we're not training, so a model file must be provided.
            else:
                logger.error("A model file must be provided")
                raise ValueError("A model file must be provided")
        # Else a model file is provided (to continue training or for inference).

        if not Path(self.model_filename).exists():
            logger.error(
                "Could not find the model weights at file %s",
                self.model_filename,
            )
            raise FileNotFoundError("Could not find the model weights file")

        # Check configuration to determine loading method
        if self.config.force_load_from_checkpoint or not train:
            # Force load from checkpoint for inference or when explicitly configured
            # (useful for updating LR and other training params during training)
            device = torch.empty(1).device  # Use the default device.
            try:
                ckpt_meta = torch.load(
                    self.model_filename, map_location="cpu", weights_only=False
                )
            except Exception:
                ckpt_meta = {}
            ckpt_sd = ckpt_meta.get("state_dict", {}) if isinstance(ckpt_meta, dict) else {}
            ckpt_inherited_keys = set()
            if not train:
                for align_key in (
                    "ms2_resolution",
                    "fragment_align_loss_weight",
                    "fragment_align_tol",
                    "fragment_align_sigma",
                    "fragment_align_ions",
                    "fragment_align_use_null",
                    "fragment_align_null_weight",
                ):
                    if align_key not in self.config._user_config:
                        loaded_model_params.pop(align_key, None)
                        ckpt_inherited_keys.add(align_key)
            has_ckpt_align_head = "fragment_boundary_mlp.0.weight" in ckpt_sd
            if has_ckpt_align_head:
                loaded_model_params["enable_fragment_alignment_head"] = True
                if "fragment_null_key" in ckpt_sd:
                    loaded_model_params["fragment_align_use_null"] = True
                    ckpt_inherited_keys.discard("fragment_align_use_null")
                if train and self.config.fragment_align_loss_weight <= 0.0:
                    for align_key in (
                        "fragment_align_tol",
                        "fragment_align_sigma",
                        "fragment_align_ions",
                        "fragment_align_null_weight",
                    ):
                        loaded_model_params.pop(align_key, None)
                        ckpt_inherited_keys.add(align_key)
                    if "fragment_null_key" not in ckpt_sd:
                        loaded_model_params.pop("fragment_align_use_null", None)
                        ckpt_inherited_keys.add("fragment_align_use_null")
            del ckpt_meta, ckpt_sd
            try:
                self.model = Spec2Pep.load_from_checkpoint(
                    self.model_filename,
                    map_location=device,
                    weights_only=False,
                    **loaded_model_params,
                    strict=False,
                )
                if not train:
                    logger.info(
                        f"Loading model from checkpoint for inference: {self.model_filename}"
                    )
                else:
                    logger.info(
                        f"Force loading model from checkpoint: {self.model_filename}"
                    )

                architecture_params = (
                    set(model_params.keys())
                    - set(loaded_model_params.keys())
                    - ckpt_inherited_keys
                )
                for param in architecture_params:
                    if (
                        param in self.model.hparams
                        and model_params[param] != self.model.hparams[param]
                    ):
                        warnings.warn(
                            f"Mismatching {param} parameter in "
                            f"model checkpoint ({self.model.hparams[param]}) "
                            f"vs config file ({model_params[param]}); "
                            "using the checkpoint."
                        )
            except RuntimeError:
                # This only doesn't work if the weights are from an older version
                try:
                    self.model = Spec2Pep.load_from_checkpoint(
                        self.model_filename,
                        map_location=device,
                        weights_only=False,
                        **model_params,
                    )
                except RuntimeError:
                    raise RuntimeError(
                        "Weights file incompatible with the current version of "
                        "FAIRNovo."
                    )
        else:
            # Default behavior for training: Create model from scratch and let trainer.fit() handle checkpoint loading
            # This allows proper learning rate scheduler state restoration
            self.model = Spec2Pep(**model_params)
            if self.config.encoder_init_checkpoint:
                self._load_encoder_from_checkpoint(
                    self.model,
                    self.config.encoder_init_checkpoint,
                )
            logger.info(
                f"Model created from scratch, will load weights via trainer.fit() from: {self.model_filename}"
            )

        # Apply parameter freezing before configure_optimizers.
        if self.config.freeze_encoder:
            _apply_encoder_freeze(self.model)
        if self.config.freeze_layers > 0:
            _apply_partial_freeze(
                self.model,
                freeze_layers=self.config.freeze_layers,
            )
        if train and not self.config.use_imitation:
            _freeze_stage1_unused_heads(self.model)
        if train and self.config.fragment_align_loss_weight <= 0.0:
            _freeze_unused_align_head(self.model)
    def initialize_data_module(
        self,
        train_index: Optional[AnnotatedSpectrumIndex] = None,
        valid_index: Optional[AnnotatedSpectrumIndex] = None,
        test_index: Optional[
            Union[AnnotatedSpectrumIndex, SpectrumIndex]
        ] = None,
    ) -> None:
        """Initialize the data module

        Parameters
        ----------
        train_index : AnnotatedSpectrumIndex, optional
            A spectrum index for model training.
        valid_index : AnnotatedSpectrumIndex, optional
            A spectrum index for validation.
        test_index : AnnotatedSpectrumIndex or SpectrumIndex, optional
            A spectrum index for evaluation or inference.
        """
        try:
            n_devices = self.trainer.num_devices
            train_bs = self.config.train_batch_size // n_devices
            eval_bs = self.config.predict_batch_size // n_devices
        except AttributeError:
            raise RuntimeError("Please use `initialize_trainer()` first.")

        self.loaders = DeNovoDataModule(
            train_index=train_index,
            valid_index=valid_index,
            test_index=test_index,
            min_mz=self.config.min_mz,
            max_mz=self.config.max_mz,
            min_intensity=self.config.min_intensity,
            remove_precursor_tol=self.config.remove_precursor_tol,
            n_workers=self.config.n_workers,
            train_batch_size=train_bs,
            eval_batch_size=eval_bs,
        )

    def _get_index(
        self,
        peak_path: Iterable[str],
        annotated: bool,
        msg: str = "",
    ) -> Union[SpectrumIndex, AnnotatedSpectrumIndex]:
        """Get the spectrum index.

        If the file is a SpectrumIndex, only one is allowed. Otherwise multiple
        may be specified.

        Parameters
        ----------
        peak_path : Iterable[str]
            The peak files/directories to check.
        annotated : bool
            Are the spectra expected to be annotated?
        msg : str, optional
            A string to insert into the error message.

        Returns
        -------
        SpectrumIndex or AnnotatedSpectrumIndex
            The spectrum index for training, evaluation, or inference.
        """
        ext = (".mgf", ".parquet", ".h5", ".hdf5")
        if not annotated:
            ext += (".mzml", ".mzxml")

        msg = msg.strip()
        filenames = _get_peak_filenames(peak_path, ext)
        if not filenames:
            not_found_err = f"Cound not find {msg} peak files"
            logger.error(not_found_err + " from %s", peak_path)
            raise FileNotFoundError(not_found_err)

        is_index = any([Path(f).suffix in (".h5", ".hdf5") for f in filenames])
        if is_index:
            if len(filenames) > 1:
                h5_err = f"Multiple {msg} HDF5 spectrum indexes specified"
                logger.error(h5_err)
                raise ValueError(h5_err)

            index_fname, filenames = filenames[0], None
        else:
            # Use persistent cache: hash source filenames to create a stable
            # HDF5 path so repeated runs skip MGF parsing entirely.
            cache_dir = Path(self.tmp_dir.name).parent / "fairnovo_hdf5_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            key = hashlib.md5(
                "|".join(sorted(filenames)).encode()
            ).hexdigest()[:12]
            index_fname = cache_dir / f"{msg or 'index'}_{key}.hdf5"
            cache_valid = False
            if index_fname.exists():
                # Verify the cache actually contains data (not an empty
                # leftover from a killed run).
                try:
                    import h5py
                    with h5py.File(index_fname, "r") as f:
                        cache_valid = f.attrs.get("n_spectra", 0) > 0
                except Exception:
                    cache_valid = False

            if cache_valid:
                logger.info(
                    "Reusing cached HDF5 index: %s", index_fname
                )
                filenames = None  # skip re-parsing
            else:
                if index_fname.exists():
                    index_fname.unlink()  # remove invalid cache
                logger.info(
                    "Building new HDF5 index: %s", index_fname
                )

        Index = AnnotatedSpectrumIndex if annotated else SpectrumIndex
        valid_charge = np.arange(1, self.config.max_charge + 1)
        return Index(index_fname, filenames, valid_charge=valid_charge)

    def _get_strategy(self) -> Union[str, DDPStrategy]:
        """Get the strategy for the Trainer.

        The DDP strategy works best when multiple GPUs are used. It can work
        for CPU-only, but definitely fails using MPS (the Apple Silicon chip)
        due to Gloo.

        Returns
        -------
        Union[str, DDPStrategy]
            The strategy parameter for the Trainer.

        """
        if self.config.accelerator in ("cpu", "mps"):
            return "auto"
        elif self.config.devices == 1:
            return "auto"
        elif torch.cuda.device_count() > 1:
            return DDPStrategy(find_unused_parameters=False, static_graph=True)
        else:
            return "auto"


def _get_peak_filenames(
    paths: Iterable[str], supported_ext: Iterable[str]
) -> List[str]:
    """
    Get all matching peak file names from the path pattern.

    Performs cross-platform path expansion akin to the Unix shell (glob, expand
    user, expand vars).

    Parameters
    ----------
    paths : Iterable[str]
        The path pattern(s).
    supported_ext : Iterable[str]
        Extensions of supported peak file formats.

    Returns
    -------
    List[str]
        The peak file names matching the path pattern.
    """
    found_files = set()
    for path in paths:
        path = os.path.expanduser(path)
        path = os.path.expandvars(path)
        for fname in glob.glob(path, recursive=True):
            if Path(fname).suffix.lower() in supported_ext:
                found_files.add(fname)

    return sorted(list(found_files))


def _apply_encoder_freeze(model):
    """Freeze the spectrum encoder while leaving decoder parameters trainable."""
    for param in model.encoder.parameters():
        param.requires_grad = False

    total_trainable = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    total_params = sum(p.numel() for p in model.parameters())
    encoder_params = sum(p.numel() for p in model.encoder.parameters())
    logger.info(
        "Encoder freeze: %s encoder params frozen, %s/%s trainable "
        "(%.1f%%)",
        f"{encoder_params:,}",
        f"{total_trainable:,}",
        f"{total_params:,}",
        100 * total_trainable / total_params,
    )


def _freeze_stage1_unused_heads(model):
    """Freeze Stage-2-only delete head during Stage-1 backbone training."""
    for param in model.decoder.delete_proj.parameters():
        param.requires_grad = False


def _freeze_unused_align_head(model):
    """Freeze retained alignment head parameters when alignment loss is disabled."""
    for frag_mod in (
        getattr(model, "fragment_boundary_mlp", None),
        getattr(model, "fragment_boundary_proj", None),
        getattr(model, "fragment_peak_proj", None),
        getattr(model, "fragment_ion_embedding", None),
    ):
        if frag_mod is not None:
            for param in frag_mod.parameters():
                param.requires_grad = False
    if getattr(model, "fragment_null_key", None) is not None:
        model.fragment_null_key.requires_grad = False


def _apply_partial_freeze(model, freeze_layers: int = 6):
    """Freeze encoder + first N decoder layers; unfreeze the rest + heads.

    Parameters
    ----------
    model : Spec2Pep
        The full model (encoder + decoder).
    freeze_layers : int
        Number of decoder layers to freeze (counting from layer 0).
        Layers >= freeze_layers are fully trainable.
    """
    decoder = model.decoder
    n_layers = len(decoder.transformer_decoder.layers)

    if freeze_layers < 0 or freeze_layers > n_layers:
        raise ValueError(
            f"freeze_layers={freeze_layers} must be in [0, {n_layers}]"
        )

    # 1. Freeze EVERYTHING first
    for param in model.parameters():
        param.requires_grad = False

    # 2. Unfreeze decoder layers >= freeze_layers
    unfrozen_layer_params = 0
    for i, layer in enumerate(decoder.transformer_decoder.layers):
        if i >= freeze_layers:
            for param in layer.parameters():
                param.requires_grad = True
                unfrozen_layer_params += param.numel()

    # 3. Unfreeze final LayerNorm of the transformer_decoder (if present)
    if decoder.transformer_decoder.norm is not None:
        for param in decoder.transformer_decoder.norm.parameters():
            param.requires_grad = True
            unfrozen_layer_params += param.numel()

    # 4. Unfreeze head projections + embeddings
    head_param_count = 0
    unfrozen_modules = [
        decoder.output_projection,   # word head
        decoder.delete_proj,         # delete head MLP
        decoder.delete_dropout,      # delete head dropout
        decoder.aa_encoder,          # token embeddings
        decoder.charge_encoder,      # charge embeddings
    ]
    for name, module in decoder.named_modules():
        if name.startswith("length_"):
            unfrozen_modules.append(module)

    if getattr(model, "fragment_align_loss_weight", 0.0) > 0.0:
        for frag_mod in (
            getattr(model, "fragment_boundary_mlp", None),
            getattr(model, "fragment_boundary_proj", None),
            getattr(model, "fragment_peak_proj", None),
            getattr(model, "fragment_ion_embedding", None),
        ):
            if frag_mod is not None:
                unfrozen_modules.append(frag_mod)
        if getattr(model, "fragment_null_key", None) is not None:
            model.fragment_null_key.requires_grad = True
            head_param_count += model.fragment_null_key.numel()

    for module in unfrozen_modules:
        for param in module.parameters():
            param.requires_grad = True
            head_param_count += param.numel()

    total_trainable = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    total_params = sum(p.numel() for p in model.parameters())

    logger.info(
        f"Partial freeze: {freeze_layers}/{n_layers} decoder layers frozen, "
        f"{n_layers - freeze_layers} unfrozen ({unfrozen_layer_params:,} params), "
        f"{head_param_count:,} head params, "
        f"{total_trainable:,}/{total_params:,} trainable "
        f"({100 * total_trainable / total_params:.1f}%)"
    )
