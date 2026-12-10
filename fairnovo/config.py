"""Parse the YAML configuration."""

import logging
import shutil
import warnings
from pathlib import Path
from typing import Optional, Dict, Callable, Tuple, Union

import yaml

from . import utils

logger = logging.getLogger("fairnovo")


# FIXME: This contains deprecated config options to be removed in the next major
#  version update.
_config_deprecated = dict(
    every_n_train_steps="val_check_interval",
    max_iters="cosine_schedule_period_iters",
)

MS2_RESOLUTION_PRESETS = {
    "high": {
        "fragment_align_tol": 0.02,
        "fragment_align_sigma": 0.008,
    },
    "low": {
        "fragment_align_tol": 0.50,
        "fragment_align_sigma": 0.20,
    },
}


class Config:
    """The FAIRNovo configuration options.

    If a parameter is missing from a user's configuration file, the default
    value is assumed.

    Parameters
    ----------
    config_file : str, optional
        The provided user configuration file.

    Examples
    --------
    ```
    config = Config("fairnovo.yaml")
    config.n_peaks    # the n_peaks parameter
    config["n_peaks"] # also the n_peaks parameter
    ```
    """

    _default_config = Path(__file__).parent / "config.yaml"
    _config_types = dict(
        random_seed=int,
        n_peaks=int,
        min_mz=float,
        max_mz=float,
        min_intensity=float,
        remove_precursor_tol=float,
        max_charge=int,
        n_workers=int,
        precursor_mass_tol=float,
        isotope_error_range=lambda min_max: (int(min_max[0]), int(min_max[1])),
        min_peptide_len=int,
        dim_model=int,
        n_head=int,
        dim_feedforward=int,
        n_layers=int,
        dropout=float,
        head_dropout=float,
        dim_intensity=int,
        encoder_init_checkpoint=str,
        max_length=int,
        residues=dict,
        n_log=int,
        train_label_smoothing=float,
        peak_dropout_prob=float,
        spectrum_aug_prob=float,
        spectrum_aug_drop=float,
        spectrum_aug_move=float,
        spectrum_aug_jitter=float,
        clean_spectrum_prob=float,
        clean_spectrum_fragment_tol=float,
        clean_spectrum_noise_keep_start=float,
        clean_spectrum_noise_keep_end=float,
        clean_spectrum_noise_warmup=float,
        clean_spectrum_noise_ramp_end=float,
        clean_spectrum_min_peaks=int,
        ms2_resolution=str,
        fragment_align_loss_weight=float,
        fragment_align_tol=float,
        fragment_align_sigma=float,
        fragment_align_ions=lambda ions: tuple(str(ion) for ion in ions),
        fragment_align_use_null=bool,
        fragment_align_null_weight=float,
        fragment_align_eval_beta=float,
        backbone_mask_schedule=str,
        backbone_mask_min_prob=float,
        backbone_mask_max_prob=float,
        backbone_mask_ramp_end=float,
        warmup_iters=int,
        cosine_schedule_period_iters=int,
        learning_rate=float,
        weight_decay=float,
        min_lr_factor=float,
        train_batch_size=int,
        predict_batch_size=int,
        n_beams=int,
        top_match=int,
        max_epochs=int,
        max_steps=int,
        num_sanity_val_steps=int,
        save_top_k=int,
        model_save_folder_path=str,
        val_check_interval=int,
        calculate_precision=bool,
        use_imitation=bool,
        accelerator=str,
        devices=int,
        force_load_from_checkpoint=bool,
        encoder_lr_factor=float,
        length_lr_factor=float,
        length_grad_scale=float,
        length_loss_factor=float,
        backbone_full_mask_word_loss_factor=float,
        length_label_sigma=float,
        delete_fn_weight=float,
        delete_focal_gamma=float,
        delete_focal_alpha=float,
        delete_keep_mask_threshold=float,
        delete_length_sampling_enabled=bool,
        imitation_multi_error_mask=bool,
        imitation_mass_constrained=bool,
        mass_constrained_decoding=bool,
        mass_beam_size=int,
        mass_refine_max_mask=int,
        mass_aa_weight=float,
        mass_len_weight=float,
        validation_oracle_length=bool,
        phase1_top_lengths=int,
        phase1_word_beam_size=int,
        phase2_early_stop_patience=int,
        limit_val_batches=float,
        n_word_variants=int,
        freeze_encoder=bool,
        freeze_layers=int,
        dump_hdf5=bool,
        hdf5_dir=str,
        tmp_dir=str,
    )

    def __init__(self, config_file: Optional[str] = None):
        """Initialize a Config object."""
        self.file = str(config_file) if config_file is not None else "default"
        with self._default_config.open() as f_in:
            self._params = yaml.safe_load(f_in)

        if config_file is None:
            self._user_config = {}
        else:
            with Path(config_file).open() as f_in:
                self._user_config = yaml.safe_load(f_in)
                # Remap deprecated config entries.
                for old, new in _config_deprecated.items():
                    if old in self._user_config:
                        self._user_config[new] = self._user_config.pop(old)
                        warnings.warn(
                            f"Deprecated config option '{old}' remapped to "
                            f"'{new}'",
                            DeprecationWarning,
                        )
                # Check for unrecognized config file entries.
                config_unknown = self._user_config.keys() - self._params.keys()
                if len(config_unknown) > 0:
                    raise KeyError(
                        "Unrecognized config option(s): "
                        f"{', '.join(config_unknown)}"
                    )
                # Apply all user config values as overrides to defaults.
                self._params.update(self._user_config)
        ms2_res = self._params.get("ms2_resolution")
        if ms2_res is not None:
            ms2_key = str(ms2_res).strip().lower()
            if ms2_key not in MS2_RESOLUTION_PRESETS:
                raise ValueError(
                    f"Unsupported ms2_resolution '{ms2_res}'; "
                    f"expected one of {sorted(MS2_RESOLUTION_PRESETS)}"
                )
            self._params["ms2_resolution"] = ms2_key
            for k, v in MS2_RESOLUTION_PRESETS[ms2_key].items():
                if k not in self._user_config:
                    self._params[k] = v
        for key, val in self._config_types.items():
            self.validate_param(key, val)

        if self._params.get("n_workers") is None:
            self._params["n_workers"] = utils.n_workers()

    def __getitem__(self, param: str) -> Union[int, bool, str, Tuple, Dict]:
        """Retrieve a parameter"""
        return self._params[param]

    def __getattr__(self, param: str) -> Union[int, bool, str, Tuple, Dict]:
        """Retrieve a parameter"""
        return self._params[param]

    def validate_param(self, param: str, param_type: Callable):
        """Verify a parameter is the correct type.

        Parameters
        ----------
        param : str
            The FAIRNovo parameter
        param_type : Callable
            The expected callable type of the parameter.
        """
        try:
            param_val = self._user_config.get(param, self._params[param])
            if param == "residues":
                residues = {
                    str(aa): float(mass) for aa, mass in param_val.items()
                }
                self._params["residues"] = residues
            elif param_val is not None:
                self._params[param] = param_type(param_val)
        except (TypeError, ValueError) as err:
            logger.error(
                "Incorrect type for configuration value %s: %s", param, err
            )
            raise TypeError(
                f"Incorrect type for configuration value {param}: {err}"
            )

    def items(self) -> Tuple[str, ...]:
        """Return the parameters"""
        return self._params.items()

    @classmethod
    def copy_default(cls, output: str) -> None:
        """Copy the default YAML configuration.

        Parameters
        ----------
        output : str
            The output file.
        """
        shutil.copyfile(cls._default_config, output)
