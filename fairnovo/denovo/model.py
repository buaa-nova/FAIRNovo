"""A de novo peptide sequencing model."""

import logging
import math
import re
import warnings
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
import torch.nn.functional as F

from ..depthcharge.masses import PeptideMass
import torch
import numpy as np
import lightning.pytorch as pl
from torch.nn.utils.rnn import pad_sequence
from ..depthcharge.components import (
    ModelMixin,
    PeptideDecoder,
    SpectrumEncoder,
)

from . import evaluate
from .mass_constrained import (
    build_search_residue_table,
    mass_constrained_beam_search,
    merge_isobaric_il,
)
from .. import config
from ..data import ms_io

logger = logging.getLogger("fairnovo")


class Spec2Pep(pl.LightningModule, ModelMixin):
    """
    A Transformer model for de novo peptide sequencing.

    Use this model in conjunction with a pytorch-lightning Trainer.

    Parameters
    ----------
    dim_model : int
        The latent dimensionality used by the transformer model.
    n_head : int
        The number of attention heads in each layer. ``dim_model`` must be
        divisible by ``n_head``.
    dim_feedforward : int
        The dimensionality of the fully connected layers in the transformer
        model.
    n_layers : int
        The number of transformer layers.
    dropout : float
        The dropout probability for all layers.
    dim_intensity : Optional[int]
        The number of features to use for encoding peak intensity. The remaining
        (``dim_model - dim_intensity``) are reserved for encoding the m/z value.
        If ``None``, the intensity will be projected up to ``dim_model`` using a
        linear layer, then summed with the m/z encoding for each peak.
    max_length : int
        The maximum peptide length to decode.
    residues : Union[Dict[str, float], str]
        The amino acid dictionary and their masses. By default ("canonical) this
        is only the 20 canonical amino acids, with cysteine carbamidomethylated.
        If "massivekb", this dictionary will include the modifications found in
        MassIVE-KB. Additionally, a dictionary can be used to specify a custom
        collection of amino acids and masses.
    max_charge : int
        The maximum precursor charge to consider.
    precursor_mass_tol : float, optional
        The maximum allowable precursor mass tolerance (in ppm) for correct
        predictions.
    isotope_error_range : Tuple[int, int]
        Take into account the error introduced by choosing a non-monoisotopic
        peak for fragmentation by not penalizing predicted precursor m/z's that
        fit the specified isotope error:
        `abs(calc_mz - (precursor_mz - isotope * 1.00335 / precursor_charge))
        < precursor_mass_tol`
    min_peptide_len : int
        The minimum length of predicted peptides.
    n_beams : int
        Number of beams used during beam search decoding.
    top_match : int
        Number of PSMs to return for each spectrum.
    n_log : int
        The number of epochs to wait between logging messages.
    train_label_smoothing : float
        Smoothing factor when calculating the training loss.
    warmup_iters : int
        The number of iterations for the linear warm-up of the learning rate.
    cosine_schedule_period_iters : int
        The number of iterations for the cosine half period of the learning rate.
    min_lr_factor : float
        The minimum learning rate factor as a fraction of the base learning rate (default: 0.01).
    out_writer : Optional[ms_io.MztabWriter]
        The output writer for the prediction results.
    calculate_precision : bool
        Calculate the validation set precision during training.
        This is expensive.
    use_imitation : bool
        Use imitation-learning training targets instead of MLM targets.
    **kwargs : Dict
        Additional keyword arguments passed to the Adam optimizer.
    """

    def __init__(
        self,
        dim_model: int = 512,
        n_head: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 9,
        dropout: float = 0.0,
        head_dropout: float = 0.0,
        dim_intensity: Optional[int] = None,
        max_length: int = 100,
        residues: Union[Dict[str, float], str] = "canonical",
        max_charge: int = 5,
        precursor_mass_tol: float = 50,
        isotope_error_range: Tuple[int, int] = (0, 1),
        min_peptide_len: int = 6,
        n_beams: int = 1,
        top_match: int = 1,
        n_log: int = 10,
        train_label_smoothing: float = 0.01,
        warmup_iters: int = 100_000,
        cosine_schedule_period_iters: int = 600_000,
        min_lr_factor: float = 0.001,
        out_writer: Optional[ms_io.MztabWriter] = None,
        calculate_precision: bool = False,
        peak_dropout_prob: float = 0.0,
        spectrum_aug_prob: float = 0.0,
        spectrum_aug_drop: float = 0.10,
        spectrum_aug_move: float = 0.05,
        spectrum_aug_jitter: float = 0.10,
        clean_spectrum_prob: float = 0.0,
        clean_spectrum_fragment_tol: float = 0.5,
        clean_spectrum_noise_keep_start: float = 0.0,
        clean_spectrum_noise_keep_end: float = 1.0,
        clean_spectrum_noise_warmup: float = 0.0,
        clean_spectrum_noise_ramp_end: float = 1.0,
        clean_spectrum_min_peaks: int = 1,
        fragment_align_loss_weight: float = 0.0,
        fragment_align_tol: float = 0.5,
        fragment_align_sigma: float = 0.2,
        fragment_align_ions: Tuple[str, ...] = ("b_z1", "b_z2", "y_z1", "y_z2"),
        fragment_align_use_null: bool = False,
        fragment_align_null_weight: float = 0.25,
        fragment_align_eval_beta: float = 0.05,
        enable_fragment_alignment_head: Optional[bool] = None,
        use_imitation: bool = False,
        max_decoder_iters: int = 1,
        encoder_lr_factor: float = 1.0,
        length_lr_factor: float = 0.3,
        length_grad_scale: float = 0.1,
        length_loss_factor: float = 0.2,
        length_label_sigma: float = 1.0,
        delete_fn_weight: float = 2.0,
        delete_focal_gamma: float = 0.0,
        delete_focal_alpha: float = 0.5,
        delete_keep_mask_threshold: float = 0.0,
        n_word_variants: int = 5,
        delete_length_sampling_enabled: bool = True,
        imitation_multi_error_mask: bool = False,
        imitation_mass_constrained: bool = False,
        mass_constrained_decoding: bool = False,
        mass_beam_size: int = 128,
        mass_refine_max_mask: int = 4,
        mass_aa_weight: float = 0.50,
        mass_len_weight: float = 0.20,
        ms2_resolution: Optional[str] = None,
        validation_oracle_length: bool = False,
        phase1_top_lengths: int = 5,
        phase1_word_beam_size: int = 1,
        phase2_early_stop_patience: int = 2,
        backbone_full_mask_word_loss_factor: float = 0.0,
        backbone_mask_schedule: str = "linear",
        backbone_mask_min_prob: float = 0.15,
        backbone_mask_max_prob: float = 0.80,
        backbone_mask_ramp_end: float = 0.50,
        **kwargs: Dict,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.length_label_sigma = length_label_sigma
        self.peak_dropout_prob = float(peak_dropout_prob)
        if not 0.0 <= self.peak_dropout_prob < 1.0:
            raise ValueError("peak_dropout_prob must be in [0, 1)")
        self.spectrum_aug_prob = float(spectrum_aug_prob)
        self.spectrum_aug_drop = float(spectrum_aug_drop)
        self.spectrum_aug_move = float(spectrum_aug_move)
        self.spectrum_aug_jitter = float(spectrum_aug_jitter)
        self.clean_spectrum_prob = float(clean_spectrum_prob)
        if not 0.0 <= self.clean_spectrum_prob <= 1.0:
            raise ValueError("clean_spectrum_prob must be in [0, 1]")
        self.clean_spectrum_fragment_tol = float(clean_spectrum_fragment_tol)
        if self.clean_spectrum_fragment_tol < 0.0:
            raise ValueError("clean_spectrum_fragment_tol must be non-negative")
        self.clean_spectrum_noise_keep_start = float(
            clean_spectrum_noise_keep_start
        )
        self.clean_spectrum_noise_keep_end = float(
            clean_spectrum_noise_keep_end
        )
        for name, value in (
            ("clean_spectrum_noise_keep_start", self.clean_spectrum_noise_keep_start),
            ("clean_spectrum_noise_keep_end", self.clean_spectrum_noise_keep_end),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        self.clean_spectrum_noise_warmup = float(clean_spectrum_noise_warmup)
        self.clean_spectrum_noise_ramp_end = float(
            clean_spectrum_noise_ramp_end
        )
        if not 0.0 <= self.clean_spectrum_noise_warmup <= 1.0:
            raise ValueError("clean_spectrum_noise_warmup must be in [0, 1]")
        if not 0.0 < self.clean_spectrum_noise_ramp_end <= 1.0:
            raise ValueError("clean_spectrum_noise_ramp_end must be in (0, 1]")
        if self.clean_spectrum_noise_warmup > self.clean_spectrum_noise_ramp_end:
            raise ValueError(
                "clean_spectrum_noise_warmup must be <= "
                "clean_spectrum_noise_ramp_end"
            )
        self.clean_spectrum_min_peaks = int(clean_spectrum_min_peaks)
        if self.clean_spectrum_min_peaks < 0:
            raise ValueError("clean_spectrum_min_peaks must be non-negative")
        self.fragment_align_loss_weight = float(fragment_align_loss_weight)
        if self.fragment_align_loss_weight < 0.0:
            raise ValueError("fragment_align_loss_weight must be non-negative")
        self.fragment_align_tol = float(fragment_align_tol)
        if self.fragment_align_tol < 0.0:
            raise ValueError("fragment_align_tol must be non-negative")
        self.fragment_align_sigma = float(fragment_align_sigma)
        if self.fragment_align_sigma <= 0.0:
            raise ValueError("fragment_align_sigma must be positive")
        self.fragment_align_ions = self._normalize_fragment_align_ions(
            fragment_align_ions,
        )
        self.fragment_align_use_null = bool(fragment_align_use_null)
        self.fragment_align_null_weight = float(fragment_align_null_weight)
        self.fragment_align_eval_beta = float(fragment_align_eval_beta)
        self.encoder_lr_factor = float(encoder_lr_factor)
        self.mass_constrained_decoding = bool(mass_constrained_decoding)
        self.mass_beam_size = int(mass_beam_size)
        self.mass_refine_max_mask = max(2, int(mass_refine_max_mask))
        self.mass_aa_weight = float(mass_aa_weight)
        self.mass_len_weight = float(mass_len_weight)
        self.ms2_resolution = ms2_resolution


        # Build the model.
        self.encoder = SpectrumEncoder(
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            n_layers=n_layers,
            dropout=dropout,
            dim_intensity=dim_intensity,
        )
        self.decoder = PeptideDecoder(
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            n_layers=n_layers,
            dropout=dropout,
            head_dropout=head_dropout,
            residues=residues,
            max_charge=max_charge,
            train_label_smoothing=train_label_smoothing,
            max_length=max_length,
            length_grad_scale=length_grad_scale,
            length_loss_factor=length_loss_factor,
            backbone_full_mask_word_loss_factor=(
                backbone_full_mask_word_loss_factor
            ),
            delete_length_sampling_enabled=delete_length_sampling_enabled,
            imitation_multi_error_mask=imitation_multi_error_mask,
            imitation_mass_constrained=imitation_mass_constrained,
            imitation_precursor_tol_ppm=float(precursor_mass_tol),
            imitation_isotope_errors=isotope_error_range
            if len(isotope_error_range) != 2
            else tuple(
                range(isotope_error_range[0], isotope_error_range[1] + 1)
            ),
        )
        self.decoder.n_word_variants = n_word_variants
        build_align_head = (
            bool(enable_fragment_alignment_head)
            if enable_fragment_alignment_head is not None
            else (self.fragment_align_loss_weight > 0.0)
        )
        if build_align_head:
            self.fragment_boundary_mlp = torch.nn.Sequential(
                torch.nn.Linear(dim_model * 4, dim_model),
                torch.nn.GELU(),
                torch.nn.Linear(dim_model, dim_model),
            )
            self.fragment_boundary_proj = torch.nn.Linear(dim_model, dim_model)
            self.fragment_peak_proj = torch.nn.Linear(dim_model, dim_model)
            self.fragment_ion_embedding = torch.nn.Embedding(
                len(self.fragment_align_ions),
                dim_model,
            )
            self.fragment_null_key = (
                torch.nn.Parameter(torch.randn(1, dim_model) * 0.02)
                if self.fragment_align_use_null
                else None
            )
        else:
            self.fragment_boundary_mlp = None
            self.fragment_boundary_proj = None
            self.fragment_peak_proj = None
            self.fragment_ion_embedding = None
            self.fragment_null_key = None
        self.validation_oracle_length = bool(validation_oracle_length)
        self.phase1_top_lengths = int(phase1_top_lengths)
        if self.phase1_top_lengths <= 0:
            raise ValueError("phase1_top_lengths must be positive")
        self.phase1_word_beam_size = int(phase1_word_beam_size)
        if self.phase1_word_beam_size <= 0:
            raise ValueError("phase1_word_beam_size must be positive")
        self.phase2_early_stop_patience = int(phase2_early_stop_patience)
        if self.phase2_early_stop_patience < 0:
            raise ValueError("phase2_early_stop_patience must be non-negative")
        self.backbone_full_mask_word_loss_factor = float(
            backbone_full_mask_word_loss_factor
        )
        if self.backbone_full_mask_word_loss_factor < 0.0:
            raise ValueError(
                "backbone_full_mask_word_loss_factor must be non-negative"
            )
        # Optimizer settings.
        self.warmup_iters = warmup_iters
        self.cosine_schedule_period_iters = cosine_schedule_period_iters
        self.min_lr_factor = min_lr_factor
        self.length_lr_factor = length_lr_factor
        self.backbone_mask_schedule = str(backbone_mask_schedule).lower()
        if self.backbone_mask_schedule not in {
            "linear",
            "mixed",
            "long_bootstrap",
            "smooth_mixed",
        }:
            raise ValueError(
                "backbone_mask_schedule must be 'linear', 'mixed', "
                "'long_bootstrap', or 'smooth_mixed'"
            )
        self.backbone_mask_min_prob = float(backbone_mask_min_prob)
        self.backbone_mask_max_prob = float(backbone_mask_max_prob)
        self.backbone_mask_ramp_end = float(backbone_mask_ramp_end)
        if not 0.0 <= self.backbone_mask_min_prob <= 1.0:
            raise ValueError("backbone_mask_min_prob must be between 0 and 1")
        if not 0.0 <= self.backbone_mask_max_prob <= 1.0:
            raise ValueError("backbone_mask_max_prob must be between 0 and 1")
        if self.backbone_mask_min_prob > self.backbone_mask_max_prob:
            raise ValueError(
                "backbone_mask_min_prob must be <= backbone_mask_max_prob"
            )
        if not 0.0 < self.backbone_mask_ramp_end <= 1.0:
            raise ValueError("backbone_mask_ramp_end must be in (0, 1]")
        # `kwargs` will contain additional arguments as well as unrecognized
        # arguments, including deprecated ones. Remove the deprecated ones.
        for k in config._config_deprecated:
            if k in kwargs:
                kwargs.pop(k)
                warnings.warn(
                    f"Deprecated hyperparameter '{k}' removed from the model.",
                    DeprecationWarning,
                )
        # Only keep kwargs that are valid AdamW parameters. Extra keys can
        # leak in from checkpoint hyper_parameters (e.g. dual_training_for_deletion).
        _adamw_keys = {
            "lr",
            "betas",
            "eps",
            "weight_decay",
            "amsgrad",
            "maximize",
            "foreach",
            "capturable",
            "differentiable",
        }
        self.opt_kwargs = {k: v for k, v in kwargs.items() if k in _adamw_keys}

        # Data properties.
        self.max_length = max_length
        self.residues = residues
        self.precursor_mass_tol = precursor_mass_tol
        self.isotope_error_range = isotope_error_range
        self.min_peptide_len = min_peptide_len
        self.n_beams = n_beams
        self.top_match = top_match
        self.peptide_mass_calculator = PeptideMass(self.residues)
        self.stop_token = self.decoder._aa2idx["$"]
        self.max_iter = max_decoder_iters
        # Logging.
        self.calculate_precision = calculate_precision
        self.n_log = n_log
        self._history = []

        # Output writer during predicting.
        self.out_writer = out_writer
        self.max_iter = max_decoder_iters
        self.extra_ignored_ids = [
            self.decoder.pad,
            self.decoder.bos,
            self.decoder.eos,
        ]
        self.aa_mass = self.peptide_mass_calculator.mass_tensor

        # Training mode: set to True to use imitation learning
        # (backbone → delete → replace) instead of MLM.
        self.use_imitation = use_imitation
    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Drop tensors from deprecated heads before Lightning restores weights."""
        state_dict = checkpoint.get("state_dict")
        if not isinstance(state_dict, dict):
            return
        obsolete_prefixes = (
            "decoder.mask_ins_proj.",
            "peak_reliability_head.",
            "encoder_peptide_contrastive_projection.",
        )
        obsolete_keys = {
            "encoder_peptide_signature_projection",
            "encoder_composition_token_ids",
        }
        for key in list(state_dict.keys()):
            if key in obsolete_keys or key.startswith(obsolete_prefixes):
                state_dict.pop(key)

    @staticmethod
    def _parse_fragment_align_ion(ion: str) -> Tuple[str, Optional[str], int]:
        parts = str(ion).split("_")
        if len(parts) == 2 and parts[1].startswith("z"):
            series, loss, charge_str = parts[0], None, parts[1][1:]
        elif len(parts) == 3 and parts[2].startswith("z"):
            series, loss, charge_str = parts[0], parts[1], parts[2][1:]
        else:
            raise ValueError(f"Unsupported fragment ion spec: {ion}")
        if series not in {"b", "y"} or loss not in {None, "h2o", "nh3"}:
            raise ValueError(f"Unsupported fragment ion spec: {ion}")
        charge = int(charge_str)
        if charge not in {1, 2}:
            raise ValueError(f"Unsupported fragment ion charge in {ion}")
        return series, loss, charge

    @staticmethod
    def _normalize_fragment_align_ions(ions: Iterable[str]) -> Tuple[str, ...]:
        normalized = tuple(str(ion) for ion in ions)
        if not normalized:
            raise ValueError("fragment_align_ions must not be empty")
        for ion in normalized:
            Spec2Pep._parse_fragment_align_ion(ion)
        return normalized

    def forward(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        prev_output_tokens: Optional[torch.Tensor|List[str]] = None,
        n_len: Optional[int] = None,
    ) -> List[List[Dict]]:
        """
        Predict peptide sequences for a batch of MS/MS spectra.

        When ``prev_output_tokens`` is None, samples ``n_len`` candidate
        lengths per spectrum, MLM-fills each, scores via delete head,
        and checks precursor mass.  Pick best mass-matched candidate;
        if none match, pick the highest delete-head-scored candidate.

        When ``use_imitation`` is True, delegates to ``predict_iterative``
        which does the full delete/replace refinement.

        Parameters
        ----------
        spectra : torch.Tensor of shape (n_spectra, n_peaks, 2)
        precursors : torch.Tensor of size (n_spectra, 3)
        prev_output_tokens : Optional[torch.Tensor]
            If provided, bypass length prediction and MLM-fill these directly.
        n_len : int
            Number of length candidates to sample (default 5).

        Returns
        -------
        List[List[Dict]]
            For each spectrum, a list with the top peptide prediction dict.
        """
        # If explicit tokens are provided (e.g. oracle length), do a single
        # MLM pass — no multi-length backbone.
        if prev_output_tokens is not None:
            return self._mlm_single_pass(spectra, precursors, prev_output_tokens)
        if n_len is None:
            n_len = self.phase1_top_lengths

        # Route to iterative path for imitation-trained models
        if self.use_imitation:
            return self.predict_iterative(spectra, precursors, n_len=n_len)

        # ---- Multi-length MLM: sample K lengths, fill, score, mass-check ----
        memory, memory_key_padding_mask = self.encoder(spectra)
        bsz = spectra.size(0)
        device = spectra.device
        pad = self.decoder.pad
        bos_id = self.decoder.bos
        eos_id = self.decoder.eos
        unk = self.decoder.unk

        # Precursor embeddings
        masses_emb = self.decoder.mass_encoder(precursors[:, None, 0])
        charge_idx = precursors[:, 1].to(torch.long) - 1
        charge_idx = charge_idx.clamp(0, self.decoder.max_charge - 1)
        charges_emb = self.decoder.charge_encoder(charge_idx).unsqueeze(1)
        precursors_emb = masses_emb + charges_emb  # [B, 1, C]

        # Length prediction — sample top-K candidates by probability
        length_logits = self.decoder.forward_length_prediction(
            precursors_emb, memory, memory_key_padding_mask,
        )  # [B, max_length_classes]
        length_probs = F.softmax(length_logits, dim=-1)

        n_len_actual = min(n_len, length_probs.size(-1))
        _, topk_indices = torch.topk(
            length_probs, k=n_len_actual, dim=-1,
        )  # [B, n_len]
        sampled_lens = topk_indices.clamp(min=1)  # [B, n_len]

        # Vectorized unique-length expansion
        sl_flat = sampled_lens.reshape(-1)
        si_flat = torch.arange(bsz, device=device).unsqueeze(1).expand(-1, n_len_actual).reshape(-1)
        max_possible_len = sampled_lens.max().item() + 1
        combined_keys = si_flat * max_possible_len + sl_flat
        unique_keys, _ = torch.unique(combined_keys, return_inverse=True)
        flat_spec_idx_t = unique_keys.div(max_possible_len, rounding_mode='trunc').long()
        flat_lengths_t = (unique_keys % max_possible_len).long()
        BK = unique_keys.size(0)
        flat_spec_idx = flat_spec_idx_t.tolist()
        flat_lengths = flat_lengths_t.tolist()
        max_l = max(flat_lengths) if flat_lengths else 1

        # Build BOS + UNK*L + EOS for all candidates [BK, max_l+2]
        init_tokens = torch.full(
            (BK, max_l + 2), pad, dtype=torch.long, device=device,
        )
        init_tokens[:, 0] = bos_id
        col_idx = torch.arange(max_l + 2, device=device).unsqueeze(0)
        unk_mask = (col_idx >= 1) & (col_idx <= flat_lengths_t.unsqueeze(1))
        eos_mask = col_idx == (flat_lengths_t.unsqueeze(1) + 1)
        init_tokens[unk_mask] = unk
        init_tokens[eos_mask] = eos_id

        # Expand memory/precursors for all candidates
        prec_emb_exp = precursors_emb[flat_spec_idx_t]    # [BK, 1, C]
        memory_exp = memory[flat_spec_idx_t]                # [BK, N, C]
        mem_mask_exp = memory_key_padding_mask[flat_spec_idx_t]  # [BK, N]

        # Batched MLM fill
        feats, _ = self.decoder.extract_features(
            init_tokens, precursors_out=prec_emb_exp,
            encoder_out=memory_exp, encoder_out_mask=mem_mask_exp,
            precursor_masses=precursors[flat_spec_idx_t, 0],
        )
        logits = self.decoder.output_projection(feats)  # [BK, T, V]
        valid_vocab = self._valid_residue_vocab_mask(device)
        logits = logits.masked_fill(~valid_vocab.view(1, 1, -1), -torch.inf)
        pred_ids = logits.argmax(dim=-1)
        is_unk = init_tokens.eq(unk)
        cand_tokens = torch.where(is_unk, pred_ids, init_tokens)  # [BK, T]

        # Score each candidate via delete head (avg keep log-prob)
        del_logp, _ = self.decoder.forward_word_del(
            normalize=True, precursors=prec_emb_exp,
            encoder_out=memory_exp, encoder_out_mask=mem_mask_exp,
            prev_output_tokens=cand_tokens,
            precursor_masses=precursors[flat_spec_idx_t, 0],
        )
        keep_logp = del_logp[:, :, 0]
        valid_aa = ((cand_tokens != pad) & (cand_tokens != bos_id) & (cand_tokens != eos_id)).float()
        scores_all = (keep_logp * valid_aa).sum(dim=1) / valid_aa.sum(dim=1).clamp(min=1)

        # Batched mass check
        ignore_ids = torch.tensor(self.extra_ignored_ids, device=device, dtype=torch.long)
        n_vocab = max(self.decoder._aa2idx.values()) + 1
        aa_mass = torch.zeros(n_vocab, device=device)
        masses_dict = self.peptide_mass_calculator.masses
        for aa_name, token_id in self.decoder._aa2idx.items():
            if aa_name in masses_dict:
                aa_mass[token_id] = masses_dict[aa_name]
        h2o = self.peptide_mass_calculator.h2o
        proton = self.peptide_mass_calculator.proton
        iso_lo, iso_hi = self.isotope_error_range
        mass_tol = self.precursor_mass_tol

        valid_mask = ~(cand_tokens.unsqueeze(-1) == ignore_ids).any(-1)
        safe_ids = cand_tokens.clamp(0, aa_mass.size(0) - 1)
        residue_masses = aa_mass[safe_ids] * valid_mask.float()
        sum_mass = residue_masses.sum(dim=1) + h2o
        cand_charges = precursors[flat_spec_idx_t, 1]
        cand_mzs = precursors[flat_spec_idx_t, 2]
        calc_mz = sum_mass / cand_charges.clamp(min=1) + proton
        cand_ok = torch.zeros(BK, dtype=torch.bool, device=device)
        for iso in range(iso_lo, iso_hi + 1):
            err = (calc_mz - (cand_mzs - iso * 1.00335 / cand_charges.clamp(min=1))) / cand_mzs * 1e6
            cand_ok |= err.abs() < mass_tol

        # Group by spectrum — pick best mass-matched, else best overall
        finalized = []
        spec_cands = {b: [] for b in range(bsz)}
        for i in range(BK):
            spec_cands[flat_spec_idx[i]].append(
                (scores_all[i].item(), cand_tokens[i], cand_ok[i].item())
            )

        for b_idx in range(bsz):
            mass_matched = [(s, tok) for s, tok, ok in spec_cands[b_idx] if ok]
            if mass_matched:
                best_score, best_tok = self._best_candidate(
                    mass_matched,
                    spectra[b_idx],
                )
            else:
                # No mass match — pick highest delete-head score
                all_cands = [(s, tok) for s, tok, _ in spec_cands[b_idx]]
                best_score, best_tok = self._best_candidate(
                    all_cands,
                    spectra[b_idx],
                )

            finalized.append([self.finalized_hypos(
                0, best_tok,
                self._candidate_score_tensor(best_tok, best_score),
                ignore_ids=self.extra_ignored_ids,
            )])

        return finalized

    def _best_candidate(
        self,
        candidates: List[Tuple[float, torch.Tensor]],
        spectrum: torch.Tensor,
    ) -> Tuple[float, torch.Tensor]:
        """Pick the candidate with the highest model score."""
        if not candidates:
            raise ValueError("candidates must be non-empty")
        return max(candidates, key=lambda item: float(item[0]))

    def _rank_candidates(
        self,
        candidates: List[Tuple[float, torch.Tensor]],
        spectrum: torch.Tensor,
    ) -> List[Tuple[float, torch.Tensor]]:
        """Rank candidates by model score, highest first."""
        return sorted(
            candidates,
            key=lambda item: float(item[0]),
            reverse=True,
        )

    def _rank_candidates_for_beam(
        self,
        candidates: List[Tuple[float, torch.Tensor]],
        spectrum: torch.Tensor,
        beam_size: int,
    ) -> List[Tuple[float, torch.Tensor]]:
        """Rank active beam candidates by model score."""
        return self._rank_candidates(candidates, spectrum)

    def _valid_residue_vocab_mask(self, device: torch.device) -> torch.Tensor:
        n_vocab = max(self.decoder._aa2idx.values()) + 1
        valid_vocab = torch.zeros(n_vocab, dtype=torch.bool, device=device)
        valid_token_ids = [
            token_id
            for aa, token_id in self.decoder._aa2idx.items()
            if aa in self.decoder._peptide_mass.masses
        ]
        valid_vocab[valid_token_ids] = True
        return valid_vocab

    @staticmethod
    def _batched_top_word_beam_tokens(
        init_tokens: torch.Tensor,
        log_probs: torch.Tensor,
        spec_indices: torch.Tensor,
        lengths: torch.Tensor,
        beam_size: int,
        pad_id: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Generate top word-beam full sequences for all lengths in one batch."""
        if init_tokens.size(0) == 0:
            return init_tokens, spec_indices

        device = init_tokens.device
        n_rows = init_tokens.size(0)
        max_len = int(lengths.max().item()) if lengths.numel() else 0
        vocab_size = log_probs.size(-1)
        beam_size = min(max(1, int(beam_size)), vocab_size)

        scores = torch.full(
            (n_rows, beam_size),
            -torch.inf,
            device=device,
            dtype=log_probs.dtype,
        )
        scores[:, 0] = 0.0
        paths = torch.full(
            (n_rows, beam_size, max_len),
            pad_id,
            device=device,
            dtype=torch.long,
        )
        if max_len == 0:
            row_tokens = (
                init_tokens
                .unsqueeze(1)
                .expand(-1, beam_size, -1)
                .reshape(-1, init_tokens.size(1))
            )
            return (
                row_tokens,
                spec_indices.unsqueeze(1).expand(-1, beam_size).reshape(-1),
            )

        for pos in range(max_len):
            active = lengths > pos
            if not active.any():
                break
            active_rows = active.nonzero(as_tuple=False).flatten()
            pos_log_probs = log_probs[active_rows, 1 + pos, :]
            token_scores, token_ids = torch.topk(
                pos_log_probs,
                k=beam_size,
                dim=-1,
            )
            active_scores = scores[active_rows]
            combined = (
                active_scores.unsqueeze(2)
                + token_scores.unsqueeze(1)
            ).reshape(active_rows.numel(), -1)
            new_scores, top_idx = torch.topk(combined, k=beam_size, dim=-1)
            prev_beam = top_idx.div(beam_size, rounding_mode="floor")
            token_choice = top_idx.remainder(beam_size)
            selected_paths = paths[active_rows].gather(
                1,
                prev_beam.unsqueeze(-1).expand(-1, -1, max_len),
            )
            selected_tokens = token_ids.gather(1, token_choice)
            selected_paths[:, :, pos] = selected_tokens
            scores[active_rows] = new_scores
            paths[active_rows] = selected_paths

        row_tokens = (
            init_tokens
            .unsqueeze(1)
            .expand(-1, beam_size, -1)
            .clone()
        )
        pos_idx = torch.arange(max_len, device=device).view(1, 1, -1)
        valid_path = pos_idx < lengths.view(-1, 1, 1)
        row_tokens[:, :, 1 : 1 + max_len] = torch.where(
            valid_path,
            paths,
            row_tokens[:, :, 1 : 1 + max_len],
        )
        cand_spec_indices = (
            spec_indices.unsqueeze(1).expand(-1, beam_size).reshape(-1)
        )

        return row_tokens.reshape(-1, init_tokens.size(1)), cand_spec_indices

    @staticmethod
    def _candidate_score_tensor(
        tokens: torch.Tensor,
        score: float,
    ) -> torch.Tensor:
        """Broadcast a peptide-level candidate score over output tokens."""
        return torch.full(
            tokens.shape,
            float(score),
            dtype=torch.float,
            device=tokens.device,
        )

    def _oracle_length_mask_tokens(
        self,
        sequences: List[str],
        device: torch.device,
    ) -> torch.Tensor:
        """Create BOS + mask * true_length + EOS tokens for each sequence."""
        lengths = []
        for sequence in sequences:
            tokens = self.decoder.tokenize(sequence, partial=True)
            lengths.append(int(tokens.numel()))
        max_len = max(lengths) if lengths else 1
        tokens = torch.full(
            (len(sequences), max_len + 2),
            self.decoder.pad,
            dtype=torch.long,
            device=device,
        )
        tokens[:, 0] = self.decoder.bos
        cols = torch.arange(max_len + 2, device=device).unsqueeze(0)
        length_tensor = torch.tensor(lengths, device=device).unsqueeze(1)
        tokens[(cols >= 1) & (cols <= length_tensor)] = self.decoder.unk
        tokens[cols == (length_tensor + 1)] = self.decoder.eos
        return tokens

    @torch.no_grad()
    def predict_oracle_length_word_once(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        sequences: List[str],
    ) -> List[List[Dict]]:
        """One-pass word prediction using the ground-truth peptide length."""
        device = spectra.device
        memory, memory_key_padding_mask = self.encoder(spectra)
        init_tokens = self._oracle_length_mask_tokens(sequences, device)

        masses_emb = self.decoder.mass_encoder(precursors[:, None, 0])
        charge_idx = precursors[:, 1].to(torch.long) - 1
        charge_idx = charge_idx.clamp(0, self.decoder.max_charge - 1)
        charges_emb = self.decoder.charge_encoder(charge_idx).unsqueeze(1)
        precursors_emb = masses_emb + charges_emb

        feats, _ = self.decoder.extract_features(
            init_tokens,
            precursors_out=precursors_emb,
            encoder_out=memory,
            encoder_out_mask=memory_key_padding_mask,
            precursor_masses=precursors[:, 0],
        )
        logits = self.decoder.output_projection(feats).float()
        valid_token_ids = [
            token_id for aa, token_id in self.decoder._aa2idx.items()
            if aa in self.decoder._peptide_mass.masses
        ]
        valid_vocab = torch.zeros(
            logits.size(-1),
            dtype=torch.bool,
            device=device,
        )
        valid_vocab[valid_token_ids] = True
        masked_logits = logits.masked_fill(~valid_vocab.view(1, 1, -1), -torch.inf)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        pred_ids = masked_logits.argmax(dim=-1)
        is_unk = init_tokens.eq(self.decoder.unk)
        pred_tokens = torch.where(is_unk, pred_ids, init_tokens)
        token_scores = log_probs.gather(
            -1,
            pred_tokens.unsqueeze(-1),
        ).squeeze(-1)

        finalized = []
        for row_idx in range(pred_tokens.size(0)):
            finalized.append([
                self.finalized_hypos(
                    0,
                    pred_tokens[row_idx],
                    token_scores[row_idx],
                    ignore_ids=self.extra_ignored_ids,
                )
            ])
        return finalized

    def _make_helpers(self, device):
        """Build helper closures shared by Phase 1 and Phase 2.

        Returns a dict with keys: batched_mass_check, del_score, dedup_beams,
        amp_ctx, pad, bos, eos, unk, beam_size.
        """
        is_cuda = device.type == 'cuda'
        amp_ctx = (torch.autocast(device_type='cuda', dtype=torch.bfloat16)
                   if is_cuda else torch.autocast(device_type='cpu', enabled=False))

        pad = self.decoder.pad
        bos = self.decoder.bos
        eos = self.decoder.eos
        unk = self.decoder.unk
        beam_size = self.n_beams

        ignore_ids = torch.tensor(
            self.extra_ignored_ids, device=device, dtype=torch.long,
        )
        n_vocab = max(self.decoder._aa2idx.values()) + 1
        aa_mass = torch.zeros(n_vocab, device=device, dtype=torch.float32)
        masses_dict = self.peptide_mass_calculator.masses
        for aa_name, token_id in self.decoder._aa2idx.items():
            if aa_name in masses_dict:
                aa_mass[token_id] = masses_dict[aa_name]
        h2o = self.peptide_mass_calculator.h2o
        proton = self.peptide_mass_calculator.proton
        iso_lo = self.isotope_error_range[0]
        iso_hi = self.isotope_error_range[1]
        mass_tol = self.precursor_mass_tol

        def _batched_mass_check(tok_batch, charges, mzs):
            with torch.autocast(device_type='cuda', enabled=False) if is_cuda else torch.autocast(device_type='cpu', enabled=False):
                charges_f32 = charges.float()
                mzs_f32 = mzs.float()
                valid = ~(tok_batch.unsqueeze(-1) == ignore_ids).any(-1)
                safe_ids = tok_batch.clamp(0, aa_mass.size(0) - 1)
                residue_masses = aa_mass[safe_ids] * valid.float()
                sum_mass = residue_masses.sum(dim=1) + h2o
                calc_mz = sum_mass / charges_f32.clamp(min=1) + proton
                ok = torch.zeros(tok_batch.size(0), dtype=torch.bool, device=device)
                exceeded = torch.ones(tok_batch.size(0), dtype=torch.bool, device=device)
                for iso in range(iso_lo, iso_hi + 1):
                    err = (calc_mz - (mzs_f32 - iso * 1.00335 / charges_f32.clamp(min=1))) / mzs_f32 * 1e6
                    ok |= err.abs() < mass_tol
                    exceeded &= err > mass_tol
                return ok, exceeded

        def _del_score(
            tokens, prec, mem, mmask, cached_kv=None, pmass=None, spectra=None
        ):
            n_rows = tokens.size(0)
            if n_rows == 0:
                return torch.empty(0, device=device, dtype=torch.float32)
            scores_out = []
            for st in range(0, n_rows, 1024):
                ed = min(st + 1024, n_rows)
                tk = tokens[st:ed]
                pr = prec[st:ed]
                mm = mem[st:ed]
                mk = mmask[st:ed]
                ckv = (
                    [(kv[0][st:ed], kv[1][st:ed]) for kv in cached_kv]
                    if cached_kv is not None
                    else None
                )
                pm = pmass[st:ed] if pmass is not None else None
                sp = spectra[st:ed] if spectra is not None else None
                with amp_ctx:
                    del_logp, features = self.decoder.forward_word_del(
                        normalize=True, precursors=pr,
                        encoder_out=mm, encoder_out_mask=mk,
                        prev_output_tokens=tk,
                        cached_cross_kv=ckv,
                        precursor_masses=pm,
                    )
                keep_logp = del_logp[:, :, 0].float()
                valid = (
                    (tk != pad) & (tk != bos) & (tk != eos)
                ).float()
                chunk_score = (
                    (keep_logp * valid).sum(dim=1)
                    / valid.sum(dim=1).clamp(min=1)
                )
                if self.fragment_boundary_mlp is not None and sp is not None:
                    chunk_score = chunk_score + self._score_fragment_alignment(
                        tokens=tk,
                        token_hidden=features,
                        encoder_out=mm,
                        encoder_out_mask=mk,
                        spectra=sp,
                    )
                scores_out.append(chunk_score)
            return torch.cat(scores_out, dim=0)

        def _dedup_beams(beams):
            """Deduplicate beams by token sequence, keeping highest score.

            Uses batched CPU transfer instead of per-beam .tolist() to avoid
            individual CUDA synchronization points.
            """
            if not beams:
                return []
            n = len(beams)
            if n == 1:
                return list(beams)
            # Pad all tokens into a single tensor and transfer to CPU in one op
            toks = pad_sequence(
                [tok for _, tok in beams],
                batch_first=True, padding_value=pad,
            )
            toks_cpu = toks.cpu()  # single GPU->CPU transfer
            scores_list = [s for s, _ in beams]
            seen = {}
            for i in range(n):
                key = tuple(toks_cpu[i].tolist())  # fast: already on CPU
                if key not in seen or scores_list[i] > seen[key][0]:
                    seen[key] = (scores_list[i], beams[i][1])
            return list(seen.values())

        return {
            'batched_mass_check': _batched_mass_check,
            'del_score': _del_score,
            'dedup_beams': _dedup_beams,
            'amp_ctx': amp_ctx,
            'pad': pad, 'bos': bos, 'eos': eos, 'unk': unk,
            'beam_size': beam_size, 'device': device,
        }

    @torch.no_grad()
    def predict_mass_constrained(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        n_len: Optional[int] = None,
    ) -> dict:
        """Unified precursor-mass-constrained generation and iterative refinement."""
        device = spectra.device
        H = self._make_helpers(device)
        amp_ctx = H["amp_ctx"]
        pad, bos, eos, unk = H["pad"], H["bos"], H["eos"], H["unk"]
        bsz = spectra.size(0)
        if bsz == 0:
            return {}

        n_len_eff = max(1, int(n_len if n_len is not None else self.phase1_top_lengths))
        k_per_len = max(1, int(self.phase1_word_beam_size))
        beam_size = max(1, int(self.n_beams))
        beam_dp = max(beam_size, int(self.mass_beam_size))

        i_id = self.decoder._aa2idx.get("I")
        l_id = self.decoder._aa2idx.get("L")
        res_ids, res_masses, _ = build_search_residue_table(
            self.decoder._aa2idx, self.peptide_mass_calculator.masses, device
        )
        h2o = float(self.peptide_mass_calculator.h2o)
        proton = float(self.peptide_mass_calculator.proton)
        iso_seq = tuple(
            range(self.isotope_error_range[0], self.isotope_error_range[1] + 1)
        )

        with amp_ctx:
            memory, mem_mask = self.encoder(spectra)
            masses_emb = self.decoder.mass_encoder(precursors[:, None, 0])
            charge_idx = (precursors[:, 1].to(torch.long) - 1).clamp(
                0, self.decoder.max_charge - 1
            )
            prec_emb = masses_emb + self.decoder.charge_encoder(charge_idx).unsqueeze(1)
            len_logits = self.decoder.forward_length_prediction(prec_emb, memory, mem_mask)
            cached_kv = self.decoder.precompute_cross_kv(memory)
        len_logp = F.log_softmax(len_logits.float(), dim=-1)

        eval_beta = float(getattr(self, "fragment_align_eval_beta", 0.05))
        if self.fragment_boundary_mlp is not None and eval_beta != 0.0:
            peak_hidden_all = F.normalize(
                self.fragment_peak_proj(memory[:, 1:, :].float()), dim=-1
            )
            valid_peaks_all = (spectra.abs().sum(dim=-1) > 0) & ~mem_mask[:, 1:]
            peak_mzs_all = spectra[:, :, 0].float()
        else:
            peak_hidden_all = None
            valid_peaks_all = None
            peak_mzs_all = None

        def _encode_masked_logits(
            toks: torch.Tensor,
            sp_idx: torch.Tensor,
        ) -> torch.Tensor:
            n_rows, max_cols = toks.shape
            widths = (toks != pad).sum(dim=1)
            order = widths.argsort()
            out_logits = None
            for st in range(0, n_rows, 512):
                ed = min(st + 512, n_rows)
                sub = order[st:ed]
                w_sub = max(4, min(max_cols, int(widths[sub[-1]].item())))
                tk = toks[sub, :w_sub]
                idx = sp_idx[sub]
                ckv = [(kv[0][idx], kv[1][idx]) for kv in cached_kv]
                with amp_ctx:
                    fe, _ = self.decoder.extract_features(
                        tk,
                        precursors_out=prec_emb[idx],
                        encoder_out=memory[idx],
                        encoder_out_mask=mem_mask[idx],
                        cached_cross_kv=ckv,
                        precursor_masses=precursors[idx, 0],
                    )
                    lg = self.decoder.output_projection(fe).float()
                if out_logits is None:
                    out_logits = lg.new_zeros((n_rows, max_cols, lg.size(-1)))
                out_logits[sub, :w_sub, :] = lg
            return out_logits

        def _score_candidates(
            toks: torch.Tensor,
            sp_idx: torch.Tensor,
            mean_aa_lp: torch.Tensor,
            return_klp: bool = False,
        ):
            n_rows, max_cols = toks.shape
            if n_rows == 0:
                return torch.empty(0, device=device), None
            widths = (toks != pad).sum(dim=1)
            order = widths.argsort()
            st_out = torch.empty(n_rows, device=device, dtype=torch.float32)
            klp_out = (
                torch.zeros((n_rows, max_cols), device=device, dtype=torch.float32)
                if return_klp
                else None
            )
            for st in range(0, n_rows, 512):
                ed = min(st + 512, n_rows)
                sub = order[st:ed]
                w_sub = max(4, min(max_cols, int(widths[sub[-1]].item())))
                tk = toks[sub, :w_sub]
                idx = sp_idx[sub]
                aalp = mean_aa_lp[sub]
                ckv = [(kv[0][idx], kv[1][idx]) for kv in cached_kv]
                with amp_ctx:
                    del_lp, feats = self.decoder.forward_word_del(
                        normalize=True,
                        precursors=prec_emb[idx],
                        encoder_out=memory[idx],
                        encoder_out_mask=mem_mask[idx],
                        prev_output_tokens=tk,
                        cached_cross_kv=ckv,
                        precursor_masses=precursors[idx, 0],
                    )
                klp = del_lp[:, :, 0].float()
                val = ((tk != pad) & (tk != bos) & (tk != eos)).float()
                vlen = val.sum(dim=1).clamp(min=1.0)
                sk = (klp * val).sum(dim=1) / vlen
                if peak_hidden_all is not None:
                    sa = self._score_fragment_alignment(
                        tk,
                        feats,
                        memory[idx],
                        mem_mask[idx],
                        spectra[idx],
                        precomputed_peaks=(
                            peak_hidden_all[idx],
                            valid_peaks_all[idx],
                            peak_mzs_all[idx],
                        ),
                    )
                else:
                    sa = 0.0
                l_idx = vlen.long().clamp(0, len_logp.size(1) - 1)
                sl = self.mass_len_weight * len_logp[idx, l_idx]
                st_out[sub] = sk + sa + self.mass_aa_weight * aalp + sl
                if return_klp:
                    klp_out[sub, :w_sub] = klp
            return st_out, klp_out

        n_len_eff = min(n_len_eff, len_logp.size(-1))
        _, topk_lens = torch.topk(len_logp, k=n_len_eff, dim=-1)
        sampled_lens = topk_lens.clamp(min=max(1, self.min_peptide_len))
        sl_flat = sampled_lens.reshape(-1)
        si_flat = (
            torch.arange(bsz, device=device)
            .unsqueeze(1)
            .expand(-1, n_len_eff)
            .reshape(-1)
        )
        max_p = int(sampled_lens.max().item()) + 1
        ukeys = torch.unique(si_flat * max_p + sl_flat)
        f_sp = ukeys.div(max_p, rounding_mode="trunc").long()
        f_len = (ukeys % max_p).long()
        max_l = int(f_len.max().item())

        init_tk = torch.full(
            (ukeys.size(0), max_l + 2), pad, dtype=torch.long, device=device
        )
        init_tk[:, 0] = bos
        c_idx = torch.arange(max_l + 2, device=device)[None, :]
        init_tk[(c_idx >= 1) & (c_idx <= f_len[:, None])] = unk
        init_tk[c_idx == (f_len[:, None] + 1)] = eos

        fm_logits = _encode_masked_logits(init_tk, f_sp)
        fm_lp_merged, fm_prefer_l = merge_isobaric_il(
            F.log_softmax(fm_logits, dim=-1), i_id, l_id
        )
        fm_row_table = torch.full(
            (bsz, max_l + 1), -1, dtype=torch.long, device=device
        )
        fm_row_table[f_sp, f_len] = torch.arange(ukeys.size(0), device=device)

        def _project_masked(
            masked_toks: torch.Tensor,
            sp_idx: torch.Tensor,
            lengths: torch.Tensor,
            k_out: int,
            precomputed_lp: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
        ):
            if masked_toks.size(0) == 0:
                return (
                    masked_toks[:0],
                    sp_idx[:0],
                    torch.empty(0, device=device),
                )
            if precomputed_lp is not None:
                raw_lp, prefer_l = precomputed_lp
            else:
                logits = _encode_masked_logits(masked_toks, sp_idx)
                raw_lp, prefer_l = merge_isobaric_il(
                    F.log_softmax(logits, dim=-1), i_id, l_id
                )

            lp = raw_lp.clone()
            max_w = int(lengths.max().item())
            pos_range = torch.arange(max_w, device=device)[None, :]
            active_pos = pos_range < lengths[:, None]
            slot_toks = masked_toks[:, 1 : 1 + max_w]
            slot_canon = (
                torch.where(
                    slot_toks == l_id,
                    torch.full_like(slot_toks, i_id),
                    slot_toks,
                )
                if (i_id is not None and l_id is not None)
                else slot_toks
            )
            is_fixed = (
                active_pos
                & (slot_canon != unk)
                & (slot_canon != pad)
                & (slot_canon != bos)
                & (slot_canon != eos)
            )
            if is_fixed.any():
                pinned_lp = torch.full_like(lp[:, 1 : 1 + max_w, :], -torch.inf)
                pinned_lp.scatter_(
                    2,
                    slot_canon.clamp(0, lp.size(-1) - 1).unsqueeze(-1),
                    0.0,
                )
                lp[:, 1 : 1 + max_w, :] = torch.where(
                    is_fixed.unsqueeze(-1),
                    pinned_lp,
                    lp[:, 1 : 1 + max_w, :],
                )

            out_toks, local_rows = mass_constrained_beam_search(
                masked_toks,
                lp,
                lengths,
                precursors[sp_idx, 1],
                precursors[sp_idx, 2],
                res_ids,
                res_masses,
                beam_size=beam_dp,
                output_size=k_out,
                h2o_mass=h2o,
                proton_mass=proton,
                pad_id=pad,
                isotope_errors=iso_seq,
                mass_tolerance_ppm=float(self.precursor_mass_tol),
                label_smoothing=float(
                    getattr(self.decoder, "train_label_smoothing", 0.0)
                ),
            )
            if out_toks.size(0) == 0:
                return out_toks, sp_idx[:0], torch.empty(0, device=device)

            chosen_slots = out_toks[:, 1 : 1 + max_w].clamp(0, raw_lp.size(-1) - 1)
            act_out = pos_range < lengths[local_rows, None]
            fixed_out = is_fixed[local_rows]
            masked_out = act_out & ~fixed_out
            refill_tok_lp = (
                raw_lp[local_rows, 1 : 1 + max_w, :]
                .gather(2, chosen_slots.unsqueeze(-1))
                .squeeze(-1)
            )
            if not fixed_out.any():
                mean_aa_lp = (refill_tok_lp * act_out.float()).sum(dim=1) / lengths[
                    local_rows
                ].float().clamp(min=1.0)
            else:
                fm_rows = fm_row_table[sp_idx[local_rows], lengths[local_rows]]
                fm_tok_lp = (
                    fm_lp_merged[fm_rows, 1 : 1 + max_w, :]
                    .gather(2, chosen_slots.unsqueeze(-1))
                    .squeeze(-1)
                )
                slot_lp_consistent = torch.where(masked_out, refill_tok_lp, fm_tok_lp)
                mean_aa_lp = (slot_lp_consistent * act_out.float()).sum(dim=1) / lengths[
                    local_rows
                ].float().clamp(min=1.0)

            if prefer_l is not None:
                pref_sub = prefer_l[local_rows, 1 : 1 + max_w]
                restored = torch.where(
                    (chosen_slots == i_id) & pref_sub & masked_out,
                    torch.full_like(chosen_slots, l_id),
                    chosen_slots,
                )
                restored = torch.where(fixed_out, slot_toks[local_rows], restored)
                out_toks[:, 1 : 1 + max_w] = torch.where(
                    act_out, restored, out_toks[:, 1 : 1 + max_w]
                )

            return out_toks, sp_idx[local_rows], mean_aa_lp

        max_iter = max(0, int(self.max_iter))
        need_klp = max_iter > 0
        _batched_mass_check = H["batched_mass_check"]
        c0_toks, c0_sp, c0_aalp = _project_masked(
            init_tk,
            f_sp,
            f_len,
            k_out=k_per_len,
            precomputed_lp=(fm_lp_merged, fm_prefer_l),
        )
        pool = [{} for _ in range(bsz)]
        if c0_toks.size(0) > 0:
            st0, klp0 = _score_candidates(
                c0_toks, c0_sp, c0_aalp, return_klp=need_klp
            )
            c0_list = c0_toks.tolist()
            st0_list = st0.tolist()
            klp0_list = klp0.tolist() if klp0 is not None else None
            for i, b in enumerate(c0_sp.tolist()):
                key = tuple(x for x in c0_list[i] if x != pad)
                sc = st0_list[i]
                if key not in pool[b] or sc > pool[b][key][0]:
                    res_klp = klp0_list[i][1 : len(key) - 1] if klp0_list is not None else None
                    pool[b][key] = (sc, c0_toks[i], 0, res_klp)

        valid_vocab = self._valid_residue_vocab_mask(device)
        fb_lp = F.log_softmax(
            fm_logits.masked_fill(~valid_vocab.view(1, 1, -1), -torch.inf),
            dim=-1,
        )
        pr_e = fb_lp.argmax(dim=-1)
        fb_tk = torch.where(init_tk.eq(unk), pr_e, init_tk)
        fb_ok, _ = _batched_mass_check(
            fb_tk, precursors[f_sp, 1], precursors[f_sp, 2]
        )
        fb_list = fb_tk.tolist()
        fb_ok_list = fb_ok.tolist()
        f_sp_list = f_sp.tolist()
        empty_sp = {b for b in range(bsz) if not pool[b]}
        seen_empty = set()
        need_fb_idx = []
        fb_keys = []
        for i, b in enumerate(f_sp_list):
            take_empty = (b in empty_sp) and (b not in seen_empty)
            if fb_ok_list[i] or take_empty:
                key = tuple(x for x in fb_list[i] if x != pad)
                if take_empty and not fb_ok_list[i]:
                    seen_empty.add(b)
                if not (fb_ok_list[i] and key in pool[b]):
                    need_fb_idx.append(i)
                    fb_keys.append(key)
                elif fb_ok_list[i]:
                    seen_empty.add(b)
        if need_fb_idx:
            fb_sel = torch.tensor(need_fb_idx, device=device, dtype=torch.long)
            fb_tk_sub = fb_tk[fb_sel]
            init_sub = init_tk[fb_sel]
            fb_gathered = (
                fb_lp[fb_sel]
                .gather(2, fb_tk_sub.clamp(0, fb_lp.size(-1) - 1).unsqueeze(-1))
                .squeeze(-1)
            )
            fb_aalp_sub = torch.where(
                init_sub.eq(unk), fb_gathered, torch.zeros_like(fb_gathered)
            ).sum(dim=1) / f_len[fb_sel].float().clamp(min=1.0)
            st_fb, klp_fb = _score_candidates(
                fb_tk_sub, f_sp[fb_sel], fb_aalp_sub, return_klp=need_klp
            )
            st_fb_list = st_fb.tolist()
            klp_fb_list = klp_fb.tolist() if klp_fb is not None else None
            for loc_i, orig_i in enumerate(need_fb_idx):
                b = f_sp_list[orig_i]
                if fb_ok_list[orig_i]:
                    key = fb_keys[loc_i]
                    sc = st_fb_list[loc_i]
                    if key not in pool[b] or sc > pool[b][key][0]:
                        res_klp = (
                            klp_fb_list[loc_i][1 : len(key) - 1]
                            if klp_fb_list is not None
                            else None
                        )
                        pool[b][key] = (sc, fb_tk_sub[loc_i], 0, res_klp)
            for loc_i, orig_i in enumerate(need_fb_idx):
                b = f_sp_list[orig_i]
                if not pool[b] and not fb_ok_list[orig_i]:
                    key = fb_keys[loc_i]
                    sc = st_fb_list[loc_i] - 10.0
                    res_klp = (
                        klp_fb_list[loc_i][1 : len(key) - 1]
                        if klp_fb_list is not None
                        else None
                    )
                    pool[b][key] = (sc, fb_tk_sub[loc_i], 0, res_klp)

        visited = [set() for _ in range(bsz)]
        max_k_m = max(2, int(self.mass_refine_max_mask))
        for r in range(1, max_iter + 1):
            rm_seqs, rm_sp, rm_len = [], [], []
            for b in range(bsz):
                top_c = sorted(
                    pool[b].items(), key=lambda x: x[1][0], reverse=True
                )[:beam_size]
                for key, (_, _, _, res_klp) in top_c:
                    L_i = len(key) - 2
                    if L_i < 2 or res_klp is None:
                        continue
                    n_unc = sum(1 for u in res_klp if u < -0.36)
                    if n_unc == 0 and r > 1:
                        continue
                    order_pos = sorted(range(L_i), key=res_klp.__getitem__)
                    if n_unc <= 2:
                        span_sizes = tuple(k for k in (2, 3) if k <= max_k_m)
                    else:
                        lead = min(n_unc, max_k_m)
                        span_sizes = (lead,) + tuple(
                            k for k in range(2, max_k_m + 1) if k != lead
                        )
                    for k_m in span_sizes:
                        if L_i < k_m:
                            continue
                        cand_seq = list(key)
                        for p0 in order_pos[:k_m]:
                            cand_seq[1 + p0] = unk
                        mkey = tuple(cand_seq)
                        if mkey not in visited[b]:
                            visited[b].add(mkey)
                            rm_seqs.append(cand_seq)
                            rm_sp.append(b)
                            rm_len.append(L_i)
                            break

            if not rm_seqs:
                break
            max_rm_w = max(len(s) for s in rm_seqs)
            rm_pad_cpu = torch.full(
                (len(rm_seqs), max_rm_w), pad, dtype=torch.long
            )
            for idx_r, s in enumerate(rm_seqs):
                rm_pad_cpu[idx_r, : len(s)] = torch.tensor(s, dtype=torch.long)
            rm_pad = rm_pad_cpu.to(device, non_blocking=True)
            rm_sp_t = torch.tensor(rm_sp, device=device, dtype=torch.long)
            rm_len_t = torch.tensor(rm_len, device=device, dtype=torch.long)
            new_toks, new_sp, new_aalp = _project_masked(
                rm_pad, rm_sp_t, rm_len_t, k_out=min(3, beam_size)
            )
            if new_toks.size(0) == 0:
                continue

            want_klp_next = r < max_iter
            st_n, klp_n = _score_candidates(
                new_toks, new_sp, new_aalp, return_klp=want_klp_next
            )
            nt_list = new_toks.tolist()
            st_n_list = st_n.tolist()
            klp_n_list = klp_n.tolist() if klp_n is not None else None
            for i, b in enumerate(new_sp.tolist()):
                key = tuple(x for x in nt_list[i] if x != pad)
                sc = st_n_list[i]
                if key not in pool[b] or sc > pool[b][key][0]:
                    if klp_n_list is not None:
                        res_klp = klp_n_list[i][1 : len(key) - 1]
                    elif key in pool[b]:
                        res_klp = pool[b][key][3]
                    else:
                        res_klp = None
                    pool[b][key] = (sc, new_toks[i], r, res_klp)

        finalized = {}
        n_keep_top = max(1, int(self.top_match))
        for b in range(bsz):
            ranked = sorted(pool[b].values(), key=lambda x: x[0], reverse=True)[
                :n_keep_top
            ]
            if not ranked:
                finalized[b] = []
                continue
            s_max = ranked[0][0]
            log_z = s_max + math.log(
                sum(
                    math.exp(cand_score - s_max)
                    for cand_score, _, _, _ in ranked
                )
            )
            finalized[b] = [
                self.finalized_hypos(
                    step_idx,
                    tok,
                    self._candidate_score_tensor(
                        tok, cand_score + (cand_score - log_z)
                    ),
                    ignore_ids=self.extra_ignored_ids,
                )
                for cand_score, tok, step_idx, _ in ranked
            ]
        return finalized

    @torch.no_grad()
    def predict_phase1(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        n_len: Optional[int] = None,
    ) -> Tuple[dict, Optional[dict]]:
        """Phase 1: Backbone MLM fill + mass check.

        Returns
        -------
        finalized_p1 : dict
            {batch_idx: [hypo_dict]} for spectra resolved at Phase 1.
        phase2_state : dict or None
            State needed for Phase 2, or None if all spectra resolved.
        """
        if n_len is None:
            n_len = self.phase1_top_lengths
        if getattr(self, "mass_constrained_decoding", False):
            return self.predict_mass_constrained(spectra, precursors, n_len=n_len), None

        H = self._make_helpers(spectra.device)
        _batched_mass_check = H['batched_mass_check']
        _del_score = H['del_score']
        amp_ctx = H['amp_ctx']
        pad, bos, eos, unk = H['pad'], H['bos'], H['eos'], H['unk']
        beam_size = H['beam_size']
        device = H['device']

        with amp_ctx:
            memory, mem_mask = self.encoder(spectra)
        bsz = spectra.size(0)

        with amp_ctx:
            masses = self.decoder.mass_encoder(precursors[:, None, 0])
            charge_idx = precursors[:, 1].to(torch.long) - 1
            charge_idx = charge_idx.clamp(0, self.decoder.max_charge - 1)
            charges_emb = self.decoder.charge_encoder(charge_idx).unsqueeze(1)
            prec_emb_all = masses + charges_emb

            length_logits = self.decoder.forward_length_prediction(
                prec_emb_all, memory, mem_mask,
            )
        length_logits_f = length_logits.float()
        length_probs = F.softmax(length_logits_f, dim=-1)
        n_len = min(max(1, int(n_len)), length_probs.size(-1))
        _, topk_indices = torch.topk(length_probs, k=n_len, dim=-1)
        sampled_lens = topk_indices.clamp(min=1)

        # Vectorized unique-length expansion: avoid per-spectrum .unique() + .item()
        # Create (spec_idx, length) pairs for all candidates, then dedup on GPU
        sl_flat = sampled_lens.reshape(-1)  # [bsz * n_len]
        si_flat = torch.arange(bsz, device=device).unsqueeze(1).expand(-1, n_len).reshape(-1)
        # Combine (spec_idx, length) into a single key for dedup
        max_possible_len = sampled_lens.max().item() + 1
        combined_keys = si_flat * max_possible_len + sl_flat
        unique_keys = torch.unique(combined_keys)
        # Recover spec_idx and length from unique keys
        flat_spec_idx_t = unique_keys.div(max_possible_len, rounding_mode='trunc').long()
        flat_lengths_t = (unique_keys % max_possible_len).long()
        BK = unique_keys.size(0)
        flat_spec_idx = flat_spec_idx_t.tolist()  # 1 bulk transfer
        flat_lengths = flat_lengths_t.tolist()     # 1 bulk transfer
        max_l = max(flat_lengths) if flat_lengths else 1

        init_tokens_all = torch.full(
            (BK, max_l + 2), pad, dtype=torch.long, device=device,
        )
        init_tokens_all[:, 0] = bos
        col_idx = torch.arange(max_l + 2, device=device).unsqueeze(0)
        unk_mask = (col_idx >= 1) & (col_idx <= flat_lengths_t.unsqueeze(1))
        eos_mask = col_idx == (flat_lengths_t.unsqueeze(1) + 1)
        init_tokens_all[unk_mask] = unk
        init_tokens_all[eos_mask] = eos

        prec_emb_exp = prec_emb_all[flat_spec_idx_t]
        memory_exp = memory[flat_spec_idx_t]
        mem_mask_exp = mem_mask[flat_spec_idx_t]

        with amp_ctx:
            feats_all, _ = self.decoder.extract_features(
                init_tokens_all, precursors_out=prec_emb_exp,
                encoder_out=memory_exp, encoder_out_mask=mem_mask_exp,
                precursor_masses=precursors[flat_spec_idx_t, 0],
            )
            logits_all = self.decoder.output_projection(feats_all)
        word_beam_size = max(1, int(self.phase1_word_beam_size))
        if word_beam_size == 1:
            pred_ids_all = logits_all.argmax(dim=-1)
            is_unk_all = init_tokens_all.eq(unk)
            cand_tokens_all = torch.where(
                is_unk_all, pred_ids_all, init_tokens_all,
            )
            cand_spec_idx_t = flat_spec_idx_t
            cand_spec_idx = flat_spec_idx
        else:
            valid_vocab = self._valid_residue_vocab_mask(device)
            log_probs_all = F.log_softmax(
                logits_all.float().masked_fill(
                    ~valid_vocab.view(1, 1, -1),
                    -torch.inf,
                ),
                dim=-1,
            )
            cand_tokens_all, cand_spec_idx_t = self._batched_top_word_beam_tokens(
                init_tokens_all,
                log_probs_all,
                flat_spec_idx_t,
                flat_lengths_t,
                word_beam_size,
                pad,
            )
            cand_spec_idx = cand_spec_idx_t.detach().cpu().tolist()
        scores_all = _del_score(
            cand_tokens_all,
            prec_emb_all[cand_spec_idx_t],
            memory[cand_spec_idx_t],
            mem_mask[cand_spec_idx_t],
            pmass=precursors[cand_spec_idx_t, 0],
            spectra=spectra[cand_spec_idx_t],
        )
        finalized_p1 = {}
        need_refinement = []
        spec_init_beams = {}

        cand_charges = precursors[cand_spec_idx_t, 1]
        cand_mzs = precursors[cand_spec_idx_t, 2]
        cand_ok, _ = _batched_mass_check(cand_tokens_all, cand_charges, cand_mzs)

        spec_cands = {b_idx: [] for b_idx in range(bsz)}
        scores_all_cpu = scores_all.tolist()
        cand_ok_cpu = cand_ok.tolist()
        for i in range(cand_tokens_all.size(0)):
            spec_cands[cand_spec_idx[i]].append(
                (scores_all_cpu[i], cand_tokens_all[i], cand_ok_cpu[i])
            )

        _diag_backbone_ok = 0
        p1_ranked = {}
        for b_idx in range(bsz):
            mass_matched = [
                (s, tok) for s, tok, ok in spec_cands[b_idx] if ok
            ]
            if mass_matched:
                p1_ranked[b_idx] = self._rank_candidates(
                    mass_matched,
                    spectra[b_idx],
                )[: max(1, self.top_match)]
                _diag_backbone_ok += 1
            else:
                need_refinement.append(b_idx)
                all_cands = [(s, tok) for s, tok, _ in spec_cands[b_idx]]
                init_beam_size = (
                    len(all_cands) if word_beam_size > 1 else beam_size
                )
                spec_init_beams[b_idx] = [
                    (s, tok.clone())
                    for s, tok in self._rank_candidates_for_beam(
                        all_cands,
                        spectra[b_idx],
                        init_beam_size,
                    )[:init_beam_size]
                ]
        if p1_ranked and self.fragment_boundary_mlp is not None:
            p1_b_list = sorted(p1_ranked.keys())
            top1_toks = pad_sequence(
                [p1_ranked[b][0][1] for b in p1_b_list],
                batch_first=True,
                padding_value=pad,
            )
            b_idx_t = torch.tensor(p1_b_list, dtype=torch.long, device=device)
            p1_conf = _del_score(
                top1_toks,
                prec_emb_all[b_idx_t],
                memory[b_idx_t],
                mem_mask[b_idx_t],
                pmass=precursors[b_idx_t, 0],
                spectra=None,
            ).tolist()
            for b_idx, base_c in zip(p1_b_list, p1_conf):
                p1_ranked[b_idx] = [
                    (base_c - 1e-4 * r_i, tok)
                    for r_i, (_, tok) in enumerate(p1_ranked[b_idx])
                ]
        for b_idx, ranked_mass in p1_ranked.items():
            finalized_p1[b_idx] = [
                self.finalized_hypos(
                    0,
                    tok,
                    self._candidate_score_tensor(tok, score),
                    ignore_ids=self.extra_ignored_ids,
                )
                for score, tok in ranked_mass
            ]
        logger.debug(f"predict_phase1: bsz={bsz}, backbone_ok={_diag_backbone_ok}, need_ref={len(need_refinement)}")

        if not need_refinement:
            return finalized_p1, None

        n_ref = len(need_refinement)
        ref_indices = torch.tensor(need_refinement, device=device, dtype=torch.long)
        memory_ref = memory[ref_indices]
        mem_mask_ref = mem_mask[ref_indices]
        prec_emb_ref = prec_emb_all[ref_indices]
        precursors_ref = precursors[ref_indices]

        with amp_ctx:
            cached_cross_kv_ref = self.decoder.precompute_cross_kv(memory_ref)

        ref_beams = [spec_init_beams[need_refinement[a]] for a in range(n_ref)]

        phase2_state = {
            'memory_ref': memory_ref,
            'mem_mask_ref': mem_mask_ref,
            'prec_emb_ref': prec_emb_ref,
            'precursors_ref': precursors_ref,
            'spectra_ref': spectra[ref_indices],
            'cached_cross_kv_ref': cached_cross_kv_ref,
            'ref_beams': ref_beams,
            'need_refinement_indices': need_refinement,
        }
        return finalized_p1, phase2_state

    @torch.no_grad()
    def predict_phase2(self, phase2_state: dict) -> List[Optional[List[Dict]]]:
        """Phase 2: Iterative remask/replace refinement.

        Parameters
        ----------
        phase2_state : dict
            Merged state from one or more predict_phase1 calls.

        Returns
        -------
        List[Optional[List[Dict]]]
            One finalized hypo list per Phase 2 spectrum (indexed 0..n_ref-1).
        """
        memory_ref = phase2_state['memory_ref']
        mem_mask_ref = phase2_state['mem_mask_ref']
        prec_emb_ref = phase2_state['prec_emb_ref']
        precursors_ref = phase2_state['precursors_ref']
        spectra_ref = phase2_state['spectra_ref']
        cached_cross_kv_ref = phase2_state['cached_cross_kv_ref']
        ref_beams = phase2_state['ref_beams']

        device = memory_ref.device
        n_ref = memory_ref.size(0)

        H = self._make_helpers(device)
        _batched_mass_check = H['batched_mass_check']
        _del_score = H['del_score']
        _dedup_beams = H['dedup_beams']
        amp_ctx = H['amp_ctx']
        pad, bos, eos, unk = H['pad'], H['bos'], H['eos'], H['unk']
        beam_size = H['beam_size']

        ref_mass_cands = [[] for _ in range(n_ref)]
        ref_resolved_iter = [-1] * n_ref
        ref_first_match_iter = [-1] * n_ref
        _early_stop_patience = self.phase2_early_stop_patience
        active = list(range(n_ref))
        ref_fixed_positions = [dict() for _ in range(n_ref)]

        init_beams = [
            [(s, tok.clone()) for s, tok in beams]
            for beams in ref_beams
        ]

        def _beam_key(tokens: torch.Tensor) -> Tuple[int, ...]:
            return tuple(
                int(x) for x in tokens.detach().cpu().tolist() if int(x) != pad
            )

        def _remember_fixed(a: int, tokens: torch.Tensor, fixed: frozenset) -> None:
            key = _beam_key(tokens)
            old = ref_fixed_positions[a].get(key)
            ref_fixed_positions[a][key] = fixed if old is None else old | fixed

        for a, beams in enumerate(ref_beams):
            for _, tok in beams:
                _remember_fixed(a, tok, frozenset())

        for iteration in range(self.max_iter):
            if not active:
                break

            flat_toks = []
            flat_local_idx = []
            flat_fixed = []
            for a in active:
                for _, tok in ref_beams[a]:
                    flat_toks.append(tok)
                    flat_local_idx.append(a)
                    flat_fixed.append(
                        ref_fixed_positions[a].get(_beam_key(tok), frozenset())
                    )

            n_flat = len(flat_toks)
            if n_flat == 0:
                break

            tok_batch = pad_sequence(flat_toks, batch_first=True, padding_value=pad)
            flat_local_t = torch.tensor(flat_local_idx, dtype=torch.long, device=device)

            flat_mem = memory_ref[flat_local_t]
            flat_mmask = mem_mask_ref[flat_local_t]
            flat_prec = prec_emb_ref[flat_local_t]

            _use_cache = n_flat <= 1024
            if _use_cache:
                flat_cached_kv = [
                    (kv[0][flat_local_t], kv[1][flat_local_t])
                    for kv in cached_cross_kv_ref
                ]
            else:
                flat_cached_kv = None

            with amp_ctx:
                del_logp, _ = self.decoder.forward_word_del(
                    normalize=True, precursors=flat_prec,
                    encoder_out=flat_mem, encoder_out_mask=flat_mmask,
                    prev_output_tokens=tok_batch,
                    cached_cross_kv=flat_cached_kv,
                )

            del_results = {
                a: [(s, tok.clone()) for s, tok in ref_beams[a]]
                for a in active
            }

            if del_logp is not None:
                replace_logp = del_logp[:, :, 1].float()
                replace_valid = (
                    (tok_batch != pad)
                    & (tok_batch != bos)
                    & (tok_batch != eos)
                    & (tok_batch != unk)
                )
                fixed_mask = torch.zeros_like(replace_valid)
                for row_idx, fixed in enumerate(flat_fixed):
                    for pos in fixed:
                        if 0 <= pos < fixed_mask.size(1):
                            fixed_mask[row_idx, pos] = True
                replace_valid = replace_valid & ~fixed_mask
                replace_logp = replace_logp.masked_fill(~replace_valid, -torch.inf)
                n_replace = min(1, replace_logp.size(1))
                rep_scores, rep_pos = replace_logp.topk(n_replace, dim=1)
                rep_choices = torch.isfinite(rep_scores).nonzero(as_tuple=False)
                if rep_choices.numel() > 0:
                    rep_rows = rep_choices[:, 0]
                    rep_rank = rep_choices[:, 1]
                    rep_positions = rep_pos[rep_rows, rep_rank]
                    rep_input = tok_batch[rep_rows].clone()
                    rep_input[
                        torch.arange(rep_rows.size(0), device=device),
                        rep_positions,
                    ] = unk
                    rep_local_t = flat_local_t[rep_rows]
                    rep_mem = memory_ref[rep_local_t]
                    rep_mmask = mem_mask_ref[rep_local_t]
                    rep_prec = prec_emb_ref[rep_local_t]
                    if flat_cached_kv is not None:
                        rep_cached_kv = [
                            (kv[0][rep_rows], kv[1][rep_rows])
                            for kv in flat_cached_kv
                        ]
                    else:
                        rep_cached_kv = None
                    with amp_ctx:
                        rep_word_logp, _ = self.decoder.forward_word_fill(
                            normalize=True,
                            precursors=rep_prec,
                            encoder_out=rep_mem,
                            encoder_out_mask=rep_mmask,
                            prev_output_tokens=rep_input,
                            cached_cross_kv=rep_cached_kv,
                        )
                    valid_vocab = self._valid_residue_vocab_mask(device)
                    rep_word_logp = rep_word_logp.masked_fill(
                        ~valid_vocab.view(1, 1, -1),
                        -torch.inf,
                    )
                    rep_logits = rep_word_logp[
                        torch.arange(rep_rows.size(0), device=device),
                        rep_positions,
                    ]
                    k_rep = min(beam_size, rep_logits.size(-1))
                    rep_fill_scores, rep_ids = rep_logits.topk(k_rep, dim=-1)
                    rep_filled = rep_input.unsqueeze(1).expand(
                        -1, k_rep, -1,
                    ).reshape(rep_rows.size(0) * k_rep, -1).clone()
                    rep_positions_exp = rep_positions.unsqueeze(1).expand(
                        -1, k_rep,
                    ).reshape(-1)
                    rep_filled[
                        torch.arange(rep_filled.size(0), device=device),
                        rep_positions_exp,
                    ] = rep_ids.reshape(-1)
                    rep_local_exp = rep_local_t.unsqueeze(1).expand(
                        -1, k_rep,
                    ).reshape(-1)
                    rep_scores_all = _del_score(
                        rep_filled,
                        prec_emb_ref[rep_local_exp],
                        memory_ref[rep_local_exp],
                        mem_mask_ref[rep_local_exp],
                        pmass=precursors_ref[rep_local_exp, 0],
                        spectra=spectra_ref[rep_local_exp],
                    )
                    rep_valid_len = (
                        (rep_filled != pad)
                        & (rep_filled != bos)
                        & (rep_filled != eos)
                    ).float().sum(dim=1).clamp(min=1.0)
                    rep_scores_all = rep_scores_all + (
                        rep_fill_scores.float().reshape(-1) / rep_valid_len
                    )
                    rep_ok, _ = _batched_mass_check(
                        rep_filled,
                        precursors_ref[rep_local_exp, 1],
                        precursors_ref[rep_local_exp, 2],
                    )
                    rep_scores_cpu = rep_scores_all.tolist()
                    rep_ok_cpu = rep_ok.tolist()
                    rep_ref_indices = []
                    rep_fixed_out = []
                    for row, pos in zip(rep_rows.tolist(), rep_positions.tolist()):
                        a_row = flat_local_idx[row]
                        fixed = flat_fixed[row] | {int(pos)}
                        _remember_fixed(a_row, flat_toks[row], fixed)
                        rep_ref_indices.extend([a_row] * k_rep)
                        rep_fixed_out.extend([fixed] * k_rep)
                    for i in range(rep_filled.size(0)):
                        a = rep_ref_indices[i]
                        s = rep_scores_cpu[i]
                        tok = rep_filled[i]
                        _remember_fixed(a, tok, rep_fixed_out[i])
                        del_results[a].append((s, tok.clone()))
                        if rep_ok_cpu[i]:
                            ref_mass_cands[a].append((s, tok.clone()))
                            if ref_resolved_iter[a] < 0:
                                ref_resolved_iter[a] = iteration
                            if ref_first_match_iter[a] < 0:
                                ref_first_match_iter[a] = iteration

            # === Dedup + batched mass check across ALL spectra at once ===
            del_mass_status = {}
            all_dr_toks = []
            all_dr_charges = []
            all_dr_mzs = []
            dr_spec_offsets = {}  # a -> (start_idx, count) in flat arrays
            flat_offset = 0
            for a in active:
                del_results[a] = _dedup_beams(del_results[a])
                n_cands = len(del_results[a])
                if n_cands > 0:
                    for _, tok in del_results[a]:
                        all_dr_toks.append(tok)
                    all_dr_charges.extend([precursors_ref[a, 1]] * n_cands)
                    all_dr_mzs.extend([precursors_ref[a, 2]] * n_cands)
                    dr_spec_offsets[a] = (flat_offset, n_cands)
                    flat_offset += n_cands
                else:
                    dr_spec_offsets[a] = (0, 0)

            if all_dr_toks:
                all_dr_tok_batch = pad_sequence(
                    all_dr_toks, batch_first=True, padding_value=pad,
                )
                all_dr_ch = torch.stack(all_dr_charges)
                all_dr_mz = torch.stack(all_dr_mzs)
                all_dr_ok, all_dr_exc = _batched_mass_check(
                    all_dr_tok_batch, all_dr_ch, all_dr_mz,
                )
                all_dr_ok_cpu = all_dr_ok.tolist()
                all_dr_exc_cpu = all_dr_exc.tolist()
            else:
                all_dr_ok_cpu = []
                all_dr_exc_cpu = []

            for a in active:
                off, cnt = dr_spec_offsets[a]
                if cnt > 0:
                    del_mass_status[a] = list(zip(
                        all_dr_ok_cpu[off:off+cnt],
                        all_dr_exc_cpu[off:off+cnt],
                    ))
                    for j, (s, tok) in enumerate(del_results[a]):
                        if all_dr_ok_cpu[off + j] and not any(
                            torch.equal(tok, ct) for _, ct in ref_mass_cands[a]
                        ):
                            ref_mass_cands[a].append((s, tok.clone()))
                            if ref_resolved_iter[a] < 0:
                                ref_resolved_iter[a] = iteration
                            if ref_first_match_iter[a] < 0:
                                ref_first_match_iter[a] = iteration
                else:
                    del_mass_status[a] = []

            still_active = []
            _diag_del_mass_ok = 0
            for a in active:
                if (ref_first_match_iter[a] >= 0
                        and iteration - ref_first_match_iter[a] > _early_stop_patience):
                    _diag_del_mass_ok += 1
                    continue
                filtered = []
                for j, (s, tok) in enumerate(del_results[a]):
                    if del_mass_status[a][j][0]:
                        continue
                    key = _beam_key(tok)
                    n_res = sum(1 for x in key if x not in (bos, eos, unk))
                    if len(ref_fixed_positions[a].get(key, ())) >= n_res:
                        continue
                    filtered.append((s, tok))
                if not filtered:
                    continue
                ref_beams[a] = filtered
                still_active.append(a)
            logger.debug(f"iter={iteration}: active={len(active)}, early_stop={_diag_del_mass_ok}, next={len(still_active)}")

            if not still_active:
                break
            new_active = []
            for a in still_active:
                candidates = self._rank_candidates_for_beam(
                    ref_beams[a],
                    spectra_ref[a],
                    beam_size,
                )
                if candidates:
                    candidates = candidates[:beam_size]
                ref_beams[a] = candidates
                new_active.append(a)
            active = new_active
            logger.debug(f"iter={iteration} end: active={len(active)}, mass_cands={sum(1 for mc in ref_mass_cands if mc)}")

        # Finalize
        finalized_p2 = [None] * n_ref
        _diag_final_mass = 0
        _diag_final_fallback = 0
        _diag_final_empty = 0
        p2_ranked = {}
        for a in range(n_ref):
            if ref_mass_cands[a]:
                ranked_final = self._rank_candidates(
                    ref_mass_cands[a],
                    spectra_ref[a],
                )
                _diag_final_mass += 1
            elif init_beams[a]:
                ranked_final = self._rank_candidates_for_beam(
                    init_beams[a],
                    spectra_ref[a],
                    max(1, self.top_match),
                )
                _diag_final_fallback += 1
            else:
                finalized_p2[a] = []
                _diag_final_empty += 1
                continue
            p2_ranked[a] = ranked_final[: max(1, self.top_match)]

        if p2_ranked and self.fragment_boundary_mlp is not None:
            p2_a_list = sorted(a for a, rf in p2_ranked.items() if rf)
            if p2_a_list:
                top1_toks = pad_sequence(
                    [p2_ranked[a][0][1] for a in p2_a_list],
                    batch_first=True,
                    padding_value=pad,
                )
                a_idx_t = torch.tensor(
                    p2_a_list, dtype=torch.long, device=device
                )
                p2_conf = _del_score(
                    top1_toks,
                    prec_emb_ref[a_idx_t],
                    memory_ref[a_idx_t],
                    mem_mask_ref[a_idx_t],
                    cached_kv=(
                        [(kv[0][a_idx_t], kv[1][a_idx_t]) for kv in cached_cross_kv_ref]
                        if len(p2_a_list) <= 1024 and cached_cross_kv_ref is not None
                        else None
                    ),
                    pmass=precursors_ref[a_idx_t, 0],
                    spectra=None,
                ).tolist()
                for a, base_c in zip(p2_a_list, p2_conf):
                    p2_ranked[a] = [
                        (base_c - 1e-4 * r_i, tok)
                        for r_i, (_, tok) in enumerate(p2_ranked[a])
                    ]

        for a, top_final in p2_ranked.items():
            finalized_p2[a] = [
                self.finalized_hypos(
                    ref_resolved_iter[a],
                    tok,
                    self._candidate_score_tensor(tok, score),
                    ignore_ids=self.extra_ignored_ids,
                )
                for score, tok in top_final
            ]
        logger.debug(f"finalize: n_ref={n_ref}, mass_matched={_diag_final_mass}, fallback={_diag_final_fallback}, empty={_diag_final_empty}")
        return finalized_p2

    def _merge_phase2_states(self, states: List[dict]) -> dict:
        """Merge Phase 2 states from multiple predict_phase1 calls."""
        if len(states) == 1:
            return states[0]

        device = states[0]['memory_ref'].device

        # Check if n_peaks matches across all states (common case)
        n_peaks_list = [s['memory_ref'].size(1) for s in states]
        same_n_peaks = all(n == n_peaks_list[0] for n in n_peaks_list)

        if same_n_peaks:
            # Fast path: direct concatenation
            merged = {
                'memory_ref': torch.cat([s['memory_ref'] for s in states], dim=0),
                'mem_mask_ref': torch.cat([s['mem_mask_ref'] for s in states], dim=0),
                'prec_emb_ref': torch.cat([s['prec_emb_ref'] for s in states], dim=0),
                'precursors_ref': torch.cat([s['precursors_ref'] for s in states], dim=0),
                'spectra_ref': torch.cat([s['spectra_ref'] for s in states], dim=0),
                'ref_beams': sum([s['ref_beams'] for s in states], []),
                'cached_cross_kv_ref': [
                    (torch.cat([s['cached_cross_kv_ref'][l][0] for s in states], dim=0),
                     torch.cat([s['cached_cross_kv_ref'][l][1] for s in states], dim=0))
                    for l in range(len(states[0]['cached_cross_kv_ref']))
                ],
            }
        else:
            # Slow path: pad to max n_peaks, recompute KV cache
            max_n_peaks = max(n_peaks_list)
            max_spectrum_peaks = max(s['spectra_ref'].size(1) for s in states)
            memory_refs = []
            mem_mask_refs = []
            spectra_refs = []
            for s in states:
                m = s['memory_ref']
                mask = s['mem_mask_ref']
                spec = s['spectra_ref']
                if m.size(1) < max_n_peaks:
                    pad_size = max_n_peaks - m.size(1)
                    m = F.pad(m, (0, 0, 0, pad_size))
                    mask = F.pad(mask, (0, pad_size), value=True)
                if spec.size(1) < max_spectrum_peaks:
                    spec = F.pad(spec, (0, 0, 0, max_spectrum_peaks - spec.size(1)))
                memory_refs.append(m)
                mem_mask_refs.append(mask)
                spectra_refs.append(spec)

            merged_memory = torch.cat(memory_refs, dim=0)
            merged = {
                'memory_ref': merged_memory,
                'mem_mask_ref': torch.cat(mem_mask_refs, dim=0),
                'prec_emb_ref': torch.cat([s['prec_emb_ref'] for s in states], dim=0),
                'precursors_ref': torch.cat([s['precursors_ref'] for s in states], dim=0),
                'spectra_ref': torch.cat(spectra_refs, dim=0),
                'ref_beams': sum([s['ref_beams'] for s in states], []),
            }
            is_cuda = device.type == 'cuda'
            amp_ctx = (torch.autocast(device_type='cuda', dtype=torch.bfloat16)
                       if is_cuda else torch.autocast(device_type='cpu', enabled=False))
            with amp_ctx:
                merged['cached_cross_kv_ref'] = self.decoder.precompute_cross_kv(merged_memory)

        logger.debug(f"merge_phase2: {len(states)} states, n_ref={merged['memory_ref'].size(0)}, same_n_peaks={same_n_peaks}")
        return merged

    @torch.no_grad()
    def predict_iterative(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        n_len: int = 5,
    ) -> List[List[Dict]]:
        """Predict peptides: backbone → mass check → delete → replace.

        Wrapper that calls predict_phase1 + predict_phase2 sequentially.
        Used by predict_step (non-eval) and as a fallback.
        """
        if n_len is None:
            n_len = self.phase1_top_lengths
        finalized_p1, phase2_state = self.predict_phase1(spectra, precursors, n_len)
        bsz = spectra.size(0)
        finalized = [None] * bsz

        # Fill Phase 1 results
        for b_idx, hypo_list in finalized_p1.items():
            finalized[b_idx] = hypo_list

        # Run Phase 2 if needed
        if phase2_state is not None:
            need_ref = phase2_state['need_refinement_indices']
            finalized_p2 = self.predict_phase2(phase2_state)
            for a, bi in enumerate(need_ref):
                finalized[bi] = finalized_p2[a] if finalized_p2[a] is not None else []

        # Fill remaining
        for i in range(bsz):
            if finalized[i] is None:
                finalized[i] = []

        return finalized

    def finalized_hypos(
        self, step, prev_out_token, prev_out_score, ignore_ids=None
    ):

        if ignore_ids is None:
            # 默认只丢弃 pad
            ignore_ids = [self.decoder.pad]
        # 转成 tensor 放到同设备
        ignore = torch.tensor(
            ignore_ids,
            device=prev_out_token.device,
            dtype=prev_out_token.dtype,
        )

        # 比较并聚合：先扩成 (L, len(ignore)),再 any(dim=1)
        mask = ~(prev_out_token.unsqueeze(-1) == ignore).any(dim=1)
        # mask[i]=True 表示保留该 token

        # 2) 用 mask 取出所有“有效”token
        tokens = prev_out_token[mask]

        # 3) 如果有分数,一起按照同样的 mask 过滤并计算平均分
        if prev_out_score is None or len(prev_out_score[mask]) == 0:
            scores, score = None, None
        else:
            scores = prev_out_score[mask]
            score = scores.mean()

        sequence = "".join(self.decoder.detokenize(tokens))
        # 5) 把这些信息打包返回
        return {
            "steps": step,  # 第几步/轮生成
            "tokens": prev_out_token,  # token id 序列
            "sequence": sequence,  # 去 pad 之后的 token id 序列
            "positional_scores": scores,  # 每个 token 的分数（可选）
            "score": score,  # 平均分（可选）
        }

    def _linear_backbone_mask_prob(self, progress: float) -> float:
        ramp_progress = min(progress / self.backbone_mask_ramp_end, 1.0)
        return self.backbone_mask_min_prob + (
            self.backbone_mask_max_prob - self.backbone_mask_min_prob
        ) * ramp_progress

    @staticmethod
    def _sample_uniform_mask_prob(
        low: float, high: float, device: torch.device,
    ) -> float:
        if high <= low:
            return float(low)
        return float(
            torch.empty((), device=device).uniform_(low, high).item()
        )

    def _mixed_backbone_mask_prob(
        self, progress: float, device: torch.device,
    ) -> float:
        """Sample a mask rate that mixes bootstrap and de novo objectives."""
        u = float(torch.rand((), device=device).item())

        if progress < 0.05:
            if u < 0.60:
                return self._sample_uniform_mask_prob(0.10, 0.20, device)
            if u < 0.85:
                return self._sample_uniform_mask_prob(0.40, 0.70, device)
            return self._sample_uniform_mask_prob(0.80, 1.00, device)

        if progress < 0.25:
            phase = (progress - 0.05) / 0.20
            base = 0.15 + (0.45 - 0.15) * phase
            if u < 0.40:
                return base
            if u < 0.75:
                return self._sample_uniform_mask_prob(0.60, 0.90, device)
            return 1.00

        if progress < 0.55:
            phase = (progress - 0.25) / 0.30
            base = 0.45 + (0.80 - 0.45) * phase
            if u < 0.25:
                return base
            if u < 0.65:
                return self._sample_uniform_mask_prob(0.80, 0.95, device)
            return 1.00

        if u < 0.10:
            return self._sample_uniform_mask_prob(0.15, 0.30, device)
        if u < 0.50:
            return self._sample_uniform_mask_prob(0.80, 0.95, device)
        return 1.00

    def _smooth_mixed_backbone_mask_prob(
        self, progress: float, device: torch.device,
    ) -> float:
        """Mixed scratch curriculum without a sharp high-mask phase change."""
        u = float(torch.rand((), device=device).item())

        if progress < 0.05:
            if u < 0.55:
                return self._sample_uniform_mask_prob(0.10, 0.22, device)
            if u < 0.88:
                return self._sample_uniform_mask_prob(0.35, 0.65, device)
            return self._sample_uniform_mask_prob(0.75, 1.00, device)

        if progress < 0.25:
            phase = (progress - 0.05) / 0.20
            base = 0.18 + (0.50 - 0.18) * phase
            if u < 0.35:
                return base
            if u < 0.78:
                return self._sample_uniform_mask_prob(0.50, 0.78, device)
            if u < 0.95:
                return self._sample_uniform_mask_prob(0.80, 0.95, device)
            return 1.00

        if progress < 0.50:
            phase = (progress - 0.25) / 0.25
            base = 0.50 + (0.68 - 0.50) * phase
            if u < 0.35:
                return base
            if u < 0.85:
                return self._sample_uniform_mask_prob(0.62, 0.84, device)
            if u < 0.97:
                return self._sample_uniform_mask_prob(0.85, 0.95, device)
            return 1.00

        if progress < 0.75:
            phase = (progress - 0.50) / 0.25
            base = 0.68 + (0.78 - 0.68) * phase
            if u < 0.25:
                return base
            if u < 0.75:
                return self._sample_uniform_mask_prob(0.72, 0.90, device)
            if u < 0.95:
                return self._sample_uniform_mask_prob(0.88, 0.98, device)
            return 1.00

        if u < 0.12:
            return self._sample_uniform_mask_prob(0.40, 0.65, device)
        if u < 0.45:
            return self._sample_uniform_mask_prob(0.70, 0.88, device)
        if u < 0.85:
            return self._sample_uniform_mask_prob(0.84, 0.96, device)
        return 1.00

    def _long_bootstrap_backbone_mask_prob(
        self, progress: float, device: torch.device,
    ) -> float:
        """Long scratch curriculum with delayed high/full-mask dominance."""
        u = float(torch.rand((), device=device).item())

        if progress < 0.10:
            if u < 0.70:
                return self._sample_uniform_mask_prob(0.08, 0.20, device)
            if u < 0.95:
                return self._sample_uniform_mask_prob(0.30, 0.55, device)
            return self._sample_uniform_mask_prob(0.75, 1.00, device)

        if progress < 0.30:
            phase = (progress - 0.10) / 0.20
            base = 0.18 + (0.40 - 0.18) * phase
            if u < 0.55:
                return base
            if u < 0.85:
                return self._sample_uniform_mask_prob(0.45, 0.70, device)
            return self._sample_uniform_mask_prob(0.80, 1.00, device)

        if progress < 0.60:
            phase = (progress - 0.30) / 0.30
            base = 0.40 + (0.70 - 0.40) * phase
            if u < 0.40:
                return base
            if u < 0.80:
                return self._sample_uniform_mask_prob(0.65, 0.90, device)
            return 1.00

        if progress < 0.80:
            phase = (progress - 0.60) / 0.20
            base = 0.70 + (0.85 - 0.70) * phase
            if u < 0.25:
                return base
            if u < 0.70:
                return self._sample_uniform_mask_prob(0.80, 0.95, device)
            return 1.00

        if u < 0.10:
            return self._sample_uniform_mask_prob(0.35, 0.55, device)
        if u < 0.50:
            return self._sample_uniform_mask_prob(0.80, 0.95, device)
        return 1.00

    def _backbone_mask_prob(
        self, step: int, total_steps: int, device: torch.device,
    ) -> float:
        progress = step / max(total_steps, 1)
        if self.backbone_mask_schedule == "mixed":
            return self._mixed_backbone_mask_prob(progress, device)
        if self.backbone_mask_schedule == "long_bootstrap":
            return self._long_bootstrap_backbone_mask_prob(progress, device)
        if self.backbone_mask_schedule == "smooth_mixed":
            return self._smooth_mixed_backbone_mask_prob(progress, device)
        return self._linear_backbone_mask_prob(progress)

    def _forward_step(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        sequences: List[str],
        mode: str = "train",
    ) -> Dict[str, Any]:
        """Forward learning step for Stage-1 backbone or Stage-2 imitation."""
        encoder, key_mask = self.encoder(spectra)

        # Stage 2 (imitation learning): draft -> delete + replace + length (+ alignment)
        if getattr(self, "use_imitation", False):
            decoder_result = self.decoder.forward_imitation(
                sequences, precursors, encoder, key_mask,
                spectra=spectra,
            )
            align_tgt_tokens = decoder_result.pop("align_tgt_tokens", None)
            if (
                self.fragment_align_loss_weight > 0.0
                and mode == "train"
                and align_tgt_tokens is not None
            ):
                align_out = self._compute_fragment_alignment_loss(
                    spectra=spectra,
                    precursors=precursors,
                    encoder_out=encoder,
                    encoder_out_mask=key_mask,
                    sequences=sequences,
                    target_tokens=align_tgt_tokens,
                    masked_positions=torch.zeros_like(
                        align_tgt_tokens, dtype=torch.bool
                    ),
                    input_tokens=align_tgt_tokens,
                )
                decoder_result["fragment_align"] = {
                    "loss": align_out["loss"] * self.fragment_align_loss_weight,
                    "raw_loss": align_out["loss"],
                    "n_targets": align_out["n_targets"],
                    "factor": self.fragment_align_loss_weight,
                }
            return decoder_result

        # Stage 1 (backbone): masked word + fullmask word + length (+ alignment)
        if mode == "train":
            step = self.trainer.global_step
            total_steps = self.trainer.estimated_stepping_batches
            prob = self._backbone_mask_prob(step, total_steps, spectra.device)
            self.log(
                "train_backbone_mask_prob",
                prob,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
        else:
            prob = 1.0

        decoder_result = self.decoder(
            sequences,
            precursors,
            encoder,
            key_mask,
            prob=prob,
            spectra=spectra,
        )
        word_entry = decoder_result.get("word")
        word_features = (
            word_entry.pop("features", None) if word_entry is not None else None
        )
        word_input_tokens = (
            word_entry.pop("input_tokens", None)
            if word_entry is not None
            else None
        )
        if (
            self.fragment_align_loss_weight > 0.0
            and mode == "train"
            and word_entry is not None
        ):
            align_out = self._compute_fragment_alignment_loss(
                spectra=spectra,
                precursors=precursors,
                encoder_out=encoder,
                encoder_out_mask=key_mask,
                sequences=sequences,
                target_tokens=word_entry["tgt"],
                masked_positions=word_entry["mask"],
                input_tokens=word_input_tokens,
                token_hidden=word_features,
            )
            decoder_result["fragment_align"] = {
                "loss": align_out["loss"] * self.fragment_align_loss_weight,
                "raw_loss": align_out["loss"],
                "n_targets": align_out["n_targets"],
                "factor": self.fragment_align_loss_weight,
            }
        return decoder_result

    def _apply_spectrum_augmentation(
        self, spectra: torch.Tensor
    ) -> torch.Tensor:
        """Label-free drop, m/z shift, and log-normal intensity jitter on unit-L2 spectra."""
        if self.spectrum_aug_prob <= 0.0 or not self.training:
            return spectra
        bsz, n_peaks, _ = spectra.shape
        if bsz == 0 or n_peaks == 0:
            return spectra
        device = spectra.device
        apply_row = (
            torch.ones(bsz, dtype=torch.bool, device=device)
            if self.spectrum_aug_prob >= 1.0
            else (torch.rand(bsz, device=device) < self.spectrum_aug_prob)
        )
        if not apply_row.any():
            return spectra

        mz, intensity = spectra.unbind(-1)
        peaks = spectra.ne(0).any(dim=-1)
        draw = torch.rand(peaks.shape, device=device)
        kept = peaks & draw.ge(self.spectrum_aug_drop)
        moved = kept & draw.lt(self.spectrum_aug_drop + self.spectrum_aug_move)

        k_min = min(max(1, self.clean_spectrum_min_peaks), n_peaks)
        deficit = kept.sum(dim=1) < peaks.sum(dim=1).clamp_max(k_min)
        if deficit.any():
            top = intensity.masked_fill(~peaks, -torch.inf).topk(k_min, dim=1)
            brightest = torch.zeros_like(peaks).scatter_(1, top.indices, True)
            restore = brightest & peaks & deficit[:, None]
            kept = kept | restore
            moved = moved & ~restore

        low = mz.masked_fill(~peaks, torch.inf).amin(dim=1, keepdim=True)
        high = mz.masked_fill(~peaks, 0.0).amax(dim=1, keepdim=True)
        rand_mz = low + (high - low).clamp_min(0.0) * torch.rand(
            peaks.shape, device=device
        )
        aug_mz = torch.where(moved, rand_mz, mz).masked_fill(~kept, 0.0)
        jitter = torch.exp(
            self.spectrum_aug_jitter * torch.randn(peaks.shape, device=device)
        )
        aug_int = (intensity * jitter).masked_fill(~kept, 0.0)
        aug_int = aug_int / aug_int.norm(dim=1, keepdim=True).clamp_min(1e-12)
        aug_spectra = torch.stack((aug_mz, aug_int), dim=-1).to(spectra.dtype)
        return torch.where(apply_row[:, None, None], aug_spectra, spectra)

    def _apply_peak_dropout(self, spectra: torch.Tensor) -> torch.Tensor:
        """Randomly drop non-padding peaks for training-time augmentation."""
        if self.peak_dropout_prob <= 0.0 or not self.training:
            return spectra

        valid_peaks = spectra.abs().sum(dim=-1) > 0
        drop_mask = (
            torch.rand(valid_peaks.shape, device=spectra.device)
            < self.peak_dropout_prob
        ) & valid_peaks

        valid_counts = valid_peaks.sum(dim=1)
        drop_counts = drop_mask.sum(dim=1)
        all_dropped = (valid_counts > 0) & (drop_counts >= valid_counts)
        if all_dropped.any():
            first_valid = valid_peaks.float().argmax(dim=1)
            rows = torch.nonzero(all_dropped, as_tuple=False).squeeze(1)
            drop_mask[rows, first_valid[rows]] = False

        augmented = spectra.clone()
        augmented[drop_mask] = 0.0
        return augmented

    def _training_progress_value(self) -> float:
        """Return training progress in [0, 1] for augmentation schedules."""
        try:
            trainer = self.trainer
        except RuntimeError:
            trainer = None
        if trainer is None:
            return 0.0
        step = float(getattr(trainer, "global_step", 0) or 0)
        total = float(getattr(trainer, "estimated_stepping_batches", 0) or 0)
        if total <= 0:
            return 0.0
        return max(0.0, min(1.0, step / total))

    def _clean_spectrum_noise_keep_prob(self) -> float:
        """Scheduled fraction of unmatched peaks to keep in clean spectra."""
        progress = self._training_progress_value()
        if progress <= self.clean_spectrum_noise_warmup:
            return self.clean_spectrum_noise_keep_start
        ramp_span = max(
            self.clean_spectrum_noise_ramp_end
            - self.clean_spectrum_noise_warmup,
            1e-8,
        )
        ramp_progress = min(
            1.0,
            max(0.0, (progress - self.clean_spectrum_noise_warmup) / ramp_span),
        )
        return (
            self.clean_spectrum_noise_keep_start
            + (
                self.clean_spectrum_noise_keep_end
                - self.clean_spectrum_noise_keep_start
            )
            * ramp_progress
        )

    def _theoretical_by_ion_mzs(
        self,
        sequence: str,
        device: torch.device,
    ) -> torch.Tensor:
        """Compute theoretical b/y ion m/z values for z=1 and z=2."""
        tokens = self.decoder.tokenize(sequence)
        masses_dict = self.decoder._peptide_mass.masses
        residue_masses = []
        for token_id in tokens.tolist():
            aa = self.decoder._idx2aa.get(token_id)
            if aa in masses_dict:
                residue_masses.append(float(masses_dict[aa]))
        if len(residue_masses) < 2:
            return torch.empty(0, device=device)

        masses = torch.tensor(residue_masses, device=device, dtype=torch.float32)
        cumulative = torch.cumsum(masses[:-1], dim=0)
        total = masses.sum()
        proton = float(self.decoder._peptide_mass.proton)
        h2o = float(self.decoder._peptide_mass.h2o)
        ion_mzs = []
        for charge in (1, 2):
            z = float(charge)
            ion_mzs.append((cumulative + z * proton) / z)
            ion_mzs.append((total - cumulative + h2o + z * proton) / z)
        return torch.cat(ion_mzs, dim=0)

    def _theoretical_boundary_ion_mzs(
        self,
        sequence: str,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute per-cleavage b/y ion m/z variants for align targets."""
        tokens = self.decoder.tokenize(sequence)
        masses_dict = self.decoder._peptide_mass.masses
        residue_masses = []
        for token_id in tokens.tolist():
            aa = self.decoder._idx2aa.get(token_id)
            if aa in masses_dict:
                residue_masses.append(float(masses_dict[aa]))
        h2o = float(self.decoder._peptide_mass.h2o)
        neutral_losses = torch.tensor(
            [0.0],
            device=device,
            dtype=torch.float32,
        )
        n_variants = neutral_losses.numel()
        if len(residue_masses) < 2:
            empty_shape = (0, len(self.fragment_align_ions), n_variants)
            return (
                torch.empty(empty_shape, device=device, dtype=torch.float32),
                torch.empty(empty_shape, device=device, dtype=torch.bool),
            )

        masses = torch.tensor(residue_masses, device=device, dtype=torch.float32)
        cumulative = torch.cumsum(masses[:-1], dim=0)
        total = masses.sum()
        proton = float(self.decoder._peptide_mass.proton)

        ion_mzs = []
        ion_valid = []
        for ion in self.fragment_align_ions:
            series, loss_tag, charge = self._parse_fragment_align_ion(ion)
            z = float(charge)
            if series == "b":
                neutral_mass = cumulative
            else:
                neutral_mass = total - cumulative + h2o
            if loss_tag == "h2o":
                loss_val = h2o
            elif loss_tag == "nh3":
                loss_val = 17.026549101
            else:
                loss_val = 0.0
            eff_losses = neutral_losses + loss_val
            valid = neutral_mass[:, None] > eff_losses[None, :]
            mzs = (
                neutral_mass[:, None]
                - eff_losses[None, :]
                + z * proton
            ) / z
            ion_mzs.append(mzs)
            ion_valid.append(valid)
        return torch.stack(ion_mzs, dim=1), torch.stack(ion_valid, dim=1)

    @staticmethod
    def _boundary_mask_from_token_mask(
        token_mask: torch.Tensor,
        target_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Map selected residue-token positions to adjacent cleavage boundaries."""
        n_boundaries = max(target_tokens.size(1) - 3, 0)
        boundary_mask = torch.zeros(
            token_mask.size(0),
            n_boundaries,
            dtype=torch.bool,
            device=token_mask.device,
        )
        if n_boundaries == 0 or not token_mask.any():
            return boundary_mask

        rows, positions = token_mask.nonzero(as_tuple=True)
        left_boundary = positions - 2
        left_valid = (left_boundary >= 0) & (left_boundary < n_boundaries)
        if left_valid.any():
            boundary_mask[rows[left_valid], left_boundary[left_valid]] = True

        right_boundary = positions - 1
        right_valid = (right_boundary >= 0) & (right_boundary < n_boundaries)
        if right_valid.any():
            boundary_mask[rows[right_valid], right_boundary[right_valid]] = True
        return boundary_mask

    def _compute_fragment_alignment_loss(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        encoder_out: torch.Tensor,
        encoder_out_mask: torch.Tensor,
        sequences: List[str],
        target_tokens: torch.Tensor,
        masked_positions: torch.Tensor,
        input_tokens: Optional[torch.Tensor] = None,
        boundary_mask: Optional[torch.Tensor] = None,
        token_hidden: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Auxiliary boundary-to-peak alignment loss for GT b/y ion support."""
        if (
            self.fragment_align_loss_weight <= 0.0
            or self.fragment_boundary_mlp is None
        ):
            zero = spectra.sum() * 0.0
            return {"loss": zero, "n_targets": zero.detach()}

        def _zero_align_loss(anchor: torch.Tensor) -> Dict[str, torch.Tensor]:
            zero = anchor.sum() * 0.0
            for module in (
                self.fragment_boundary_mlp,
                self.fragment_boundary_proj,
                self.fragment_peak_proj,
                self.fragment_ion_embedding,
            ):
                if module is not None:
                    for param in module.parameters():
                        zero = zero + param.sum() * 0.0
            if getattr(self, "fragment_null_key", None) is not None:
                zero = zero + self.fragment_null_key.sum() * 0.0
            return {"loss": zero, "n_targets": zero.detach()}

        if token_hidden is None:
            masked_tokens = (
                input_tokens
                if input_tokens is not None
                else target_tokens.masked_fill(
                    masked_positions, self.decoder.unk
                )
            )
            precursor_masses_raw = precursors[:, 0]
            masses = self.decoder.mass_encoder(
                precursor_masses_raw.unsqueeze(1)
            )
            charge_idx = precursors[:, 1].to(torch.long).add(-1)
            charge_idx = charge_idx.clamp(0, self.decoder.max_charge - 1)
            charges = self.decoder.charge_encoder(charge_idx).unsqueeze(1)
            precursor_emb = masses + charges

            token_hidden, _ = self.decoder.extract_features(
                masked_tokens,
                precursors_out=precursor_emb,
                encoder_out=encoder_out,
                encoder_out_mask=encoder_out_mask,
                precursor_masses=precursor_masses_raw,
            )
        if token_hidden.size(1) < 4:
            return _zero_align_loss(token_hidden)

        non_cleavage_ids = [
            self.decoder.pad,
            self.decoder.bos,
            self.decoder.eos,
            self.decoder.unk,
        ]
        for tok_name, tok_id in self.decoder._aa2idx.items():
            if tok_name and tok_name[0] in ("+", "-"):
                non_cleavage_ids.append(tok_id)
        non_cleavage = torch.tensor(
            non_cleavage_ids,
            device=target_tokens.device,
            dtype=target_tokens.dtype,
        )
        is_regular_aa = ~(target_tokens.unsqueeze(-1) == non_cleavage).any(
            dim=-1
        )
        boundary_valid = is_regular_aa[:, 1:-2] & is_regular_aa[:, 2:-1]
        if boundary_mask is not None:
            boundary_mask = boundary_mask.to(
                device=boundary_valid.device,
                dtype=torch.bool,
            )
            if boundary_mask.size(1) < boundary_valid.size(1):
                boundary_mask = F.pad(
                    boundary_mask,
                    (0, boundary_valid.size(1) - boundary_mask.size(1)),
                    value=False,
                )
            else:
                boundary_mask = boundary_mask[:, : boundary_valid.size(1)]
            boundary_valid = boundary_valid & boundary_mask
        if boundary_valid.numel() == 0 or not boundary_valid.any():
            return _zero_align_loss(token_hidden)

        left = token_hidden[:, 1:-2, :]
        right = token_hidden[:, 2:-1, :]
        boundary_input = torch.cat(
            [left, right, right - left, left * right],
            dim=-1,
        )
        boundary_hidden = self.fragment_boundary_mlp(boundary_input.float())
        boundary_query = self.fragment_boundary_proj(boundary_hidden)
        ion_embed = self.fragment_ion_embedding.weight.view(
            1, 1, len(self.fragment_align_ions), -1,
        )
        boundary_query = boundary_query.unsqueeze(2) + ion_embed
        boundary_query = F.normalize(boundary_query, dim=-1)

        peak_hidden = self.fragment_peak_proj(encoder_out[:, 1:, :].float())
        peak_hidden = F.normalize(peak_hidden, dim=-1)
        scale = peak_hidden.size(-1) ** 0.5
        scores = torch.einsum(
            "blic,bnc->blin",
            boundary_query,
            peak_hidden,
        ) * scale

        valid_peaks = (spectra.abs().sum(dim=-1) > 0) & ~encoder_out_mask[:, 1:]
        invalid_peaks = ~valid_peaks[:, None, None, :]
        use_null = getattr(self, "fragment_null_key", None) is not None
        if use_null:
            null_key = F.normalize(self.fragment_null_key.float(), dim=-1)
            null_scores = (
                torch.einsum("blic,kc->blik", boundary_query, null_key) * scale
            )
            masked_peak_scores = scores.masked_fill(
                invalid_peaks, torch.finfo(scores.dtype).min
            )
            all_scores = torch.cat([null_scores, masked_peak_scores], dim=-1)
            all_log_probs = all_scores.log_softmax(dim=-1)
            null_log_probs = all_log_probs[..., 0]
            log_probs = all_log_probs[..., 1:].masked_fill(invalid_peaks, 0.0)
        else:
            null_log_probs = None
            log_probs = (
                scores.masked_fill(invalid_peaks, torch.finfo(scores.dtype).min)
                .log_softmax(dim=-1)
                .masked_fill(invalid_peaks, 0.0)
            )

        with torch.no_grad():
            _, n_boundaries, _, _ = log_probs.shape
            res_tokens = target_tokens[:, 1 : n_boundaries + 2]
            masses = self.decoder._aa_mass[res_tokens].float()
            cumulative = torch.cumsum(masses, dim=1)[:, :n_boundaries]
            total = masses.sum(dim=1, keepdim=True)
            proton = float(self.decoder._peptide_mass.proton)
            h2o = float(self.decoder._peptide_mass.h2o)
            hydrogen = float(self.decoder._peptide_mass.hydrogen)
            parsed_ions = [
                self._parse_fragment_align_ion(ion)
                for ion in self.fragment_align_ions
            ]
            has_explicit_nl = any(
                loss_tag is not None for _, loss_tag, _ in parsed_ions
            )
            isotope_shifts = (
                masses.new_tensor([0.0, 1.0, 2.0]) * 1.00335483507
            )
            prec_charges = precursors[:, 1].float()

            ion_mz_list = []
            ion_valid_list = []
            ion_channel_possible_list = []
            for series, loss_tag, charge in parsed_ions:
                z = float(charge)
                if series == "b":
                    neutral_mass = cumulative
                else:
                    neutral_mass = total - cumulative + h2o
                if has_explicit_nl:
                    if loss_tag == "h2o":
                        neutral_losses = masses.new_tensor([h2o])[:, None]
                    elif loss_tag == "nh3":
                        neutral_losses = masses.new_tensor([17.026549101])[:, None]
                    else:
                        neutral_losses = masses.new_tensor([0.0])[:, None]
                else:
                    neutral_losses = masses.new_tensor(
                        [0.0, h2o, 17.026549101, 2.0 * hydrogen]
                    )[:, None]

                variants = neutral_mass[..., None, None] - neutral_losses
                mzs = (
                    (variants + z * proton + isotope_shifts) / z
                ).flatten(-2)
                charge_ok = (prec_charges >= z)[:, None]
                valid_var = (
                    (variants > 0.0) & charge_ok[..., None, None]
                ).expand(*variants.shape[:-1], isotope_shifts.numel()).flatten(-2)
                ion_mz_list.append(mzs)
                ion_valid_list.append(valid_var)
                ion_channel_possible_list.append(
                    valid_var.any(dim=-1) & boundary_valid
                )

            target_mzs = torch.stack(ion_mz_list, dim=2)
            ion_valid = (
                torch.stack(ion_valid_list, dim=2)
                & boundary_valid[:, :, None, None]
            )
            ion_channel_possible = torch.stack(
                ion_channel_possible_list, dim=2
            )
            peak_mzs = spectra[:, :, 0].float()
            peak_intensity = spectra[:, :, 1].float().clamp_min(0.0)
            delta = (
                peak_mzs[:, None, None, None, :] - target_mzs[..., None]
            ).abs()
            match = (
                (delta <= self.fragment_align_tol)
                & valid_peaks[:, None, None, None, :]
                & ion_valid[..., None]
            )
            weights = (
                torch.exp(-0.5 * (delta / self.fragment_align_sigma) ** 2)
                * peak_intensity[:, None, None, None, :]
            )
            weights = weights.masked_fill(~match, 0.0).sum(dim=3)
            weight_sum = weights.sum(dim=-1)
            has_target = weight_sum > 0
            target = weights / weight_sum.clamp_min(1e-12).unsqueeze(-1)

        if use_null:
            null_mask = ion_channel_possible & ~has_target
            if not has_target.any() and not null_mask.any():
                return _zero_align_loss(scores)
            pos_sum = (
                -(target * log_probs).sum(dim=-1)[has_target].sum()
                if has_target.any()
                else scores.sum() * 0.0
            )
            w_null = float(getattr(self, "fragment_align_null_weight", 0.25))
            null_sum = (
                -null_log_probs[null_mask].sum() * w_null
                if null_mask.any()
                else scores.sum() * 0.0
            )
            denom = (
                has_target.sum().to(dtype=scores.dtype)
                + w_null * null_mask.sum().to(dtype=scores.dtype)
            ).clamp_min(1.0)
            loss = (pos_sum + null_sum) / denom
            n_targets = has_target.sum().to(dtype=loss.dtype)
            return {"loss": loss, "n_targets": n_targets}

        if not has_target.any():
            return _zero_align_loss(scores)

        loss_per_target = -(target * log_probs).sum(dim=-1)
        loss = loss_per_target[has_target].mean()
        n_targets = has_target.sum().to(dtype=loss.dtype)
        return {"loss": loss, "n_targets": n_targets}

    def _score_fragment_alignment(
        self,
        tokens: torch.Tensor,
        token_hidden: torch.Tensor,
        encoder_out: torch.Tensor,
        encoder_out_mask: torch.Tensor,
        spectra: torch.Tensor,
        precomputed_peaks: Optional[
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        ] = None,
    ) -> torch.Tensor:
        """Compute length-unbiased cleavage-peak alignment score for candidate beams."""
        n_rows = tokens.size(0)
        eval_beta = float(getattr(self, "fragment_align_eval_beta", 0.05))
        if (
            self.fragment_boundary_mlp is None
            or eval_beta == 0.0
            or (spectra is None and precomputed_peaks is None)
            or n_rows == 0
            or tokens.size(1) < 4
        ):
            return torch.zeros(
                n_rows, device=tokens.device, dtype=torch.float32
            )

        non_cleavage_ids = [
            self.decoder.pad,
            self.decoder.bos,
            self.decoder.eos,
            self.decoder.unk,
        ]
        for tok_name, tok_id in self.decoder._aa2idx.items():
            if tok_name and tok_name[0] in ("+", "-"):
                non_cleavage_ids.append(tok_id)
        non_cleavage = torch.tensor(
            non_cleavage_ids,
            device=tokens.device,
            dtype=tokens.dtype,
        )
        is_regular_aa = ~(tokens.unsqueeze(-1) == non_cleavage).any(dim=-1)
        boundary_valid = is_regular_aa[:, 1:-2] & is_regular_aa[:, 2:-1]
        n_boundaries = boundary_valid.size(1)
        if n_boundaries == 0 or not boundary_valid.any():
            return torch.zeros(
                n_rows, device=tokens.device, dtype=torch.float32
            )

        left = token_hidden[:, 1:-2, :].float()
        right = token_hidden[:, 2:-1, :].float()
        boundary_input = torch.cat(
            [left, right, right - left, left * right],
            dim=-1,
        )
        boundary_hidden = self.fragment_boundary_mlp(boundary_input)
        boundary_query = self.fragment_boundary_proj(boundary_hidden)
        ion_embed = self.fragment_ion_embedding.weight.view(
            1, 1, len(self.fragment_align_ions), -1
        )
        boundary_query = F.normalize(
            boundary_query.unsqueeze(2) + ion_embed, dim=-1
        )
        if precomputed_peaks is not None:
            peak_hidden, valid_peaks, peak_mzs = precomputed_peaks
        else:
            peak_hidden = F.normalize(
                self.fragment_peak_proj(encoder_out[:, 1:, :].float()), dim=-1
            )
            valid_peaks = (spectra.abs().sum(dim=-1) > 0) & ~encoder_out_mask[:, 1:]
            peak_mzs = spectra[:, :, 0].float()
        scale = peak_hidden.size(-1) ** 0.5
        scores = torch.einsum(
            "blic,bnc->blin", boundary_query, peak_hidden
        ) * scale

        invalid_peaks = ~valid_peaks[:, None, None, :]
        use_null = getattr(self, "fragment_null_key", None) is not None
        if use_null:
            null_key = F.normalize(self.fragment_null_key.float(), dim=-1)
            null_scores = (
                torch.einsum("blic,kc->blik", boundary_query, null_key) * scale
            )
            all_scores = torch.cat(
                [null_scores, scores.masked_fill(invalid_peaks, -1e9)], dim=-1
            )
            probs = all_scores.softmax(dim=-1)[..., 1:].masked_fill(
                invalid_peaks, 0.0
            )
        else:
            probs = (
                scores.masked_fill(invalid_peaks, -1e9)
                .softmax(dim=-1)
                .masked_fill(invalid_peaks, 0.0)
            )

        res_tokens = tokens[:, 1 : n_boundaries + 2].clamp(
            0, self.decoder._aa_mass.size(0) - 1
        )
        masses = (
            self.decoder._aa_mass[res_tokens].float()
            * is_regular_aa[:, 1 : n_boundaries + 2].float()
        )
        cumulative = torch.cumsum(masses, dim=1)[:, :n_boundaries]
        total = masses.sum(dim=1, keepdim=True)
        proton = float(self.decoder._peptide_mass.proton)
        h2o = float(self.decoder._peptide_mass.h2o)

        ion_mz_list = []
        ion_pos_valid_list = []
        for ion in self.fragment_align_ions:
            series, loss_tag, charge = self._parse_fragment_align_ion(ion)
            z = float(charge)
            if series == "b":
                neutral_mass = cumulative
            else:
                neutral_mass = total - cumulative + h2o
            if loss_tag == "h2o":
                loss_val = h2o
            elif loss_tag == "nh3":
                loss_val = 17.026549101
            else:
                loss_val = 0.0
            eff_neutral = neutral_mass - loss_val
            ion_mz_list.append((eff_neutral + z * proton) / z)
            ion_pos_valid_list.append((eff_neutral > 0.0) & boundary_valid)
        target_mzs = torch.stack(ion_mz_list, dim=2)
        ion_pos_valid = torch.stack(ion_pos_valid_list, dim=2)

        peak_mzs = spectra[:, :, 0].float()
        delta = (peak_mzs[:, None, None, :] - target_mzs[..., None]).abs()
        match = (
            (delta <= self.fragment_align_tol)
            & valid_peaks[:, None, None, :]
            & ion_pos_valid[..., None]
        )
        matched_prob = (probs * match.float()).sum(dim=-1)
        aln_sum = (matched_prob.sum(dim=-1) * boundary_valid.float()).sum(dim=1)
        nb_sum = boundary_valid.float().sum(dim=1)
        eval_beta = float(getattr(self, "fragment_align_eval_beta", 0.05))
        aln_mean = aln_sum / nb_sum.clamp(min=1.0)
        return torch.where(
            nb_sum > 0,
            eval_beta * aln_mean,
            torch.zeros_like(aln_sum),
        )

    def _apply_clean_spectrum_view(
        self,
        spectra: torch.Tensor,
        sequences: List[str],
    ) -> torch.Tensor:
        """Keep GT b/y-matched peaks first, then scheduled unmatched peaks."""
        if self.clean_spectrum_prob <= 0.0 or not self.training:
            return spectra

        batch_size, n_peaks, _ = spectra.shape
        if batch_size == 0 or n_peaks == 0:
            return spectra

        if self.clean_spectrum_prob >= 1.0:
            apply_mask = torch.ones(
                batch_size, dtype=torch.bool, device=spectra.device
            )
        else:
            apply_mask = (
                torch.rand(batch_size, device=spectra.device)
                < self.clean_spectrum_prob
            )
            if not apply_mask.any():
                return spectra

        noise_keep_prob = self._clean_spectrum_noise_keep_prob()
        valid_peaks = spectra.abs().sum(dim=-1) > 0

        pad = self.decoder.pad
        bos = self.decoder.bos
        eos = self.decoder.eos
        unk = self.decoder.unk
        toks = [self.decoder.tokenize(seq) for seq in sequences]
        tokens = pad_sequence(toks, batch_first=True, padding_value=pad).to(
            device=spectra.device, dtype=torch.long, non_blocking=True
        )

        res_tokens = tokens[:, 1:-1] if tokens.size(1) > 2 else tokens[:, :0]
        if res_tokens.size(1) >= 2:
            is_res = (
                (res_tokens != pad)
                & (res_tokens != bos)
                & (res_tokens != eos)
                & (res_tokens != unk)
            )
            b_valid = is_res[:, :-1] & is_res[:, 1:]
            masses = self.decoder._aa_mass[res_tokens].float()
            cumulative = torch.cumsum(masses, dim=1)[:, :-1]
            total = masses.sum(dim=1, keepdim=True)
            proton = float(self.decoder._peptide_mass.proton)
            h2o = float(self.decoder._peptide_mass.h2o)
            ion_mzs = torch.cat(
                [
                    cumulative + proton,
                    total - cumulative + h2o + proton,
                    (cumulative + 2.0 * proton) * 0.5,
                    (total - cumulative + h2o + 2.0 * proton) * 0.5,
                ],
                dim=1,
            )
            ion_ok = b_valid.repeat(1, 4)
            matched = (
                (
                    (spectra[:, :, 0:1] - ion_mzs[:, None, :]).abs()
                    <= self.clean_spectrum_fragment_tol
                )
                & ion_ok[:, None, :]
            ).any(dim=2)
            keep = matched & valid_peaks
        else:
            keep = torch.zeros_like(valid_peaks)

        if noise_keep_prob > 0.0:
            noise_draw = (
                torch.rand(valid_peaks.shape, device=spectra.device)
                < noise_keep_prob
            )
            keep = keep | (noise_draw & valid_peaks)

        k_top = min(max(1, self.clean_spectrum_min_peaks), n_peaks)
        valid_counts = valid_peaks.sum(dim=1)
        min_req = valid_counts.clamp(max=k_top)
        need_top = (keep.sum(dim=1) < min_req) & (valid_counts > 0)
        if need_top.any():
            intensities = spectra[:, :, 1].masked_fill(
                ~valid_peaks, -torch.inf
            )
            top_idx = torch.topk(intensities, k=k_top, dim=1).indices
            top_mask = (
                torch.zeros_like(keep).scatter_(1, top_idx, True) & valid_peaks
            )
            keep = torch.where(need_top[:, None], keep | top_mask, keep)

        drop = apply_mask[:, None] & valid_peaks & ~keep
        return spectra.masked_fill(drop.unsqueeze(-1), 0.0)

    def training_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor, List[str]],
        *args,
        mode: str = "train",
    ) -> torch.Tensor:
        """
        A single training step.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, List[str]]
            A batch of (i) MS/MS spectra, (ii) precursor information, (iii)
            peptide sequences as torch Tensors.
        mode : str
            Logging key to describe the current stage.

        Returns
        -------
        torch.Tensor
            The loss of the training step.
        """
        spectra, precursors, sequences = batch
        if mode == "train":
            spectra = self._apply_clean_spectrum_view(spectra, sequences)
            if self.clean_spectrum_prob > 0.0:
                self.log(
                    "train_clean_spectrum_prob",
                    self.clean_spectrum_prob,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                )
                self.log(
                    "train_clean_spectrum_noise_keep_prob",
                    self._clean_spectrum_noise_keep_prob(),
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                )
            spectra = self._apply_peak_dropout(spectra)
            if self.peak_dropout_prob > 0.0:
                self.log(
                    "train_peak_dropout_prob",
                    self.peak_dropout_prob,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=True,
                )
            spectra = self._apply_spectrum_augmentation(spectra)
        outputs = self._forward_step(spectra, precursors, sequences, mode=mode)
        losses = []

        fragment_align = outputs.pop("fragment_align", None)
        if fragment_align is not None:
            losses.append({
                "name": "fragment-align-loss",
                "loss": fragment_align["loss"],
                "factor": fragment_align.get("factor", 1.0),
            })
            self.log(
                f"{mode}_fragment-align-raw-loss",
                fragment_align["raw_loss"].detach(),
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
            self.log(
                f"{mode}_fragment-align-targets",
                fragment_align["n_targets"].detach(),
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )

        # --- Gaussian soft-target KL-div loss for length prediction ---
        if "length" in outputs:
            length_out = outputs.pop("length")  # remove from generic loop
            length_logits = length_out["out"]    # [B, 1, C]
            length_tgt = length_out["tgt"]       # [B, 1]
            factor = length_out.get("factor", 1.0)

            _, _, C = length_logits.shape
            logits = length_logits.squeeze(1)    # [B, C]
            tgt = length_tgt.squeeze(1)          # [B]

            # Build Gaussian soft targets
            classes = torch.arange(C, device=logits.device).float()  # [C]
            # tgt: [B] → [B, 1], classes: [C] → [1, C]
            soft_tgt = torch.exp(
                -0.5 * ((classes[None, :] - tgt[:, None].float()) / self.length_label_sigma) ** 2
            )
            soft_tgt = soft_tgt / soft_tgt.sum(dim=-1, keepdim=True)  # normalize

            # KL div loss: KL(soft_tgt || softmax(logits))
            log_probs = F.log_softmax(logits, dim=-1)
            length_loss = F.kl_div(
                log_probs,
                soft_tgt,
                reduction="batchmean",
            ) * factor

            losses.append({
                "name": "length-loss",
                "loss": length_loss,
                "factor": factor,
            })

            # Length accuracy logging
            pred_len = logits.argmax(dim=-1)
            true_len = tgt
            length_acc = (pred_len == true_len).float().mean()
            self.log(
                f"{mode}_length_acc",
                length_acc,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )
            within_1 = (pred_len - true_len).abs() <= 1
            self.log(
                f"{mode}_length_acc_pm1",
                within_1.float().mean(),
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )

        # --- Standard cross-entropy loss for remaining heads ---
        for obj in outputs:
            # Use focal loss for imbalanced edit heads during IL training.
            if obj.startswith("delete"):
                focal_gamma = getattr(self.hparams, "delete_focal_gamma", 0.0)
                focal_alpha = getattr(self.hparams, "delete_focal_alpha", 0.5)
                keep_mask_threshold = getattr(
                    self.hparams, "delete_keep_mask_threshold", 0.0
                )
            else:
                focal_gamma = 0.0
                focal_alpha = 0.5
                keep_mask_threshold = 0.0
            if (
                obj.startswith("delete")
                and mode == "train"
                and getattr(self, "use_imitation", False)
                and focal_gamma > 0
            ):
                _losses = self._compute_focal_loss_delete(
                    outputs[obj].get("out"),
                    outputs[obj].get("tgt"),
                    outputs[obj].get("mask", None),
                    gamma=focal_gamma,
                    alpha=focal_alpha,
                    name=obj + "-loss",
                    factor=outputs[obj].get("factor", 1.0),
                    keep_mask_threshold=keep_mask_threshold,
                )
            else:
                w = outputs[obj].get("weight", None)
                # Penalise delete false-negatives (should delete but predicted keep)
                # Only during training — keep validation loss unweighted for fair comparison
                if obj == "delete" and mode == "train" and self.hparams.delete_fn_weight != 1.0:
                    w = torch.tensor(
                        [1.0, self.hparams.delete_fn_weight],
                        device=outputs[obj]["out"].device,
                    )
                _losses = self._compute_loss(
                    outputs[obj].get("out"),
                    outputs[obj].get("tgt"),
                    outputs[obj].get("mask", None),
                    outputs[obj].get("ls", 0.0),
                    name=obj + "-loss",
                    factor=outputs[obj].get("factor", 1.0),
                    weight=w,
                    token_weights=outputs[obj].get("token_weight", None),
                )
            losses += [_losses]
            # Log delete head recall/precision
            if obj == "delete" and getattr(self, "use_imitation", False):
                with torch.no_grad():
                    del_out = outputs[obj]["out"]       # (B, L, 2)
                    del_tgt = outputs[obj]["tgt"]       # (B, L)
                    del_mask = outputs[obj].get("mask", None)  # (B, L)
                    del_pred = del_out.argmax(dim=-1)   # (B, L)
                    if del_mask is not None:
                        del_pred = del_pred[del_mask]
                        del_tgt_v = del_tgt[del_mask]
                    else:
                        del_pred = del_pred.view(-1)
                        del_tgt_v = del_tgt.view(-1)
                    tp = ((del_pred == 1) & (del_tgt_v == 1)).sum().float()
                    fp = ((del_pred == 1) & (del_tgt_v == 0)).sum().float()
                    fn = ((del_pred == 0) & (del_tgt_v == 1)).sum().float()
                    recall = tp / (tp + fn).clamp(min=1)
                    precision = tp / (tp + fp).clamp(min=1)
                    self.log(f"{mode}_del_recall", recall, on_step=False, on_epoch=True, sync_dist=True)
                    self.log(f"{mode}_del_precision", precision, on_step=False, on_epoch=True, sync_dist=True)

                # Log hard example mining stats
                if mode == "train" and _losses.get("n_total_valid", 0) > 0:
                    n_masked = _losses["n_masked"]
                    n_total = _losses["n_total_valid"]
                    n_del = _losses["n_del_targets"]
                    mask_pct = n_masked / max(n_total, 1)
                    n_remaining = n_total - n_masked
                    eff_ratio = (n_remaining - n_del) / max(n_del, 1)
                    self.log("train_del_mask_pct", mask_pct, on_step=False, on_epoch=True, sync_dist=True)
                    self.log("train_del_eff_ratio", eff_ratio, on_step=False, on_epoch=True, sync_dist=True)

        loss = sum(l["loss"] for l in losses)
        self.log(
            f"{mode}_CELoss",
            loss.detach(),
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )
        # Record word/delete/length losses separately.
        for l in losses:
            self.log(
                f"{mode}_{l['name']}",
                l["loss"].detach(),
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )

        return loss

    def _compute_focal_loss_delete(
        self,
        outputs: torch.Tensor,  # (B, L, 2)
        targets: torch.Tensor,  # (B, L)
        masks: Optional[torch.BoolTensor],  # (B, L)
        gamma: float = 2.0,
        alpha: float = 0.75,
        name: str = "delete-loss",
        factor: float = 1.0,
        keep_mask_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Focal loss for delete head to boost recall on wrong tokens.

        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

        alpha_t = alpha   for class 1 (delete, the minority class)
        alpha_t = 1-alpha for class 0 (keep, the majority class)

        gamma controls how much to down-weight easy (well-classified) examples.
        gamma=0 → standard CE; gamma=2 → strong focus on hard examples.
        """
        B, L, V = outputs.size()

        # Hard example mining: mask out confident correct keeps from loss.
        # Positions where GT=keep AND P(keep) > threshold get zero loss,
        # focusing gradient on delete targets + hard/uncertain keeps.
        keep_mask_thr = (
            getattr(self.hparams, "delete_keep_mask_threshold", 0.0)
            if keep_mask_threshold is None
            else float(keep_mask_threshold)
        )
        n_masked = 0
        n_total_valid = 0
        n_del_targets = 0
        if keep_mask_thr > 0 and masks is not None:
            with torch.no_grad():
                probs = F.softmax(outputs, dim=-1)
                p_keep = probs[:, :, 0]   # P(keep)
                p_del = probs[:, :, 1]    # P(delete)
                easy_keep = (targets == 0) & (p_keep > keep_mask_thr)
                easy_del = (targets == 1) & (p_del > keep_mask_thr)
                easy_mask = easy_keep | easy_del
                n_total_valid = masks.sum().item()
                n_masked = (masks & easy_mask).sum().item()
                n_del_targets = (masks & (targets == 1)).sum().item()
                masks = masks & ~easy_mask  # exclude easy keeps AND easy deletes

        # Per-token cross-entropy (no reduction)
        ce = F.cross_entropy(
            outputs.view(-1, V), targets.reshape(-1),
            reduction="none",
        ).view(B, L)

        # p_t = probability of the correct class
        p_t = torch.exp(-ce)

        # Focal weight: (1 - p_t)^gamma
        focal_weight = (1.0 - p_t) ** gamma

        # Alpha weighting: higher weight for delete class (1)
        alpha_t = torch.where(
            targets == 1,
            torch.tensor(alpha, device=outputs.device),
            torch.tensor(1.0 - alpha, device=outputs.device),
        )

        losses = alpha_t * focal_weight * ce

        if masks is not None:
            losses = losses.masked_fill(~masks, 0.0)
            seq_nll = losses.sum(dim=1) / masks.sum(dim=1).clamp(min=1).float()
        else:
            seq_nll = losses.mean(dim=1)

        overall_nll = seq_nll.mean()
        overall_loss = overall_nll * factor

        return {
            "name": name,
            "loss": overall_loss,
            "seq_loss": seq_nll,
            "factor": factor,
            "n_masked": n_masked,
            "n_total_valid": n_total_valid,
            "n_del_targets": n_del_targets,
        }

    def _compute_loss(
        self,
        outputs: torch.Tensor,  # (B, L, V)
        targets: torch.Tensor,  # (B, L)
        masks: Optional[torch.BoolTensor] = None,  # (B, L), True=valid
        label_smoothing: float = 0.0,
        name: str = "loss",
        factor: float = 1.0,
        weight: Optional[torch.Tensor] = None,
        token_weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Compute NLL loss per-token, aggregate to per-sequence and overall.
        Returns dict with:
        - 'loss':    overall scalar loss (applies label_smoothing & factor)
        - 'seq_loss': tensor of shape (B,) with per-sequence mean NLL
        - 'factor':  the factor multiplier
        """
        B, L, V = outputs.size()
        log_probs = F.log_softmax(outputs, dim=-1)  # (B, L, V)

        losses = F.cross_entropy(
            outputs.view(-1, V), targets.reshape(-1),
            reduction="none", weight=weight,
        ).view(B, L)

        token_weights = (
            token_weights.to(losses.device, dtype=losses.dtype)
            if token_weights is not None
            else None
        )

        # Mask out PAD positions and aggregate
        if masks is not None:
            valid = masks
        else:
            valid = torch.ones_like(losses, dtype=torch.bool)

        if token_weights is not None:
            token_weights = token_weights.masked_fill(~valid, 0.0)
            losses = losses * token_weights
            denom = token_weights.sum(dim=1).clamp(min=1.0)
            seq_nll = losses.sum(dim=1) / denom
        else:
            losses = losses.masked_fill(~valid, 0.0)
            if masks is not None:
                seq_nll = (
                    losses.sum(dim=1)
                    / valid.sum(dim=1).clamp(min=1).float()
                )
            else:
                seq_nll = losses.mean(dim=1)

        overall_nll = seq_nll.mean()
        overall_loss = overall_nll

        if label_smoothing > 0:
            smooth = -log_probs.mean(dim=-1)
            if token_weights is not None:
                smooth = smooth * token_weights
                seq_smooth = smooth.sum(dim=1) / denom
            elif masks is not None:
                smooth = smooth.masked_fill(~masks, 0.0)
                seq_smooth = (
                    smooth.sum(dim=1)
                    / masks.sum(dim=1).clamp(min=1).float()
                )
            else:
                seq_smooth = smooth.mean(dim=1)
            overall_smooth = seq_smooth.mean()
            overall_loss = (
                overall_nll * (1 - label_smoothing)
                + overall_smooth * label_smoothing
            )

        overall_loss = overall_loss * factor

        return {
            "name": name,
            "loss": overall_loss,
            "seq_loss": seq_nll,
            "factor": factor,
        }

    def _topk_candidate_metrics(
        self,
        truths: List[str],
        candidates: List[List[str]],
    ) -> Dict[str, float]:
        """Oracle metrics over validation candidate lists."""
        total = len(truths)
        if total == 0:
            return {}

        aa_dict = self.decoder._peptide_mass.masses
        exact_top1 = 0
        exact_topk = 0
        exact_not_top1 = 0
        better_aa = 0
        top1_match = 0
        top1_pred_len = 0
        best_match = 0
        best_pred_len = 0
        true_len_total = 0

        for truth, cand_list in zip(truths, candidates):
            cand_list = cand_list[: max(1, self.top_match)] or [""]
            truth_tokens = self._split_peptide_for_eval(truth)
            true_len_total += len(truth_tokens)

            top1_tokens = self._split_peptide_for_eval(cand_list[0])
            top1_flags, top1_full = evaluate.aa_match(
                top1_tokens,
                truth_tokens,
                aa_dict,
            )
            top1_m = int(top1_flags.sum())
            top1_match += top1_m
            top1_pred_len += len(top1_tokens)
            exact_top1 += int(top1_full)

            row_best_key = None
            row_best_match = 0
            row_best_len = 0
            row_exact = False
            for seq in cand_list:
                tokens = self._split_peptide_for_eval(seq)
                flags, full = evaluate.aa_match(tokens, truth_tokens, aa_dict)
                n_match = int(flags.sum())
                pred_len = len(tokens)
                precision = n_match / max(1, pred_len)
                key = (n_match, int(full), precision)
                if row_best_key is None or key > row_best_key:
                    row_best_key = key
                    row_best_match = n_match
                    row_best_len = pred_len
                row_exact = row_exact or bool(full)

            exact_topk += int(row_exact)
            exact_not_top1 += int(row_exact and not top1_full)
            better_aa += int(row_best_match > top1_m)
            best_match += row_best_match
            best_pred_len += row_best_len

        return {
            "top1_peptide": exact_top1 / total,
            "topk_peptide": exact_topk / total,
            "topk_exact_not_top1": exact_not_top1 / total,
            "topk_better_aa_rate": better_aa / total,
            "top1_aa_precision": top1_match / max(1, top1_pred_len),
            "top1_aa_recall": top1_match / max(1, true_len_total),
            "topk_aa_precision": best_match / max(1, best_pred_len),
            "topk_aa_recall": best_match / max(1, true_len_total),
        }

    @staticmethod
    def _split_peptide_for_eval(peptide: str) -> List[str]:
        if not peptide:
            return []
        return re.split(r"(?<=.)(?=[A-Z])", peptide.replace("I", "L"))

    def on_validation_epoch_start(self) -> None:
        """Initialize buffers for continuous batching."""
        # Number of PL batches to accumulate before running Phase 2
        self._cb_n_accumulate = 1
        self._cb_phase2_buffer = []      # phase2_state dicts
        self._cb_batch_meta = []         # metadata for result routing
        self._cb_accumulate_count = 0
        self._cb_all_peptides_pred = []  # accumulated predictions
        self._cb_all_peptides_true = []  # accumulated ground truth
        self._cb_all_scores = []
        self._cb_all_positional_scores = []
        self._cb_all_steps = []
        self._cb_all_peptide_candidates = []

    def _flush_phase2_buffer(self):
        """Run Phase 2 on accumulated buffer, distribute results back."""
        recent_meta = self._cb_batch_meta[-self._cb_accumulate_count:]

        # Merge and run Phase 2 if any spectra need refinement
        finalized_p2 = None
        if self._cb_phase2_buffer:
            merged = self._merge_phase2_states(self._cb_phase2_buffer)
            finalized_p2 = self.predict_phase2(merged)

        # Distribute results back to original batches
        p2_offset = 0
        for meta in recent_meta:
            bsz = meta['bsz']
            finalized_p1 = meta['finalized_p1']
            need_ref = meta['need_ref_indices']
            annotations = meta['annotations']

            for i in range(bsz):
                peptide_true = annotations[i]
                self._cb_all_peptides_true.append(peptide_true)

                if i in finalized_p1:
                    # Resolved at Phase 1
                    pred_list = finalized_p1[i]
                elif finalized_p2 is not None and i in need_ref:
                    # Resolved at Phase 2
                    local_idx = need_ref.index(i)
                    p2_result = finalized_p2[p2_offset + local_idx]
                    pred_list = p2_result if p2_result is not None else []
                else:
                    pred_list = []

                if pred_list:
                    self._cb_all_peptide_candidates.append(
                        [pred_dict["sequence"] for pred_dict in pred_list]
                    )
                    pred_dict = pred_list[0]
                    self._cb_all_peptides_pred.append(pred_dict["sequence"])
                    self._cb_all_steps.append(pred_dict["steps"])
                    if pred_dict["score"]:
                        self._cb_all_scores.append(
                            pred_dict["score"].cpu().detach().numpy()
                        )
                        self._cb_all_positional_scores.append(
                            pred_dict["positional_scores"]
                            .cpu().detach().numpy()
                        )
                    else:
                        self._cb_all_scores.append(-100000)
                        self._cb_all_positional_scores.append([-10000])
                else:
                    # No prediction — empty
                    self._cb_all_peptides_pred.append("")
                    self._cb_all_peptide_candidates.append([""])
                    self._cb_all_steps.append(0)
                    self._cb_all_scores.append(-100000)
                    self._cb_all_positional_scores.append([-10000])

            p2_offset += len(need_ref)

        self._cb_phase2_buffer.clear()
        self._cb_accumulate_count = 0

    def validation_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, List[str]], *args
    ) -> torch.Tensor:
        """
        A single validation step with continuous batching.

        Phase 1 runs immediately per batch. Phase 2 is deferred and run
        on accumulated spectra from multiple batches for better GPU utilization.
        """
        # Record the loss.
        loss = self.training_step(batch, mode="valid")
        if not self.calculate_precision:
            return loss

        spectra, precursors, annotations = batch[0], batch[1], batch[2]
        bsz = spectra.size(0)

        if self.validation_oracle_length:
            finalized = self.predict_oracle_length_word_once(
                spectra,
                precursors,
                annotations,
            )
            for peptide_true, pred_list in zip(annotations, finalized):
                self._cb_all_peptides_true.append(peptide_true)
                if pred_list:
                    pred_dict = pred_list[0]
                    self._cb_all_peptide_candidates.append(
                        [pred_dict["sequence"] for pred_dict in pred_list]
                    )
                    self._cb_all_peptides_pred.append(pred_dict["sequence"])
                    self._cb_all_steps.append(pred_dict["steps"])
                    if pred_dict["score"] is not None:
                        self._cb_all_scores.append(
                            pred_dict["score"].cpu().detach().numpy()
                        )
                    else:
                        self._cb_all_scores.append(-100000)
                    if pred_dict["positional_scores"] is not None:
                        self._cb_all_positional_scores.append(
                            pred_dict["positional_scores"]
                            .cpu()
                            .detach()
                            .numpy()
                        )
                    else:
                        self._cb_all_positional_scores.append([-10000])
                else:
                    self._cb_all_peptides_pred.append("")
                    self._cb_all_peptide_candidates.append([""])
                    self._cb_all_steps.append(0)
                    self._cb_all_scores.append(-100000)
                    self._cb_all_positional_scores.append([-10000])
            return loss

        # Phase 1 (fast: ~0.5s per 128 spectra)
        finalized_p1, phase2_state = self.predict_phase1(
            spectra,
            precursors,
            n_len=self.phase1_top_lengths,
        )

        # Store metadata for later result routing
        need_ref = phase2_state['need_refinement_indices'] if phase2_state else []
        self._cb_batch_meta.append({
            'finalized_p1': finalized_p1,
            'annotations': annotations,
            'bsz': bsz,
            'need_ref_indices': need_ref,
        })
        if phase2_state is not None:
            self._cb_phase2_buffer.append(phase2_state)
        self._cb_accumulate_count += 1

        # Flush every N batches
        if self._cb_accumulate_count >= self._cb_n_accumulate:
            self._flush_phase2_buffer()

        return loss

    def predict_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], *args
    ) -> List[Tuple[np.ndarray, float, float, str, float, np.ndarray]]:
        """
        A single prediction step.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            A batch of (i) MS/MS spectra, (ii) precursor information, (iii)
            spectrum identifiers as torch Tensors.

        Returns
        -------
        predictions: List[Tuple[np.ndarray, float, float, str, float, np.ndarray]]
            Model predictions for the given batch of spectra containing spectrum
            ids, precursor information, peptide sequences as well as peptide
            and amino acid-level confidence scores.
        """
        predictions = []
        for (
            precursor_charge,
            precursor_mz,
            spectrum_i,
            spectrum_preds,
        ) in zip(
            batch[1][:, 1].cpu().detach().numpy(),
            batch[1][:, 2].cpu().detach().numpy(),
            batch[2],
            self.forward(batch[0], batch[1]),
        ):
            for pred in spectrum_preds:

                peptide = (
                    pred["sequence"] if len(pred["sequence"]) > 0 else ""
                )
                peptide_score = (
                    pred["score"].cpu().detach().numpy()
                    if pred["score"] is not None
                    else 0.0
                )
                aa_scores = (
                    pred["positional_scores"].cpu().detach().numpy()
                    if pred["positional_scores"] is not None
                    else [0.0]
                )
                predictions.append(
                    (
                        spectrum_i,
                        precursor_charge,
                        precursor_mz,
                        peptide,
                        peptide_score,
                        aa_scores,
                    )
                )

        return predictions

    def on_train_epoch_end(self) -> None:
        """
        Log the training loss at the end of each epoch.
        """
        callback_metrics = self.trainer.callback_metrics

        def _metric_value(name: str) -> float:
            metric = callback_metrics.get(name)
            return metric.detach().item() if metric is not None else np.nan

        train_loss = callback_metrics.get("train_CELoss")
        if train_loss is None:
            logger.debug(
                "Skipping train history logging because train_CELoss is unavailable."
            )
            return
        train_loss = train_loss.detach()
        metrics = {
            "step": self.trainer.global_step,
            "mask-prob": _metric_value("train_backbone_mask_prob"),
            "train": train_loss.item(),
            "word-train": _metric_value("train_word-loss"),
            "align-train": _metric_value("train_fragment-align-loss"),
            "delete-train": _metric_value("train_delete-loss"),
            "length-train": _metric_value("train_length-loss"),
            "del-recall-train": _metric_value("train_del_recall"),
            "del-prec-train": _metric_value("train_del_precision"),
            "del-mask-pct": _metric_value("train_del_mask_pct"),
            "del-eff-ratio": _metric_value("train_del_eff_ratio"),
        }
        self._history.append(metrics)
        self._log_history()

    def on_validation_epoch_end(self) -> None:
        """
        Flush remaining Phase 2 buffer, compute metrics, log history.
        """
        # Flush any remaining accumulated batches
        if hasattr(self, '_cb_accumulate_count') and self._cb_accumulate_count > 0:
            self._flush_phase2_buffer()

        # Compute precision metrics from all accumulated predictions
        if (hasattr(self, '_cb_all_peptides_pred')
                and self._cb_all_peptides_pred
                and self.calculate_precision):
            aa_precision, _, pep_precision = evaluate.aa_match_metrics(
                *evaluate.aa_match_batch(
                    logger,
                    self._cb_all_peptides_true,
                    self._cb_all_peptides_pred,
                    self.decoder._peptide_mass.masses,
                    scores=self._cb_all_scores,
                    positional_scores=self._cb_all_positional_scores,
                    steps=self._cb_all_steps,
                )
            )
            log_args = dict(on_step=False, on_epoch=True, sync_dist=True)
            self.log(
                "Peptide precision at coverage=1",
                pep_precision,
                **log_args,
            )
            self.log(
                "AA precision at coverage=1",
                aa_precision,
                **log_args,
            )
            if (
                self.top_match > 1
                and hasattr(self, "_cb_all_peptide_candidates")
                and len(self._cb_all_peptide_candidates)
                == len(self._cb_all_peptides_true)
            ):
                topk_metrics = self._topk_candidate_metrics(
                    self._cb_all_peptides_true,
                    self._cb_all_peptide_candidates,
                )
                for metric_name, metric_value in topk_metrics.items():
                    self.log(
                        f"Top{self.top_match} {metric_name}",
                        torch.tensor(metric_value, device=self.device),
                        **log_args,
                    )

        # Log history table
        callback_metrics = self.trainer.callback_metrics

        def _metric_value(name: str) -> float:
            metric = callback_metrics.get(name)
            return metric.detach().item() if metric is not None else np.nan

        metrics = {
            "step": self.trainer.global_step,
            "mask-prob": _metric_value("train_backbone_mask_prob"),
            "valid": callback_metrics["valid_CELoss"].detach().item(),
            "word-valid": _metric_value("valid_word-loss"),
            "delete-valid": _metric_value("valid_delete-loss"),
            "length-valid": _metric_value("valid_length-loss"),
            "del-recall-valid": _metric_value("valid_del_recall"),
            "del-prec-valid": _metric_value("valid_del_precision"),
        }
        if self.calculate_precision:
            metrics["valid_aa_precision"] = (
                callback_metrics["AA precision at coverage=1"].detach().item()
            )
            metrics["valid_pep_precision"] = (
                callback_metrics["Peptide precision at coverage=1"]
                .detach()
                .item()
            )
        self._history.append(metrics)
        self._log_history()

    def on_predict_batch_end(
        self,
        outputs: List[Tuple[np.ndarray, List[str], torch.Tensor]],
        *args,
    ) -> None:
        """
        Write the predicted peptide sequences and amino acid scores to the
        output file.
        """
        if self.out_writer is None:
            return
        # Triply nested lists: results -> batch -> step -> spectrum.
        for (
            spectrum_i,
            charge,
            precursor_mz,
            peptide,
            peptide_score,
            aa_scores,
        ) in outputs:
            if len(peptide) == 0:
                continue
            self.out_writer.psms.append(
                (
                    peptide,
                    tuple(spectrum_i),
                    peptide_score,
                    charge,
                    precursor_mz,
                    self.peptide_mass_calculator.mass(peptide, charge),
                    ",".join(list(map("{:.5f}".format, aa_scores))),
                ),
            )

    def _log_history(self) -> None:
        """
        Write log to console, if requested.
        """
        # Log only if all output for the current epoch is recorded.
        if len(self._history) == 0:
            return
        if len(self._history) == 1:
            header = (
                "Step\tMaskProb\tTrain loss\tWord-loss\tAlign-loss\tDelete-loss"
                "\tLength-loss\tValid loss\tWord-valid\tDelete-valid"
                "\tLength-valid\tDelRecall-tr\tDelPrec-tr"
                "\tDelRecall-val\tDelPrec-val\tDelMask%\tDelEffRatio\t"
            )
            if self.calculate_precision:
                header += "Peptide precision\tAA precision"

            logger.info(header)
        metrics = self._history[-1]
        if metrics["step"] % self.n_log == 0:
            msg = (
                "%i\t%.4f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f"
                "\t%.6f\t%.6f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.2f"
            )
            vals = [
                metrics["step"],
                metrics.get("mask-prob", np.nan),
                metrics.get("train", np.nan),
                metrics.get("word-train", np.nan),
                metrics.get("align-train", np.nan),
                metrics.get("delete-train", np.nan),
                metrics.get("length-train", np.nan),
                metrics.get("valid", np.nan),
                metrics.get("word-valid", np.nan),
                metrics.get("delete-valid", np.nan),
                metrics.get("length-valid", np.nan),
                metrics.get("del-recall-train", np.nan),
                metrics.get("del-prec-train", np.nan),
                metrics.get("del-recall-valid", np.nan),
                metrics.get("del-prec-valid", np.nan),
                metrics.get("del-mask-pct", np.nan),
                metrics.get("del-eff-ratio", np.nan),
            ]

            if self.calculate_precision:
                msg += "\t%.6f\t%.6f"
                vals += [
                    metrics.get("valid_pep_precision", np.nan),
                    metrics.get("valid_aa_precision", np.nan),
                ]

            logger.info(msg, *vals)


    def configure_optimizers(
        self,
    ) -> Tuple[torch.optim.Optimizer, Dict[str, Any]]:
        """
        Initialize the optimizer.

        This is used by pytorch-lightning when preparing the model for training.

        Returns
        -------
        Tuple[torch.optim.Optimizer, Dict[str, Any]]
            The initialized AdamW optimizer and its learning rate scheduler.
        """
        # Separate parameter groups.
        # When partial freeze is active, frozen params (requires_grad=False)
        # are automatically excluded from optimizer.
        encoder_params = []
        length_params = []
        other_params = []
        enc_lr_factor = float(getattr(self, "encoder_lr_factor", 1.0))
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("decoder.length_"):
                length_params.append(param)
            elif enc_lr_factor != 1.0 and name.startswith("encoder."):
                encoder_params.append(param)
            else:
                other_params.append(param)

        base_lr = self.opt_kwargs.get("lr", 5e-4)
        opt_kwargs_no_lr = {k: v for k, v in self.opt_kwargs.items() if k != "lr"}

        param_groups = [{"params": other_params, "lr": base_lr}]
        if encoder_params:
            param_groups.append(
                {"params": encoder_params, "lr": base_lr * enc_lr_factor}
            )
        if length_params:
            param_groups.append(
                {"params": length_params, "lr": base_lr * self.length_lr_factor}
            )

        optimizer = torch.optim.AdamW(
            param_groups,
            **opt_kwargs_no_lr,
            fused=bool(other_params and other_params[0].is_cuda),
        )
        # Apply learning rate scheduler per step.
        lr_scheduler = CosineWarmupScheduler(
            optimizer,
            self.warmup_iters,
            self.cosine_schedule_period_iters,
            min_lr_factor=self.min_lr_factor,
        )
        return [optimizer], {"scheduler": lr_scheduler, "interval": "step"}


class CosineWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    """
    Learning rate scheduler: linear warmup followed by cosine decay to min_lr_factor.

    After warmup + cosine period, LR holds at min_lr_factor.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
        Optimizer object.
    warmup_iters : int
        The number of iterations for linear warm-up.
    cosine_schedule_period_iters : int
        The number of iterations for cosine decay after warmup.
    min_lr_factor : float, optional
        The minimum learning rate factor as a fraction of the base learning rate. Default is 0.001.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_iters: int,
        cosine_schedule_period_iters: int,
        min_lr_factor: float = 0.001,
    ):
        self.warmup_iters = warmup_iters
        self.cosine_schedule_period_iters = cosine_schedule_period_iters
        self.min_lr_factor = min_lr_factor
        super().__init__(optimizer)

    def get_lr(self):
        lr_factor = self.get_lr_factor(epoch=self.last_epoch)
        return [base_lr * lr_factor for base_lr in self.base_lrs]

    def get_lr_factor(self, epoch):
        """
        Calculate learning rate factor: warmup then cosine decay.

        After the warmup + cosine period, LR stays at min_lr_factor.
        """
        current_epoch = epoch

        if current_epoch <= self.warmup_iters:
            # Warmup phase
            lr_factor = self.min_lr_factor + (
                1.0 - self.min_lr_factor
            ) * (current_epoch / self.warmup_iters)
        elif current_epoch < self.warmup_iters + self.cosine_schedule_period_iters:
            # Cosine decay phase
            decay_epoch = current_epoch - self.warmup_iters
            cosine_factor = 0.5 * (
                1
                + np.cos(
                    np.pi * decay_epoch / self.cosine_schedule_period_iters
                )
            )
            lr_factor = (
                self.min_lr_factor
                + (1.0 - self.min_lr_factor) * cosine_factor
            )
        else:
            # Past the schedule — hold at min LR
            lr_factor = self.min_lr_factor

        return lr_factor
