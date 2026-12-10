"""Base Transformer models for working with mass spectra and peptides"""
import re
import warnings

import numba
import numpy as np
import torch
import torch.nn.functional as F

from .encoders import FloatEncoder, PeakEncoder, PositionalEncoder
from ..masses import PeptideMass
from .. import utils
from ...denovo.mass_constrained import (
    build_search_residue_table,
    mass_constrained_beam_search,
    merge_isobaric_il,
)


@numba.njit(parallel=True, cache=True)
def _lcs_mismatch_labels(
    src: np.ndarray,
    tgt: np.ndarray,
    padding_idx: int,
) -> np.ndarray:
    b_sz, s_len = src.shape
    t_len = tgt.shape[1]
    labels = np.zeros((b_sz, s_len), dtype=np.int64)
    for b in numba.prange(b_sz):
        hyp_len = 0
        for i in range(s_len):
            if src[b, i] != padding_idx:
                hyp_len += 1
        ref_len = 0
        for j in range(t_len):
            if tgt[b, j] != padding_idx:
                ref_len += 1

        dp = np.empty((hyp_len + 1, ref_len + 1), dtype=np.int32)
        for i in range(hyp_len + 1):
            dp[i, 0] = i
        for j in range(ref_len + 1):
            dp[0, j] = j

        for i in range(1, hyp_len + 1):
            si = src[b, i - 1]
            for j in range(1, ref_len + 1):
                c1 = dp[i - 1, j] + 1
                c2 = dp[i, j - 1] + 1
                m = c1 if c1 < c2 else c2
                c3 = dp[i - 1, j - 1] + (0 if si == tgt[b, j - 1] else 2)
                dp[i, j] = c3 if c3 < m else m

        i = hyp_len
        j = ref_len
        while i > 0 or j > 0:
            cur = dp[i, j]
            if j > 0 and dp[i, j - 1] < cur:
                j -= 1
            elif i > 0 and dp[i - 1, j] < cur:
                labels[b, i - 1] = 1
                i -= 1
            else:
                i -= 1
                j -= 1
    return labels


def _compute_correctness_targets(
    in_tokens: torch.Tensor,
    out_tokens: torch.Tensor,
    padding_idx: int,
) -> torch.Tensor:
    src_np = in_tokens.detach().cpu().numpy()
    tgt_np = out_tokens.detach().cpu().numpy()
    out_np = _lcs_mismatch_labels(src_np, tgt_np, int(padding_idx))
    return torch.from_numpy(out_np).to(
        device=in_tokens.device, dtype=in_tokens.dtype, non_blocking=True
    )


class _GradScale(torch.autograd.Function):
    """Scale gradients in the backward pass."""

    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output * ctx.scale, None


class GradientScaler(torch.nn.Module):
    """Module that passes input unchanged but scales gradients by a factor."""

    def __init__(self, scale: float = 0.1):
        super().__init__()
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradScale.apply(x, self.scale)


class SpectrumEncoder(torch.nn.Module):
    """A Transformer encoder for input mass spectra.

    Parameters
    ----------
    dim_model : int, optional
        The latent dimensionality to represent peaks in the mass spectrum.
    n_head : int, optional
        The number of attention heads in each layer. ``dim_model`` must be
        divisible by ``n_head``.
    dim_feedforward : int, optional
        The dimensionality of the fully connected layers in the Transformer
        layers of the model.
    n_layers : int, optional
        The number of Transformer layers.
    dropout : float, optional
        The dropout probability for all layers.
    peak_encoder : bool, optional
        Use positional encodings m/z values of each peak.
    dim_intensity: int or None, optional
        The number of features to use for encoding peak intensity.
        The remaining (``dim_model - dim_intensity``) are reserved for
        encoding the m/z value.
    """

    def __init__(
        self,
        dim_model=128,
        n_head=8,
        dim_feedforward=1024,
        n_layers=1,
        dropout=0,
        peak_encoder=True,
        dim_intensity=None,
    ):
        """Initialize a SpectrumEncoder"""
        super().__init__()

        self.latent_spectrum = torch.nn.Parameter(torch.randn(1, 1, dim_model))

        if peak_encoder:
            self.peak_encoder = PeakEncoder(
                dim_model,
                dim_intensity=dim_intensity,
            )
        else:
            self.peak_encoder = torch.nn.Linear(2, dim_model)

        # The Transformer layers:
        layer = torch.nn.TransformerEncoderLayer(
            d_model=dim_model,
            nhead=n_head,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            dropout=dropout,
        )

        self.transformer_encoder = torch.nn.TransformerEncoder(
            layer,
            num_layers=n_layers,
        )

    @staticmethod
    def reorder_encoder_out(precursors, memory, memory_key_padding, new_order):
        """
        Reorder encoder output according to *new_order*.

        Args:
            memory, memory_key_padding: output from the ``forward()`` method
            new_order (LongTensor): desired order

        Returns:
            precursors, memory, memory_key_padding rearranged according to *new_order*
        """

        if precursors is None or precursors.size(0) == 0:
            new_precursors = None
        else:
            new_precursors = precursors.index_select(0, new_order)

        if memory is None or memory.size(0) == 0:
            new_encoder_out = None
        else:
            new_encoder_out = memory.index_select(0, new_order)

        if memory_key_padding is None or memory_key_padding.size(0) == 0:
            new_encoder_padding_mask = None
        else:
            new_encoder_padding_mask = memory_key_padding.index_select(
                0, new_order
            )

        return new_precursors, new_encoder_out, new_encoder_padding_mask

    def forward(self, spectra):
        """The forward pass.

        Parameters
        ----------
        spectra : torch.Tensor of shape (n_spectra, n_peaks, 2)
            The spectra to embed. Axis 0 represents a mass spectrum, axis 1
            contains the peaks in the mass spectrum, and axis 2 is essentially
            a 2-tuple specifying the m/z-intensity pair for each peak. These
            should be zero-padded, such that all of the spectra in the batch
            are the same length.

        Returns
        -------
        latent : torch.Tensor of shape (n_spectra, n_peaks + 1, dim_model)
            The latent representations for the spectrum and each of its
            peaks.
        mem_mask : torch.Tensor
            The memory mask specifying which elements were padding in X.
        """
        zeros = ~spectra.sum(dim=2).bool()
        mask = [
            torch.tensor([[False]] * spectra.shape[0]).type_as(zeros),
            zeros,
        ]
        mask = torch.cat(mask, dim=1)
        peaks = self.peak_encoder(spectra)

        # Add the spectrum representation to each input.
        latent_spectra = self.latent_spectrum.expand(peaks.shape[0], -1, -1)

        peaks = torch.cat([latent_spectra, peaks], dim=1)
        return self.transformer_encoder(peaks, src_key_padding_mask=mask), mask

    @property
    def device(self):
        """The current device for the model"""
        return next(self.parameters()).device


class _PeptideTransformer(torch.nn.Module):
    """A transformer base class for peptide sequences.

    Parameters
    ----------
    dim_model : int
        The latent dimensionality to represent the amino acids in a peptide
        sequence.
    pos_encoder : bool
        Use positional encodings for the amino acid sequence.
    residues: Dict or str {"massivekb", "canonical"}, optional
        The amino acid dictionary and their masses. By default this is only
        the 20 canonical amino acids, with cysteine carbamidomethylated. If
        "massivekb", this dictionary will include the modifications found in
        MassIVE-KB. Additionally, a dictionary can be used to specify a custom
        collection of amino acids and masses.
    max_charge : int
        The maximum charge to embed.
    """

    def __init__(
        self,
        dim_model,
        pos_encoder,
        residues,
        max_charge,
    ):
        super().__init__()
        self.reverse = False
        self._peptide_mass = PeptideMass(residues=residues)
        self._amino_acids = (
            list(self._peptide_mass.masses.keys()) + ["&"] + ["$"] + ["mask"]
        )  # add a placeholder for start
        self._idx2aa = {i + 1: aa for i, aa in enumerate(self._amino_acids)}
        self._aa2idx = {aa: i for i, aa in self._idx2aa.items()}

        if pos_encoder:
            self.pos_encoder = PositionalEncoder(dim_model)
        else:
            self.pos_encoder = torch.nn.Identity()

        self.charge_encoder = torch.nn.Embedding(max_charge, dim_model)
        self.aa_encoder = torch.nn.Embedding(
            len(self._amino_acids) + 1,
            dim_model,
            padding_idx=0,
        )
        self.max_charge = max_charge

    def tokenize(self, sequence, partial=False):
        """Transform a peptide sequence into tokens

        Parameters
        ----------
        sequence : str
            A peptide sequence.

        Returns
        -------
        torch.Tensor
            The token for each amino acid in the peptide sequence.
        """
        if not isinstance(sequence, str):
            return sequence  # Assume it is already tokenized.

        sequence = sequence.replace("I", "L")
        sequence = re.split(r"(?<=.)(?=[A-Z])", sequence)
        if self.reverse:
            sequence = list(reversed(sequence))

        if not partial:
            sequence += ["$"]
            sequence = ["&"] + sequence
        try:
            tokens = [self._aa2idx[aa] for aa in sequence]
        except Exception as e:
            print(f"sequence:{sequence}")
            raise
        tokens = torch.tensor(tokens, device=self.device)
        return tokens

    def detokenize(self, tokens):
        """Transform tokens back into a peptide sequence.

        Parameters
        ----------
        tokens : torch.Tensor of shape (n_amino_acids,)
            The token for each amino acid in the peptide sequence.

        Returns
        -------
        list of str
            The amino acids in the peptide sequence.
        """
        sequence = [self._idx2aa.get(i.item(), "") for i in tokens]

        if self.reverse:
            sequence = list(reversed(sequence))

        return sequence

    @property
    def vocab_size(self):
        """Return the number of amino acids"""
        return len(self._aa2idx)

    @property
    def device(self):
        """The current device for the model"""
        return next(self.parameters()).device


class PeptideDecoder(_PeptideTransformer):
    """A transformer decoder for peptide sequences.

    Parameters
    ----------
    dim_model : int, optional
        The latent dimensionality to represent peaks in the mass spectrum.
    n_head : int, optional
        The number of attention heads in each layer. ``dim_model`` must be
        divisible by ``n_head``.
    dim_feedforward : int, optional
        The dimensionality of the fully connected layers in the Transformer
        layers of the model.
    n_layers : int, optional
        The number of Transformer layers.
    dropout : float, optional
        The dropout probability for all layers.
    pos_encoder : bool, optional
        Use positional encodings for the amino acid sequence.
    reverse : bool, optional
        Sequence peptides from c-terminus to n-terminus.
    residues: Dict or str {"massivekb", "canonical"}, optional
        The amino acid dictionary and their masses. By default this is only
        the 20 canonical amino acids, with cysteine carbamidomethylated. If
        "massivekb", this dictionary will include the modifications found in
        MassIVE-KB. Additionally, a dictionary can be used to specify a custom
        collection of amino acids and masses.
    """

    _FRAGMENT_ION_MAX_CHARGE = 2
    _FRAGMENT_ION_TOLERANCE_PPM = 20.0
    _FRAGMENT_ION_MIN_TOLERANCE_DA = 0.02

    def __init__(
        self,
        dim_model=128,
        n_head=8,
        dim_feedforward=1024,
        n_layers=1,
        dropout=0,
        head_dropout=0.0,
        pos_encoder=True,
        reverse=False,
        residues="canonical",
        max_charge=5,
        train_label_smoothing=0.01,
        max_length=30,
        length_grad_scale=0.1,
        length_loss_factor=0.2,
        backbone_full_mask_word_loss_factor=0.0,
        delete_length_sampling_enabled=True,
        imitation_multi_error_mask=False,
        imitation_mass_constrained=False,
        imitation_precursor_tol_ppm=15.0,
        imitation_isotope_errors=(0, 1),
    ):
        """Initialize a PeptideDecoder"""
        super().__init__(
            dim_model=dim_model,
            pos_encoder=pos_encoder,
            residues=residues,
            max_charge=max_charge,
        )
        self.reverse = reverse
        # Additional model components
        self.mass_encoder = FloatEncoder(dim_model)

        self.output_embed_dim = dim_model

        self.pad = 0
        self.bos = self._aa2idx["&"]
        self.eos = self._aa2idx["$"]
        self.unk = self._aa2idx["mask"]

        vocab_size = len(self._amino_acids) + 1
        self.register_buffer(
            "_mass_canonical",
            torch.arange(vocab_size, dtype=torch.long),
        )
        token_masses = torch.zeros(vocab_size, dtype=torch.float32)
        for idx, aa in self._idx2aa.items():
            if aa in self._peptide_mass.masses:
                token_masses[idx] = float(self._peptide_mass.masses[aa])
        self.register_buffer("_aa_mass", token_masses)

        self.output_projection = torch.nn.Linear(
            self.aa_encoder.weight.shape[1],
            self.aa_encoder.weight.shape[0],
            bias=False,
        )
        self.delete_dropout = torch.nn.Dropout(head_dropout)
        self.delete_proj = torch.nn.Linear(self.output_embed_dim, 2)

        # Length predictor: cross-attention pooling + 2-layer MLP
        self.length_loss_factor = length_loss_factor
        self.backbone_full_mask_word_loss_factor = float(
            backbone_full_mask_word_loss_factor
        )
        self.length_grad_scaler = GradientScaler(scale=length_grad_scale)
        self.max_length_classes = max_length
        self.delete_length_sampling_enabled = bool(delete_length_sampling_enabled)
        self.imitation_multi_error_mask = bool(imitation_multi_error_mask)
        self.imitation_mass_constrained = bool(imitation_mass_constrained)
        self.imitation_precursor_tol_ppm = float(imitation_precursor_tol_ppm)
        self.imitation_isotope_errors = tuple(int(x) for x in imitation_isotope_errors)
        self.length_attn_pool = torch.nn.MultiheadAttention(
            embed_dim=dim_model,
            num_heads=4,
            dropout=0.1,
            batch_first=True,
        )
        self.length_norm = torch.nn.LayerNorm(dim_model)
        self.length_dropout = torch.nn.Dropout(0.1)
        self.length_predictor = torch.nn.Sequential(
            torch.nn.Linear(dim_model, dim_model // 2),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(dim_model // 2, self.max_length_classes),
        )

        # TODO: tie output projection weights with input embedding weights, only enable this for fine-tuning
        # self.output_projection.weight = self.aa_encoder.weight

        self.train_label_smoothing = train_label_smoothing
        layer = torch.nn.TransformerDecoderLayer(
            d_model=dim_model,
            nhead=n_head,
            dim_feedforward=dim_feedforward,
            batch_first=True,
            dropout=dropout,
        )

        self.transformer_decoder = torch.nn.TransformerDecoder(
            layer,
            num_layers=n_layers,
        )

    def forward(
        self, sequences, precursors, memory, memory_key_padding_mask,
        prob=0.5, spectra=None,
    ):
        """Stage-1 backbone MLM + length prediction forward pass."""
        precursor_masses_raw = precursors[:, 0]
        masses = self.mass_encoder(precursor_masses_raw.unsqueeze(1))  # [B,1,C]
        charge_idx = precursors[:, 1].to(torch.long).add_(-1)
        charge_idx.clamp_(0, self.max_charge - 1)
        charges = self.charge_encoder(charge_idx).unsqueeze(1)  # [B,1,C]
        precursors_emb = masses + charges  # [B,1,C]

        if isinstance(sequences, torch.Tensor):
            tokens = sequences.to(device=precursors_emb.device, dtype=torch.long)
        else:
            seqs = utils.listify(sequences) if sequences is not None else []
            if seqs:
                toks = [self.tokenize(s) for s in seqs]
                tokens = torch.nn.utils.rnn.pad_sequence(
                    toks, batch_first=True
                ).to(device=precursors_emb.device, dtype=torch.long)
            else:
                tokens = torch.empty(
                    0, 0, dtype=torch.long, device=precursors_emb.device
                )

        masked_tokens, masked_position = self.inject_noise(
            tokens,
            p=prob,
            mode="mask",
            return_mask=True,
        )
        features, _ = self.extract_features(
            masked_tokens,
            precursors_out=precursors_emb,
            encoder_out=memory,
            encoder_out_mask=memory_key_padding_mask,
            precursor_masses=precursor_masses_raw,
        )
        word_out = self.output_projection(features)

        aa_mask = (
            (tokens != self.pad)
            & (tokens != self.bos)
            & (tokens != self.eos)
        )
        length_tgt = aa_mask.sum(dim=1).clamp(max=self.max_length_classes - 1)
        length_logits = self.forward_length_from_decoder(
            precursors_emb, memory, memory_key_padding_mask,
        )
        bsz = tokens.size(0)

        outputs = {
            "word": {
                "out": word_out,
                "tgt": tokens,
                "mask": masked_position,
                "features": features,
                "input_tokens": masked_tokens,
                "ls": self.train_label_smoothing,
            },
            "length": {
                "out": length_logits.unsqueeze(1),
                "tgt": length_tgt.unsqueeze(1),
                "mask": torch.ones(
                    bsz, 1, dtype=torch.bool, device=tokens.device,
                ),
                "ls": 0.0,
                "factor": self.length_loss_factor,
            },
        }
        if self.training and self.backbone_full_mask_word_loss_factor > 0:
            full_mask_tokens = tokens.masked_fill(aa_mask, self.unk)
            full_mask_features, _ = self.extract_features(
                full_mask_tokens,
                precursors_out=precursors_emb,
                encoder_out=memory,
                encoder_out_mask=memory_key_padding_mask,
                precursor_masses=precursor_masses_raw,
            )
            outputs["fullmask_word"] = {
                "out": self.output_projection(full_mask_features),
                "tgt": tokens,
                "mask": aa_mask,
                "ls": self.train_label_smoothing,
                "factor": self.backbone_full_mask_word_loss_factor,
            }
        return outputs

    def inject_noise(
        self,
        target_tokens,
        p: float = 0.2,
        mode: str = "mask",
        return_mask: bool = False,
    ):
        def _random_delete(target_tokens, max_ratio: float = 0.0):
            max_len = target_tokens.size(1)
            target_mask = target_tokens.eq(self.pad)
            target_score = target_tokens.clone().float().uniform_()
            target_score.masked_fill_(
                target_tokens.eq(self.bos) | target_tokens.eq(self.eos), 0.0
            )
            target_score.masked_fill_(target_mask, 1)
            target_score, target_rank = target_score.sort(1)
            target_length = target_mask.size(1) - target_mask.float().sum(
                1, keepdim=True
            )

            # do not delete <bos> and <eos> (we assign 0 score for them)
            target_cutoff = (
                (
                    2
                    + (
                        (target_length - 2)
                        * (
                            1.0
                            - target_score.new_zeros(
                                target_score.size(0), 1
                            ).uniform_(max_ratio, 1.0)
                        )
                    ).long()
                )
                if max_ratio > 0
                else (
                    2
                    + (
                        (target_length - 2)
                        * target_score.new_zeros(
                            target_score.size(0), 1
                        ).uniform_()
                    ).long()
                )
            )
            if max_ratio < 0.0:
                target_cutoff = 2
            target_cutoff = target_score.sort(1)[1] >= target_cutoff

            prev_target_tokens = (
                target_tokens.gather(1, target_rank)
                .masked_fill_(target_cutoff, self.pad)
                .gather(
                    1,
                    target_rank.masked_fill_(target_cutoff, max_len).sort(1)[
                        1
                    ],
                )
            )
            prev_target_tokens = prev_target_tokens[
                :, : prev_target_tokens.ne(self.pad).sum(1).max()
            ]

            return prev_target_tokens

        def _random_mask_pct(target_tokens, p: float):
            """
            Randomly mask approximately a p fraction of maskable tokens
            in each sequence.
            Args:
            target_tokens: LongTensor of shape (B, T)
            p: masking ratio in [0, 1)
            Returns:
            prev_target_tokens: LongTensor of shape (B, T), with masked
                positions replaced by unk
            mask_positions: BoolTensor of shape (B, T), True at masked
                positions
            """
            p = float(p)
            p = max(0.0, min(1.0, p))
            B, T = target_tokens.size()
            # find valid positions (exclude pad/bos/eos)
            special = (target_tokens == self.pad) | (target_tokens == self.bos) | (target_tokens == self.eos)
            valid_mask = ~special  # (B, T)
            n_valid = valid_mask.sum(dim=1)  # (B,)
            k = torch.ceil(n_valid.float() * p).long()  # (B,)

            # Randomly rank positions in each row and select the first k valid ones.
            scores = torch.rand(B, T, device=target_tokens.device)
            scores = scores.masked_fill(~valid_mask, float("inf"))
            order = scores.argsort(dim=1)  # (B, T)
            ranks = order.argsort(dim=1)  # (B, T)
            mask_positions = valid_mask & (ranks < k.unsqueeze(1))

            ret = target_tokens.clone()
            ret[mask_positions] = self.unk
            return ret, mask_positions

        if mode == "delete":
            noisy_tokens = _random_delete(target_tokens, -1.0)
            if return_mask:
                return noisy_tokens, torch.zeros_like(noisy_tokens).bool()
            return noisy_tokens

        noisy_tokens, mask_positions = _random_mask_pct(target_tokens, p)
        if return_mask:
            return noisy_tokens, mask_positions
        return noisy_tokens

    def precompute_cross_kv(self, encoder_out):
        """Precompute cross-attention K and V projections for all decoder layers.

        The encoder output (spectrum representation) is constant across all
        iterations of the refinement loop.  By projecting K and V once we
        eliminate redundant linear projections on every ``extract_features``
        call (~50% of cross-attention cost per layer × 9 layers × many calls).

        Parameters
        ----------
        encoder_out : torch.Tensor of shape (B, N, C)
            Encoder hidden states.

        Returns
        -------
        cached_cross_kv : list of (K, V) tuples
            One (K, V) pair per decoder layer.
            K, V : torch.Tensor of shape (B, N, C)
        """
        cached = []
        for layer in self.transformer_decoder.layers:
            mha = layer.multihead_attn  # cross-attention module
            # mha.in_proj_weight is [3*C, C] (Q, K, V stacked)
            # mha.in_proj_bias   is [3*C]
            C = mha.embed_dim
            w = mha.in_proj_weight  # [3C, C]
            b = mha.in_proj_bias    # [3C]
            # K = encoder_out @ W_k^T + b_k  (rows C:2C)
            # V = encoder_out @ W_v^T + b_v  (rows 2C:3C)
            k = F.linear(encoder_out, w[C:2*C], b[C:2*C])    # [B, N, C]
            v = F.linear(encoder_out, w[2*C:3*C], b[2*C:3*C])  # [B, N, C]
            cached.append((k, v))
        return cached

    def extract_features(
        self,
        prev_output_tokens,
        precursors_out,
        encoder_out=None,
        encoder_out_mask=None,
        cached_cross_kv=None,
        precursor_masses=None,
    ):
        """
        Similar to *forward* but only return features.
        Inputs:
            prev_output_tokens: Tensor(B, T)
            encoder_out: a dictionary of hidden states and masks
            cached_cross_kv: optional precomputed cross-attention K/V from
                ``precompute_cross_kv``.  When provided, cross-attention
                layers reuse these projections instead of recomputing from
                ``encoder_out``.

        Returns:
            tuple:
                - the decoder's features of shape `(batch, tgt_len, embed_dim)`
                - a dictionary with any model-specific outputs
            the LevenshteinTransformer decoder has full-attention to all generated tokens
        """
        # Feed through model:
        if prev_output_tokens is None:
            # Only precursor token (no peptide tokens yet)
            tgt = precursors_out
            tgt_key_padding_mask = torch.zeros(
                precursors_out.size(0),
                precursors_out.size(1),
                dtype=torch.bool,
                device=precursors_out.device,
            )
        else:
            # Reuse aa embeddings if provided (saves 1–2 extra matmuls per step)
            token_embed = self.aa_encoder(prev_output_tokens)  # [B, T, C]

            # Concatenate precursor at position 0 + peptide tokens from position 1 onward
            # Shapes: precursors_out [B,1,C], token_embed[:,1:,:] [B,T-1,C]  => tgt [B,T,C]
            tgt = torch.cat([precursors_out, token_embed[:, 1:, :]], dim=1)

            # Build padding mask from tokens, not from float sums.
            # Pad applies only to the peptide positions. Precursor position is always valid (False).
            # prev_output_tokens: [B, T]
            # mask for token positions 1..T-1:
            pad_token_mask = (
                prev_output_tokens[:, 1:] == self.pad
            )  # [B, T-1] bool
            # prepend a False column for the precursor slot:
            tgt_key_padding_mask = torch.cat(
                [
                    torch.zeros(
                        pad_token_mask.size(0),
                        1,
                        dtype=torch.bool,
                        device=pad_token_mask.device,
                    ),
                    pad_token_mask,
                ],
                dim=1,
            )
        # Positional encodings (expects [B, T, C] and returns same)
        x = self.pos_encoder(tgt)

        if cached_cross_kv is not None:
            # --- Custom layer-by-layer forward with cached cross-attn KV ---
            mem_mask = encoder_out_mask.to(self.device)
            for layer_idx, layer in enumerate(self.transformer_decoder.layers):
                cached_k, cached_v = cached_cross_kv[layer_idx]
                x = self._decoder_layer_with_cached_kv(
                    layer, x, cached_k, cached_v,
                    tgt_key_padding_mask, mem_mask,
                )
            preds = self.transformer_decoder.norm(x) if self.transformer_decoder.norm is not None else x
        else:
            # --- Standard path (training, length prediction, etc.) ---
            preds = self.transformer_decoder(
                tgt=x,
                memory=encoder_out,
                tgt_mask=None,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=encoder_out_mask.to(self.device),
            )

        return preds, {"attn": None, "inner_states": None}

    @staticmethod
    def _decoder_layer_with_cached_kv(
        layer, x, cached_k, cached_v,
        tgt_key_padding_mask, memory_key_padding_mask,
    ):
        """Run one TransformerDecoderLayer but inject pre-projected K/V
        into the cross-attention sub-layer.

        This mirrors ``TransformerDecoderLayer.forward`` (batch_first,
        norm_first=False) but replaces the cross-attention key/value
        linear projections with the precomputed tensors.
        """
        # --- 1. Self-attention ---
        sa = layer.self_attn(
            x, x, x,
            attn_mask=None,
            key_padding_mask=tgt_key_padding_mask,
            need_weights=False,
        )[0]
        x = layer.norm1(x + layer.dropout1(sa))

        # --- 2. Cross-attention with cached K, V ---
        mha = layer.multihead_attn
        C = mha.embed_dim
        num_heads = mha.num_heads
        head_dim = C // num_heads
        bsz = x.size(0)

        # Project Q from current decoder hidden state
        q = F.linear(x, mha.in_proj_weight[:C], mha.in_proj_bias[:C])

        # Reshape for multi-head: [B, T/N, num_heads, head_dim] -> [B*num_heads, T/N, head_dim]
        q = q.view(bsz, -1, num_heads, head_dim).transpose(1, 2).reshape(bsz * num_heads, -1, head_dim)
        k = cached_k.view(bsz, -1, num_heads, head_dim).transpose(1, 2).reshape(bsz * num_heads, -1, head_dim)
        v = cached_v.view(bsz, -1, num_heads, head_dim).transpose(1, 2).reshape(bsz * num_heads, -1, head_dim)

        # Scaled dot-product attention
        scale = head_dim ** -0.5
        attn_weights = torch.bmm(q, k.transpose(1, 2)) * scale

        # Apply memory padding mask
        if memory_key_padding_mask is not None:
            # memory_key_padding_mask: [B, N] -> [B, 1, N] -> [B*num_heads, 1, N]
            mask = memory_key_padding_mask.unsqueeze(1).expand(-1, num_heads, -1).reshape(bsz * num_heads, 1, -1)
            attn_weights = attn_weights.masked_fill(mask, float('-inf'))

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = F.dropout(attn_weights, p=mha.dropout, training=mha.training)
        attn_output = torch.bmm(attn_weights, v)

        # Reshape back: [B*num_heads, T, head_dim] -> [B, T, C]
        attn_output = attn_output.view(bsz, num_heads, -1, head_dim).transpose(1, 2).reshape(bsz, -1, C)
        # Output projection
        attn_output = F.linear(attn_output, mha.out_proj.weight, mha.out_proj.bias)

        x = layer.norm2(x + layer.dropout2(attn_output))

        # --- 3. Feed-forward (unchanged) ---
        ff = layer.linear2(layer.dropout(layer.activation(layer.linear1(x))))
        x = layer.norm3(x + layer.dropout3(ff))

        return x

    def forward_length_from_decoder(
        self, precursors, encoder_out, encoder_out_mask,
    ):
        """Predict total peptide length via attention pooling over spectrum.

        Parameters
        ----------
        precursors : torch.Tensor of shape (B, 1, C)
            Precursor embeddings (mass + charge).
        encoder_out : torch.Tensor of shape (B, n_peaks, C)
            Encoder hidden states.
        encoder_out_mask : torch.Tensor of shape (B, n_peaks)
            Encoder padding mask (True = padding).

        Returns
        -------
        length_logits : torch.Tensor of shape (B, max_length_classes)
            Logits for each possible peptide length.
        """
        enc = self.length_grad_scaler(encoder_out)
        # Cross-attention: precursor queries attend to spectrum keys/values
        h, _ = self.length_attn_pool(
            query=precursors,          # [B, 1, C]
            key=enc,                   # [B, N, C]
            value=enc,                 # [B, N, C]
            key_padding_mask=encoder_out_mask,
        )  # [B, 1, C]
        h = self.length_norm(h + precursors)  # residual + layer norm
        h = h.squeeze(1)              # [B, C]
        h = self.length_dropout(h)
        return self.length_predictor(h)  # [B, max_length_classes]

    def forward_word_del(
        self, normalize, precursors, encoder_out, encoder_out_mask,
        prev_output_tokens, cached_cross_kv=None, precursor_masses=None,
    ):
        """Predict which tokens to delete (binary: keep vs delete).

        Parameters
        ----------
        normalize : bool
            If True, return log-softmax probabilities; otherwise raw logits.
        precursors : torch.Tensor of shape (B, 1, C)
            Precursor embeddings.
        encoder_out : torch.Tensor of shape (B, n_peaks, C)
            Encoder hidden states.
        encoder_out_mask : torch.Tensor of shape (B, n_peaks)
            Encoder padding mask.
        prev_output_tokens : torch.Tensor of shape (B, T)
            Current token sequence.
        cached_cross_kv : optional
            Precomputed cross-attention K/V from ``precompute_cross_kv``.

        Returns
        -------
        word_del_out : torch.Tensor of shape (B, T, 2)
            Delete logits (or log-probs) for each token.
        extra : None
        """
        features, _ = self.extract_features(
            prev_output_tokens,
            precursors_out=precursors,
            encoder_out=encoder_out,
            encoder_out_mask=encoder_out_mask,
            cached_cross_kv=cached_cross_kv,
            precursor_masses=precursor_masses,
        )
        word_del_out = self.delete_proj(self.delete_dropout(features))  # [B, T, 2]
        if normalize:
            return F.log_softmax(word_del_out, dim=-1), features
        return word_del_out, features

    def forward_word_fill(
        self, normalize, precursors, encoder_out, encoder_out_mask,
        prev_output_tokens, cached_cross_kv=None, precursor_masses=None,
    ):
        """Predict which token to fill in each mask/UNK position.

        Parameters
        ----------
        normalize : bool
            If True, return log-softmax probabilities; otherwise raw logits.
        precursors : torch.Tensor of shape (B, 1, C)
            Precursor embeddings.
        encoder_out : torch.Tensor of shape (B, n_peaks, C)
            Encoder hidden states.
        encoder_out_mask : torch.Tensor of shape (B, n_peaks)
            Encoder padding mask.
        prev_output_tokens : torch.Tensor of shape (B, T)
            Current token sequence (with UNK at positions to predict).
        cached_cross_kv : optional
            Precomputed cross-attention K/V from ``precompute_cross_kv``.

        Returns
        -------
        word_fill_out : torch.Tensor of shape (B, T, V)
            Token logits (or log-probs) for each position.
        extra : None
        """
        features, _ = self.extract_features(
            prev_output_tokens,
            precursors_out=precursors,
            encoder_out=encoder_out,
            encoder_out_mask=encoder_out_mask,
            cached_cross_kv=cached_cross_kv,
            precursor_masses=precursor_masses,
        )
        word_fill_out = self.output_projection(features)  # [B, T, V]
        if normalize:
            return F.log_softmax(word_fill_out, dim=-1), None
        return word_fill_out, None

    def forward_length_prediction(
        self, precursors, memory, memory_key_padding_mask,
    ):
        """Predict peptide length from encoder output.

        Parameters
        ----------
        precursors : torch.Tensor of shape (B, 1, C)
            Precursor embeddings (mass + charge).
        memory : torch.Tensor of shape (B, n_peaks, C)
            Encoder output.
        memory_key_padding_mask : torch.Tensor of shape (B, n_peaks)
            Encoder padding mask.

        Returns
        -------
        length_logits : torch.Tensor of shape (B, max_length_classes)
            Logits for each possible peptide length.
        """
        return self.forward_length_from_decoder(
            precursors, memory, memory_key_padding_mask
        )

    @torch.no_grad()
    def _build_mass_constrained_imitation_input(
        self,
        init_tokens: torch.Tensor,
        word_logits: torch.Tensor,
        del_lengths: torch.Tensor,
        tgt_tokens: torch.Tensor,
        precursors: torch.Tensor,
    ) -> torch.Tensor:
        device = init_tokens.device
        pad, bos, eos, unk = self.pad, self.bos, self.eos, self.unk
        bsz = init_tokens.size(0)
        i_id = self._aa2idx.get("I")
        l_id = self._aa2idx.get("L")

        res_ids, res_masses, nterm_ids = build_search_residue_table(
            self._aa2idx, self._peptide_mass.masses, device
        )
        lp, prefer_l = merge_isobaric_il(
            F.log_softmax(word_logits.float(), dim=-1), i_id, l_id
        )

        out_toks, local_rows = mass_constrained_beam_search(
            init_tokens,
            lp,
            del_lengths,
            precursors[:, 1],
            precursors[:, 2],
            res_ids,
            res_masses,
            beam_size=64,
            output_size=2,
            h2o_mass=float(self._peptide_mass.h2o),
            proton_mass=float(self._peptide_mass.proton),
            pad_id=pad,
            isotope_errors=self.imitation_isotope_errors,
            mass_tolerance_ppm=self.imitation_precursor_tol_ppm,
            label_smoothing=float(self.train_label_smoothing),
        )
        if out_toks.size(0) > 0 and prefer_l is not None:
            max_w = int(del_lengths.max().item())
            act = torch.arange(max_w, device=device)[None, :] < del_lengths[local_rows, None]
            slots = out_toks[:, 1 : 1 + max_w]
            pref_sub = prefer_l[local_rows, 1 : 1 + max_w]
            out_toks[:, 1 : 1 + max_w] = torch.where(
                (slots == i_id) & pref_sub & act,
                torch.full_like(slots, l_id),
                slots,
            )

        by_row = [[] for _ in range(bsz)]
        out_cpu = out_toks.cpu()
        for k_idx, r_idx in enumerate(local_rows.cpu().tolist()):
            by_row[r_idx].append(out_cpu[k_idx])

        tgt_cpu = tgt_tokens.cpu()
        pred_ids = word_logits.argmax(dim=-1)
        argmax_cpu = torch.where(init_tokens.eq(unk), pred_ids, init_tokens).cpu()

        def _canon(tok: int) -> int:
            return i_id if (l_id is not None and i_id is not None and tok == l_id) else tok

        def _canon_seq(t_1d: torch.Tensor):
            return [_canon(x) for x in t_1d.tolist() if x != pad]

        def _swap_adjacent(t_1d: torch.Tensor) -> torch.Tensor:
            seq = [x for x in t_1d.tolist() if x != pad]
            res_pos = [
                idx
                for idx, tok in enumerate(seq)
                if tok not in (pad, bos, eos, unk) and tok not in nterm_ids
            ]
            pairs = [
                (p, q)
                for p, q in zip(res_pos[:-1], res_pos[1:])
                if q == p + 1 and _canon(seq[p]) != _canon(seq[q])
            ]
            if pairs:
                p, q = pairs[int(torch.randint(len(pairs), (1,)).item())]
                seq[p], seq[q] = seq[q], seq[p]
            return torch.tensor(seq, dtype=torch.long)

        chosen_seqs = []
        rand_u = torch.rand(bsz).tolist() if self.training else [1.0] * bsz
        for i in range(bsz):
            gt_c = _canon_seq(tgt_cpu[i])
            cands = by_row[i]
            if cands:
                c0 = cands[0]
                if _canon_seq(c0) != gt_c:
                    chosen = c0
                elif self.training and rand_u[i] < 0.70:
                    chosen = (
                        cands[1]
                        if (len(cands) > 1 and _canon_seq(cands[1]) != gt_c)
                        else _swap_adjacent(c0)
                    )
                else:
                    chosen = c0
            else:
                chosen = (
                    _swap_adjacent(tgt_cpu[i])
                    if (self.training and rand_u[i] < 0.70)
                    else argmax_cpu[i]
                )
            chosen_seqs.append(chosen[chosen != pad])

        return torch.nn.utils.rnn.pad_sequence(
            chosen_seqs, batch_first=True, padding_value=pad
        ).to(device=device, dtype=torch.long)

    def forward_imitation(
        self, sequences, precursors, memory, memory_key_padding_mask,
        spectra=None,
    ):
        """Imitation learning forward pass.

        Pipeline:
        1. Generate initial prediction (backbone, no grad)
        2. Oracle delete targets → delete prediction (with grad)
        3. Mask one oracle-replace position in the model output and refill it

        Parameters
        ----------
        sequences : list of str or torch.Tensor
            Ground truth peptide sequences.
        precursors : torch.Tensor of shape (B, 3)
            Raw precursor info (mass, charge, mz).
        memory : torch.Tensor of shape (B, n_peaks, C)
            Encoder output.
        memory_key_padding_mask : torch.Tensor of shape (B, n_peaks)
            Encoder padding mask.

        Returns
        -------
        dict
            Loss outputs for "word", "delete", and "length".
        """
        # Encode precursors
        precursor_masses_raw = precursors[:, 0]
        masses = self.mass_encoder(precursor_masses_raw.unsqueeze(1))  # [B,1,C]
        charge_idx = precursors[:, 1].to(torch.long).add_(-1)
        charge_idx.clamp_(0, self.max_charge - 1)
        charges = self.charge_encoder(charge_idx).unsqueeze(1)  # [B,1,C]
        precursors_emb = masses + charges  # [B,1,C]

        # Tokenize ground truth
        if isinstance(sequences, torch.Tensor):
            tgt_tokens = sequences.to(
                device=precursors_emb.device, dtype=torch.long
            )
        else:
            seqs = utils.listify(sequences) if sequences is not None else []
            toks = [self.tokenize(s) for s in seqs]
            tgt_tokens = torch.nn.utils.rnn.pad_sequence(
                toks, batch_first=True
            ).to(device=precursors_emb.device, dtype=torch.long)

        pad, bos, eos, unk = self.pad, self.bos, self.eos, self.unk
        B = tgt_tokens.size(0)

        # ---- Length prediction ----
        inner = (
            (tgt_tokens != pad) & (tgt_tokens != bos) & (tgt_tokens != eos)
        )
        length_tgt = inner.sum(dim=1).clamp(max=self.max_length_classes - 1)
        length_logits = self.forward_length_from_decoder(
            precursors_emb, memory, memory_key_padding_mask,
        )
        # Save full-batch length outputs before potential hard-example filtering
        full_length_logits = length_logits
        full_length_tgt = length_tgt
        full_B = B

        # ============ Step 1: Initial prediction (backbone, no grad) ============
        with torch.no_grad():
            pred_lengths = length_logits.detach().argmax(dim=-1).clamp(min=1)

            if self.training and self.delete_length_sampling_enabled:
                n_len = min(5, length_logits.size(-1))
                length_probs = F.softmax(length_logits.detach(), dim=-1)
                topk_probs, topk_idx = torch.topk(length_probs, k=n_len, dim=-1)
                if self.imitation_mass_constrained:
                    norm_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                    pick = torch.multinomial(norm_probs, num_samples=1).squeeze(-1)
                else:
                    pick = torch.randint(n_len, (B,), device=tgt_tokens.device)
                del_lengths = topk_idx[torch.arange(B, device=tgt_tokens.device), pick].clamp(min=1)
            else:
                del_lengths = pred_lengths

            max_len = del_lengths.max().item()
            init_tokens = torch.full(
                (B, max_len + 2), pad, dtype=torch.long,
                device=tgt_tokens.device,
            )
            init_tokens[:, 0] = bos
            for i in range(B):
                L = del_lengths[i].item()
                init_tokens[i, 1 : 1 + L] = unk
                init_tokens[i, 1 + L] = eos

            features, _ = self.extract_features(
                init_tokens, precursors_out=precursors_emb,
                encoder_out=memory,
                encoder_out_mask=memory_key_padding_mask,
                precursor_masses=precursor_masses_raw,
            )
            word_logits = self.output_projection(features)
            if self.imitation_mass_constrained:
                del_input = self._build_mass_constrained_imitation_input(
                    init_tokens,
                    word_logits,
                    del_lengths,
                    tgt_tokens,
                    precursors,
                )
            else:
                pred_ids = word_logits.argmax(dim=-1)
                mask_pos = init_tokens.eq(unk)
                del_input = torch.where(mask_pos, pred_ids, init_tokens).detach().clone()

        # ============ Step 2: Delete prediction ============
        i_id = self._aa2idx.get("I")
        l_id = self._aa2idx.get("L")
        if self.imitation_mass_constrained and i_id is not None and l_id is not None:
            del_for_tgt = torch.where(del_input == l_id, torch.full_like(del_input, i_id), del_input)
            gt_for_tgt = torch.where(tgt_tokens == l_id, torch.full_like(tgt_tokens, i_id), tgt_tokens)
            word_del_targets = _compute_correctness_targets(del_for_tgt, gt_for_tgt, pad)
        else:
            word_del_targets = _compute_correctness_targets(
                del_input, tgt_tokens, pad
            )

        word_del_out, _ = self.forward_word_del(
            normalize=False, precursors=precursors_emb,
            encoder_out=memory, encoder_out_mask=memory_key_padding_mask,
            prev_output_tokens=del_input,
            precursor_masses=precursor_masses_raw,
        )
        del_mask = (
            (del_input != pad) & (del_input != bos) & (del_input != eos)
        )

        # ============ Step 3: Replace-style word prediction ============
        if tgt_tokens.size(1) < del_input.size(1):
            word_tgt = F.pad(
                tgt_tokens,
                (0, del_input.size(1) - tgt_tokens.size(1)),
                value=pad,
            )
        else:
            word_tgt = tgt_tokens[:, : del_input.size(1)]

        del_residue = (
            (del_input != pad)
            & (del_input != bos)
            & (del_input != eos)
            & (del_input != unk)
        )
        tgt_residue = (
            (word_tgt != pad)
            & (word_tgt != bos)
            & (word_tgt != eos)
            & (word_tgt != unk)
        )
        same_inner_len = del_residue.sum(dim=1) == inner.sum(dim=1)
        replace_candidates = (
            word_del_targets.bool()
            & del_residue
            & tgt_residue
            & same_inner_len[:, None]
        )
        if self.imitation_multi_error_mask:
            word_input = tgt_tokens.clone()
            gt_inner = (
                (tgt_tokens != pad)
                & (tgt_tokens != bos)
                & (tgt_tokens != eos)
                & (tgt_tokens != unk)
            )
            word_mask = torch.zeros_like(word_input, dtype=torch.bool)
            if same_inner_len.any():
                same_rows = same_inner_len.nonzero(as_tuple=True)[0]
                w_len = min(word_input.size(1), del_input.size(1))
                err_mask = replace_candidates[same_rows, :w_len]
                has_err = err_mask.any(dim=1)
                if has_err.any():
                    err_rows = same_rows[has_err]
                    word_input[err_rows, :w_len] = torch.where(
                        err_mask[has_err],
                        torch.full_like(del_input[err_rows, :w_len], unk),
                        del_input[err_rows, :w_len],
                    )
                    word_mask[err_rows, :w_len] = err_mask[has_err]

            need_random = ~word_mask.any(dim=1) & gt_inner.any(dim=1)
            if need_random.any():
                rnd_rows = need_random.nonzero(as_tuple=True)[0]
                gt_sub = gt_inner[rnd_rows]
                sub_len = gt_sub.sum(dim=1)
                n_mask = torch.minimum(
                    torch.randint(
                        1, 4, (rnd_rows.size(0),), device=tgt_tokens.device
                    ),
                    sub_len.clamp(min=1),
                )
                noise = torch.rand(gt_sub.shape, device=tgt_tokens.device)
                order = noise.masked_fill(~gt_sub, 2.0).argsort(dim=1)
                rank = torch.empty_like(order).scatter_(
                    1,
                    order,
                    torch.arange(
                        gt_sub.size(1), device=tgt_tokens.device
                    ).expand_as(order),
                )
                rnd_mask = (rank < n_mask[:, None]) & gt_sub
                word_input[rnd_rows] = word_input[rnd_rows].masked_fill(
                    rnd_mask, unk
                )
                word_mask[rnd_rows] = rnd_mask

            replace_rows = word_mask.any(dim=1).nonzero(as_tuple=True)[0]
            if replace_rows.numel() > 0:
                word_input = word_input[replace_rows]
                word_mask = word_mask[replace_rows]
                word_tgt = tgt_tokens[replace_rows]
                word_precursors = precursors_emb[replace_rows]
                word_memory = memory[replace_rows]
                word_memory_mask = memory_key_padding_mask[replace_rows]
                word_precursor_masses = precursor_masses_raw[replace_rows]
            else:
                word_tgt = tgt_tokens
                word_precursors = precursors_emb
                word_memory = memory
                word_memory_mask = memory_key_padding_mask
                word_precursor_masses = precursor_masses_raw
        else:
            if self.training:
                replace_scores = torch.rand_like(
                    word_del_targets,
                    dtype=torch.float,
                )
            else:
                replace_scores = -torch.arange(
                    del_input.size(1),
                    device=del_input.device,
                    dtype=torch.float,
                ).unsqueeze(0).expand_as(word_del_targets)
            replace_scores = replace_scores.masked_fill(
                ~replace_candidates,
                -torch.inf,
            )
            replace_score, replace_pos = replace_scores.max(dim=1)
            replace_rows = torch.isfinite(replace_score).nonzero(as_tuple=False).flatten()

            if replace_rows.numel() > 0:
                word_input = del_input[replace_rows].clone()
                word_mask = torch.zeros_like(word_input, dtype=torch.bool)
                selected_pos = replace_pos[replace_rows]
                row_idx = torch.arange(replace_rows.size(0), device=del_input.device)
                word_tgt = word_tgt[replace_rows]
                word_input[row_idx, selected_pos] = unk
                word_mask[row_idx, selected_pos] = True
                word_precursors = precursors_emb[replace_rows]
                word_memory = memory[replace_rows]
                word_memory_mask = memory_key_padding_mask[replace_rows]
                word_precursor_masses = precursor_masses_raw[replace_rows]
            else:
                word_input = del_input
                word_mask = torch.zeros_like(del_input, dtype=torch.bool)
                word_precursors = precursors_emb
                word_memory = memory
                word_memory_mask = memory_key_padding_mask
                word_precursor_masses = precursor_masses_raw

        word_features, _ = self.extract_features(
            word_input,
            precursors_out=word_precursors,
            encoder_out=word_memory, encoder_out_mask=word_memory_mask,
            precursor_masses=word_precursor_masses,
        )
        word_out = self.output_projection(word_features)

        outputs = {
            "word": {
                "out": word_out,
                "tgt": word_tgt,
                "mask": word_mask,
                "input_tokens": word_input,
                "source_rows": replace_rows,
                "ls": self.train_label_smoothing,
            },
            "delete": {
                "out": word_del_out,
                "tgt": word_del_targets,
                "mask": del_mask,
            },
            "length": {
                "out": full_length_logits.unsqueeze(1),
                "tgt": full_length_tgt.unsqueeze(1),
                "mask": torch.ones(
                    full_B, 1, dtype=torch.bool, device=tgt_tokens.device,
                ),
                "ls": 0.0,
                "factor": self.length_loss_factor,
            },
            "align_tgt_tokens": tgt_tokens,
        }
        if self.training and self.backbone_full_mask_word_loss_factor > 0:
            full_mask_tokens = tgt_tokens.masked_fill(inner, unk)
            full_mask_features, _ = self.extract_features(
                full_mask_tokens,
                precursors_out=precursors_emb,
                encoder_out=memory,
                encoder_out_mask=memory_key_padding_mask,
                precursor_masses=precursor_masses_raw,
            )
            outputs["fullmask_word"] = {
                "out": self.output_projection(full_mask_features),
                "tgt": tgt_tokens,
                "mask": inner,
                "ls": self.train_label_smoothing,
                "factor": self.backbone_full_mask_word_loss_factor,
            }

        return outputs
