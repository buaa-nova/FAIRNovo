"""Batched precursor-mass-constrained search utilities."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Set, Tuple

import torch

ISOTOPE_MASS = 1.00335


def build_search_residue_table(
    aa2idx: Dict[str, int],
    masses: Dict[str, float],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, Set[int]]:
    res_ids, res_masses, nterm_ids = [], [], set()
    for aa, tid in sorted(aa2idx.items(), key=lambda x: x[1]):
        if aa not in masses:
            continue
        if aa.startswith(("+", "-")):
            nterm_ids.add(int(tid))
        elif aa != "L":
            res_ids.append(int(tid))
            res_masses.append(float(masses[aa]))
    return (
        torch.tensor(res_ids, device=device, dtype=torch.long),
        torch.tensor(res_masses, device=device, dtype=torch.float64),
        nterm_ids,
    )


def merge_isobaric_il(
    log_probs: torch.Tensor,
    i_id: Optional[int],
    l_id: Optional[int],
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    if i_id is None or l_id is None:
        return log_probs, None
    merged = torch.logaddexp(log_probs[..., i_id], log_probs[..., l_id])
    prefer_l = log_probs[..., l_id] > log_probs[..., i_id]
    out = log_probs.clone()
    out[..., i_id] = merged
    out[..., l_id] = -torch.inf
    return out, prefer_l


def mass_constrained_beam_search(
    init_tokens: torch.Tensor,
    log_probabilities: torch.Tensor,
    lengths: torch.Tensor,
    precursor_charges: torch.Tensor,
    precursor_mzs: torch.Tensor,
    residue_token_ids: torch.Tensor,
    residue_masses: torch.Tensor,
    *,
    beam_size: int,
    output_size: int,
    h2o_mass: float,
    proton_mass: float,
    pad_id: int,
    isotope_errors: Sequence[int] = (0, 1),
    mass_tolerance_ppm: float = 5.0,
    label_smoothing: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if beam_size <= 0 or output_size <= 0:
        raise ValueError("beam_size and output_size must be positive")
    if init_tokens.size(0) == 0:
        return init_tokens.new_empty((0, init_tokens.size(1))), lengths.new_empty((0,))

    device = init_tokens.device
    min_lp = (
        math.log(
            2.0 * float(label_smoothing) / max(1, log_probabilities.size(-1))
        )
        if label_smoothing > 0.0
        else None
    )
    isotope = torch.tensor(list(isotope_errors), device=device, dtype=torch.float64)
    count = lengths.size(0)
    n_res = residue_token_ids.numel()
    width = int(lengths.max().item())
    charges = precursor_charges.double().clamp_min(1.0)
    mzs = precursor_mzs.double()

    target = (
        (mzs[:, None] - float(proton_mass)) * charges[:, None]
        - float(h2o_mass)
        - isotope[None, :] * ISOTOPE_MASS
    )
    tolerance = (mzs * charges * (float(mass_tolerance_ppm) * 1e-6)).clamp_min(1e-6)
    lightest = residue_masses.min()
    heaviest = residue_masses.max()

    scores = torch.full(
        (count, beam_size), -torch.inf, device=device, dtype=torch.float64
    )
    scores[:, 0] = 0.0
    mass = torch.zeros((count, beam_size), device=device, dtype=torch.float64)
    paths = residue_token_ids.new_full((count, beam_size, width), pad_id)
    alive = torch.ones(count, dtype=torch.bool, device=device)

    for position in range(width):
        active = alive & lengths.gt(position)
        slot_lp = log_probabilities[:, 1 + position][:, residue_token_ids].double()
        if min_lp is not None:
            slot_lp = slot_lp.masked_fill(slot_lp < min_lp, -torch.inf)
        combined = scores[:, :, None] + slot_lp[:, None, :]
        combined_mass = mass[:, :, None] + residue_masses[None, None, :]

        remaining = (lengths - position - 1).double()
        lowest = (remaining * lightest - tolerance)[:, None, None, None]
        highest = (remaining * heaviest + tolerance)[:, None, None, None]
        missing = target[:, :, None, None] - combined_mass[:, None]
        valid = (
            ((missing >= lowest) & (missing <= highest)).any(dim=1)
            & combined.isfinite()
            & active[:, None, None]
        )

        flat_scores = combined.masked_fill(~valid, -torch.inf).reshape(count, -1)
        k_keep = min(beam_size, flat_scores.size(1))
        kept, order = torch.topk(
            flat_scores, k=k_keep, dim=1, largest=True, sorted=True
        )
        if k_keep < beam_size:
            pad_cols = beam_size - k_keep
            kept = torch.cat(
                [kept, kept.new_full((count, pad_cols), -torch.inf)], dim=1
            )
            order = torch.cat([order, order.new_zeros((count, pad_cols))], dim=1)

        survive = active & kept.isfinite().any(dim=1)
        alive &= survive | ~active
        parent_beam = order.div(n_res, rounding_mode="floor")
        extended = paths.gather(
            1, parent_beam[:, :, None].expand(-1, -1, width)
        ).clone()
        extended[:, :, position] = residue_token_ids[order.remainder(n_res)]

        scores = torch.where(survive[:, None], kept, scores)
        mass = torch.where(
            survive[:, None],
            combined_mass.reshape(count, -1).gather(1, order),
            mass,
        )
        paths = torch.where(survive[:, None, None], extended, paths)

    err_da = (mass[:, :, None] - target[:, None, :]).abs()
    iso_ok = err_da.lt(tolerance[:, None, None])
    complete = alive[:, None] & scores.isfinite() & iso_ok.any(dim=2)
    final = scores.masked_fill(~complete, -torch.inf)

    k_out = min(output_size, final.size(1))
    selected, order = torch.topk(final, k=k_out, dim=1, largest=True, sorted=True)
    rows, ranks = selected.isfinite().nonzero(as_tuple=True)
    tokens = init_tokens[rows].clone()
    slots = torch.arange(width, device=device)[None, :] < lengths[rows, None]
    tokens[:, 1 : 1 + width] = torch.where(
        slots, paths[rows, order[rows, ranks]], tokens[:, 1 : 1 + width]
    )
    return tokens, rows
