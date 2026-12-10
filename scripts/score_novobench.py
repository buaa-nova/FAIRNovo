#!/usr/bin/env python3
"""Standalone NovoBench evaluation scorer for FAIRNovo .mztab predictions.

Computes amino-acid precision/recall, peptide precision, peptide PR-AUC, and
PTM precision/recall against an annotated NovoBench .parquet or .mgf test file.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import polars as pl
from pyteomics import mgf
from sklearn.metrics import auc
from spectrum_utils.utils import mass_diff

STD_AA_MASS: Dict[str, float] = {
    "G": 57.02146372057,
    "A": 71.03711378471,
    "S": 87.03202840427001,
    "P": 97.05276384885,
    "V": 99.06841391299,
    "T": 101.04767846841,
    "C": 103.00918478471,
    "L": 113.08406397713001,
    "I": 113.08406397713001,
    "J": 113.08406397713001,
    "N": 114.04292744114001,
    "D": 115.02694302383001,
    "Q": 128.05857750527997,
    "K": 128.09496301399997,
    "E": 129.04259308796998,
    "M": 131.04048491299,
    "H": 137.05891185845002,
    "F": 147.06841391298997,
    "U": 150.95363508471,
    "R": 156.10111102359997,
    "Y": 163.06332853254997,
    "W": 186.07931294985997,
    "O": 237.14772686284996,
    "M(+15.99)": 147.0354,
    "M(ox)": 147.0354,
    "Q(+.98)": 129.0426,
    "Q(Deamidation)": 129.0426,
    "N(+.98)": 115.02695,
    "N(Deamidation)": 115.02695,
    "C(+57.02)": 160.03065,
}
PTM_LIST = ["M(+15.99)", "N(+.98)", "Q(+.98)"]
_SPLIT_REGEX = re.compile(
    "|".join(map(re.escape, sorted(STD_AA_MASS.keys(), key=len, reverse=True)))
)


def normalize_truth(seq: str) -> str:
    seq = str(seq).strip()
    seq = re.sub(r"^_?\.", "", seq)
    seq = re.sub(r"\._?$", "", seq)
    for tok in ("+43.006-17.027", "+42.011", "+43.006", "-17.027"):
        seq = seq.replace(tok, "")
    seq = seq.replace("C+57.021", "C")
    seq = seq.replace("M+15.995", "M(+15.99)")
    seq = seq.replace("N+0.984", "N(+.98)")
    seq = seq.replace("Q+0.984", "Q(+.98)")
    seq = re.sub(r"C\(\+57\.0?2[0-9]*\)", "C", seq)
    seq = re.sub(r"C\(Carbamidomethyl\)", "C", seq)
    seq = re.sub(r"M\((?:ox|Oxidation|\+15\.99[0-9]*)\)", "M(+15.99)", seq)
    seq = re.sub(r"N\((?:Deamidation|\+?\.?98[0-9]*)\)", "N(+.98)", seq)
    seq = re.sub(r"Q\((?:Deamidation|\+?\.?98[0-9]*)\)", "Q(+.98)", seq)
    return seq


def normalize_pred(seq: str) -> str:
    if not seq or seq == "null":
        return ""
    s = str(seq).strip()
    for tok in ("+43.006-17.027", "+42.011", "+43.006", "-17.027"):
        s = s.replace(tok, "")
    s = s.replace("C+57.021", "C")
    s = s.replace("M+15.995", "M(+15.99)")
    s = s.replace("N+0.984", "N(+.98)")
    s = s.replace("Q+0.984", "Q(+.98)")
    return s


def split_peptide(peptide: str) -> List[str]:
    parts = [p for p in _SPLIT_REGEX.findall(peptide) if p]
    if "".join(parts) != peptide:
        raise ValueError(f"Unmatched residue tokens in peptide: {peptide!r}")
    return parts


def aa_match_prefix(
    peptide1: List[str],
    peptide2: List[str],
    aa_dict: Dict[str, float],
    ptm_list: List[str],
    cum_mass_threshold: float = 0.5,
    ind_mass_threshold: float = 0.1,
):
    n = max(len(peptide1), len(peptide2))
    aa_matches = np.zeros(n, np.bool_)
    ptm_matches_1 = np.zeros(n, np.bool_)
    ptm_matches_2 = np.zeros(n, np.bool_)
    i1, i2, cum_mass1, cum_mass2 = 0, 0, 0.0, 0.0
    while i1 < len(peptide1) and i2 < len(peptide2):
        aa_mass1 = aa_dict.get(peptide1[i1], 0.0)
        aa_mass2 = aa_dict.get(peptide2[i2], 0.0)
        if abs(mass_diff(cum_mass1 + aa_mass1, cum_mass2 + aa_mass2, True)) < cum_mass_threshold:
            idx = max(i1, i2)
            aa_matches[idx] = abs(mass_diff(aa_mass1, aa_mass2, True)) < ind_mass_threshold
            if aa_matches[idx]:
                ptm_matches_1[idx] = peptide1[i1] in ptm_list
                ptm_matches_2[idx] = peptide2[i2] in ptm_list
            i1, i2 = i1 + 1, i2 + 1
            cum_mass1 += aa_mass1
            cum_mass2 += aa_mass2
        elif cum_mass2 + aa_mass2 > cum_mass1 + aa_mass1:
            i1, cum_mass1 = i1 + 1, cum_mass1 + aa_mass1
        else:
            i2, cum_mass2 = i2 + 1, cum_mass2 + aa_mass2
    return aa_matches, ptm_matches_1, ptm_matches_2, aa_matches.all()


def aa_match(
    peptide1: List[str],
    peptide2: List[str],
    aa_dict: Dict[str, float],
    ptm_list: List[str],
    cum_mass_threshold: float = 0.5,
    ind_mass_threshold: float = 0.1,
):
    aa_matches, ptm_matches_1, ptm_matches_2, pep_match = aa_match_prefix(
        peptide1, peptide2, aa_dict, ptm_list, cum_mass_threshold, ind_mass_threshold
    )
    if pep_match:
        return aa_matches, pep_match, ptm_matches_1, ptm_matches_2
    i1, i2 = len(peptide1) - 1, len(peptide2) - 1
    i_stop = np.argwhere(~aa_matches)[0]
    cum_mass1, cum_mass2 = 0.0, 0.0
    while i1 >= i_stop and i2 >= i_stop:
        aa_mass1 = aa_dict.get(peptide1[i1], 0.0)
        aa_mass2 = aa_dict.get(peptide2[i2], 0.0)
        if abs(mass_diff(cum_mass1 + aa_mass1, cum_mass2 + aa_mass2, True)) < cum_mass_threshold:
            idx = max(i1, i2)
            aa_matches[idx] = abs(mass_diff(aa_mass1, aa_mass2, True)) < ind_mass_threshold
            if aa_matches[idx]:
                ptm_matches_1[idx] = peptide1[i1] in ptm_list
                ptm_matches_2[idx] = peptide2[i2] in ptm_list
            i1, i2 = i1 - 1, i2 - 1
            cum_mass1 += aa_mass1
            cum_mass2 += aa_mass2
        elif cum_mass2 + aa_mass2 > cum_mass1 + aa_mass1:
            i1, cum_mass1 = i1 - 1, cum_mass1 + aa_mass1
        else:
            i2, cum_mass2 = i2 - 1, cum_mass2 + aa_mass2
    return aa_matches, aa_matches.all(), ptm_matches_1, ptm_matches_2


def compute_novobench_metrics(
    truths: Iterable[str],
    preds: Iterable[str],
    scores: List[float],
) -> Tuple[Dict[str, float], List[bool]]:
    aa_matches_batch = []
    n_aa_true = n_aa_pred = n_ptm_true = n_ptm_pred = 0
    for t_str, p_str in zip(truths, preds):
        pep1 = split_peptide(t_str)
        pep2 = split_peptide(p_str) if p_str else []
        n_aa_true += len(pep1)
        n_aa_pred += len(pep2)
        n_ptm_true += sum(1 for aa in pep1 if aa in PTM_LIST)
        n_ptm_pred += sum(1 for aa in pep2 if aa in PTM_LIST)
        if not pep2:
            z = np.zeros(len(pep1), np.bool_)
            aa_matches_batch.append((z, False, z, z))
        else:
            aa_matches_batch.append(aa_match(pep1, pep2, STD_AA_MASS, PTM_LIST))

    n_aa_correct = sum(m[0].sum() for m in aa_matches_batch)
    pep_bools = [bool(m[1]) for m in aa_matches_batch]
    aa_precision = float(n_aa_correct / (n_aa_pred + 1e-8))
    aa_recall = float(n_aa_correct / (n_aa_true + 1e-8))
    pep_precision = float(sum(pep_bools) / (len(aa_matches_batch) + 1e-8))
    ptm_recall = float(sum(m[2].sum() for m in aa_matches_batch) / (n_ptm_true + 1e-8))
    ptm_precision = float(sum(m[3].sum() for m in aa_matches_batch) / (n_ptm_pred + 1e-8))

    sorted_pairs = sorted(zip(scores, pep_bools), key=lambda x: x[0], reverse=True)
    sorted_bools = [b for _, b in sorted_pairs]
    if len(sorted_bools) >= 2:
        prec_curve = np.cumsum(sorted_bools) / np.arange(1, len(sorted_bools) + 1)
        rec_curve = np.cumsum(sorted_bools) / len(sorted_bools)
        curve_auc = float(auc(rec_curve, prec_curve))
    else:
        curve_auc = 0.0

    return (
        {
            "aa_precision": aa_precision,
            "aa_recall": aa_recall,
            "pep_precision": pep_precision,
            "ptm_recall": ptm_recall,
            "ptm_precision": ptm_precision,
            "curve_auc": curve_auc,
        },
        pep_bools,
    )


def load_ground_truth(data_path: Path) -> List[str]:
    suffix = data_path.suffix.lower()
    if suffix == ".parquet":
        tbl = pl.read_parquet(data_path)
        seq_col = "modified_sequence" if "modified_sequence" in tbl.columns else "sequence"
        return [normalize_truth(s) for s in tbl[seq_col].to_list()]
    if suffix == ".mgf":
        truths = []
        with mgf.MGF(str(data_path)) as reader:
            for spec in reader:
                seq = spec["params"].get("seq") or spec["params"].get("title", "")
                truths.append(normalize_truth(seq))
        return truths
    raise ValueError(f"Unsupported ground-truth file format: {data_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Score FAIRNovo .mztab output on NovoBench.")
    ap.add_argument("--data", required=True, type=Path, help="Ground-truth .parquet or .mgf file.")
    ap.add_argument("--mztab", required=True, type=Path, help="Predicted .mztab file.")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional output JSON path.")
    ap.add_argument("--out-csv", type=Path, default=None, help="Optional output CSV path.")
    args = ap.parse_args()

    truths = load_ground_truth(args.data)
    n_spectra = len(truths)

    best_pred: dict[int, tuple[float, str]] = {}
    psm_rows = 0
    header: list[str] | None = None
    seq_i = score_i = ref_i = -1
    with args.mztab.open() as fp:
        for line in fp:
            if line.startswith("PSH\t"):
                header = line.rstrip("\n").split("\t")
                seq_i = header.index("sequence")
                score_i = header.index("search_engine_score[1]")
                ref_i = header.index("spectra_ref")
            elif line.startswith("PSM\t") and header is not None:
                psm_rows += 1
                parts = line.rstrip("\n").split("\t")
                m = re.search(r"index=(\d+)", parts[ref_i])
                if not m:
                    continue
                idx = int(m.group(1))
                raw_score = parts[score_i]
                score = (
                    float(raw_score)
                    if raw_score not in ("", "null", "nan", "NaN")
                    else -np.inf
                )
                pred_seq = normalize_pred(parts[seq_i])
                prev = best_pred.get(idx)
                if prev is None or score > prev[0]:
                    best_pred[idx] = (score, pred_seq)

    preds, scores = [], []
    for i in range(n_spectra):
        if i in best_pred:
            sc, pr = best_pred[i]
            preds.append(pr)
            scores.append(sc)
        else:
            preds.append("")
            scores.append(-np.inf)

    metrics, pep_matches = compute_novobench_metrics(truths, preds, scores)
    summary = {
        **metrics,
        "truth_rows": n_spectra,
        "psm_rows": psm_rows,
        "unique_predicted_spectra": len(best_pred),
        "missing_spectra": n_spectra - len(best_pred),
    }

    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "peptides_true": truths,
                "peptides_pred": preds,
                "peptides_score": scores,
                "pep_matches": pep_matches,
            }
        ).to_csv(args.out_csv, index=False)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
