#!/usr/bin/env python3
"""Two-stage training wrapper for FAIRNovo (Stage 1 Backbone + Alignment -> Stage 2 Iterative Refinement)."""

from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
import sys
from pathlib import Path

import torch
import yaml


def select_best_checkpoint(ckpt_dir: Path) -> Path:
    cands = sorted(glob.glob(str(ckpt_dir / "best-precision-*.ckpt")))
    if not cands:
        cands = sorted(glob.glob(str(ckpt_dir / "*.ckpt")))
    if not cands:
        raise FileNotFoundError(f"No checkpoints found in {ckpt_dir}")

    best_scores: dict[str, float] = {}
    for path_str in cands:
        ck = torch.load(path_str, map_location="cpu", weights_only=False)
        for cb_key, cb_state in ck.get("callbacks", {}).items():
            if "Peptide precision" in str(cb_key) and isinstance(cb_state, dict):
                for k_path, score in cb_state.get("best_k_models", {}).items():
                    val = float(score.item() if hasattr(score, "item") else score)
                    bn = os.path.basename(k_path)
                    best_scores[bn] = max(best_scores.get(bn, -1.0), val)

    scored = []
    for path_str in cands:
        bn = os.path.basename(path_str)
        sc = best_scores.get(bn, -1.0)
        m_step = re.search(r"step=(\d+)", bn)
        step = int(m_step.group(1)) if m_step else 0
        scored.append((sc, step, Path(path_str)))

    scored.sort(reverse=True)
    return scored[0][2]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run FAIRNovo two-stage training (Stage 1 -> Stage 2)."
    )
    parser.add_argument(
        "--train",
        required=True,
        nargs="+",
        help="Training spectrum file(s) (.mgf, .parquet, or .hdf5).",
    )
    parser.add_argument(
        "--valid",
        required=True,
        nargs="+",
        help="Validation spectrum file(s) (.mgf, .parquet, or .hdf5).",
    )
    parser.add_argument(
        "--stage1-config",
        required=True,
        type=Path,
        help="Stage-1 YAML config (e.g., configs/novobench/nine_species_stage1.yaml).",
    )
    parser.add_argument(
        "--stage2-config",
        required=True,
        type=Path,
        help="Stage-2 YAML config (e.g., configs/novobench/nine_species_stage2.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        default=Path("outputs/train_run"),
        type=Path,
        help="Directory for logs and generated configs.",
    )
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    s1_ckpt_dir = out_dir / "stage1_checkpoints"
    s2_ckpt_dir = out_dir / "stage2_checkpoints"
    cfg_dir = out_dir / "configs"
    for d in (s1_ckpt_dir, s2_ckpt_dir, cfg_dir):
        d.mkdir(parents=True, exist_ok=True)

    s1_cfg = yaml.safe_load(args.stage1_config.read_text())
    s1_cfg["model_save_folder_path"] = str(s1_ckpt_dir)
    s1_cfg_path = cfg_dir / "stage1.yaml"
    s1_cfg_path.write_text(yaml.safe_dump(s1_cfg, sort_keys=False))

    s2_cfg = yaml.safe_load(args.stage2_config.read_text())
    s2_cfg["model_save_folder_path"] = str(s2_ckpt_dir)
    s2_cfg_path = cfg_dir / "stage2.yaml"
    s2_cfg_path.write_text(yaml.safe_dump(s2_cfg, sort_keys=False))

    val_flags = []
    for vp in args.valid:
        val_flags.extend(["-p", vp])

    repo_root = Path(__file__).resolve().parent.parent
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")

    cmd_s1 = [
        sys.executable,
        str(repo_root / "run.py"),
        "train",
        *args.train,
        *val_flags,
        "-c",
        str(s1_cfg_path),
        "-o",
        str(out_dir / "stage1"),
    ]
    print("[Stage 1] Running:", " ".join(cmd_s1), flush=True)
    subprocess.run(cmd_s1, check=True, env=env)

    best_s1 = select_best_checkpoint(s1_ckpt_dir)
    print(f"[Stage 1] Selected checkpoint: {best_s1}", flush=True)

    cmd_s2 = [
        sys.executable,
        str(repo_root / "run.py"),
        "train",
        *args.train,
        *val_flags,
        "-m",
        str(best_s1),
        "-c",
        str(s2_cfg_path),
        "-o",
        str(out_dir / "stage2"),
    ]
    print("[Stage 2] Running:", " ".join(cmd_s2), flush=True)
    subprocess.run(cmd_s2, check=True, env=env)

    best_s2 = select_best_checkpoint(s2_ckpt_dir)
    print(f"[Stage 2] Final selected checkpoint: {best_s2}", flush=True)


if __name__ == "__main__":
    main()
