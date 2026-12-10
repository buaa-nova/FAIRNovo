# FAIRNovo

**FAIRNovo: Enhancing Spectral Support in De Novo Peptide Sequencing via Fragment-Ion-Level Alignment and Iterative Refinement**

FAIRNovo is a deep learning framework for *de novo* peptide sequencing from tandem mass spectrometry (MS/MS) spectra without a reference protein database. It introduces **fragment-ion-level peptide–spectrum alignment** as both an explicit representation-level training objective and an inference-time scoring signal, paired with a bidirectional peptide decoder and precursor-mass-constrained iterative refinement.

---

## Overview of FAIRNovo

1. **Spectrum and Peptide Representation**: A Transformer spectrum encoder maps observed MS/MS peaks $(m/z, I)$ to contextualized peak states, while a non-causal bidirectional Transformer peptide decoder encodes masked or partially filled peptide sequences conditioned on precursor mass and charge.
2. **Fragment-Ion-Level Alignment**: Adjacent peptide hidden states form cleavage representations projected with ion-type embeddings ($\mathrm{b}^+, \mathrm{y}^+, \mathrm{b}^{2+}, \mathrm{y}^{2+}$ and $\mathrm{-H_2O}/\mathrm{-NH_3}$ neutral-loss ions) and matched against projected peak states (augmented with a learnable no-peak entry) to supervise fine-grained correspondences between theoretical fragment ions and observed spectral peaks.
3. **Inference by Iterative Refinement**: At inference, FAIRNovo predicts candidate lengths, generates precursor-mass-valid initial peptide candidates in parallel via branch-and-bound prefix search, and iteratively remasks low-confidence residues ($s_i < \tau_{\mathrm{keep}}$) to propose mass-valid replacements ranked jointly by residue correctness, learned fragment-ion support, amino-acid probability, and length probability.

---

## Requirements

```text
python == 3.10
torch >= 2.1.0
lightning >= 2.0.0
numpy == 1.26.4
numba >= 0.58.0
pandas >= 2.0.0
polars >= 1.0.0
pyarrow >= 15.0.0
scikit-learn >= 1.3.0
scipy >= 1.10.0
spectrum-utils >= 0.4.2
pyteomics >= 4.6.0
h5py >= 3.10.0
hdf5plugin >= 4.0.0
einops >= 0.7.0
PyYAML >= 6.0
click >= 8.1.0
rich-click >= 1.6.1
tensorboard >= 2.14.0
tqdm >= 4.65.0
```

---

## Installation

You can set up the environment via **Conda** or **pip**.

### 1. Create and activate the Conda environment

**Option A — Using `environment.yml`:**
```bash
conda env create -f environment.yml
conda activate fairnovo
```

**Option B — Manual Conda + pip installation:**
```bash
conda create -n fairnovo python=3.10 -y
conda activate fairnovo
pip install -r requirements.txt
```

### 2. (Optional) Install the `fairnovo` CLI command

You can run FAIRNovo directly via `python run.py ...` without installation, or install the `fairnovo` command-line entry point into your environment:

```bash
pip install -e .
```

Verify your setup:
```bash
python run.py version
```

---

## Pretrained Model Checkpoints

Pretrained Stage-2 checkpoints for the three official [NovoBench](https://github.com/BEAM-Labs/NovoBench) benchmarks are tracked via Git LFS in `checkpoints/`:

| Benchmark | Resolution | Checkpoint Path | AA Prec. | AA Recall | Peptide Prec. | Peptide AUC | PTM Prec. | PTM Recall |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nine-species** | High ($0.02\text{ Da}$) | `checkpoints/fairnovo_nine_species.ckpt` | 0.786 | 0.780 | 0.576 | 0.539 | 0.769 | 0.649 |
| **Seven-species** | Low ($0.50\text{ Da}$) | `checkpoints/fairnovo_seven_species.ckpt` | 0.543 | 0.532 | 0.306 | 0.258 | 0.574 | 0.488 |
| **HC-PT** | High ($0.02\text{ Da}$) | `checkpoints/fairnovo_hc_pt.ckpt` | 0.669 | 0.659 | 0.482 | 0.446 | 0.718 | 0.778 |

> **Note:** Model weights in `checkpoints/` are stored using Git LFS. Run `git lfs install && git lfs pull` after cloning to materialize the `.ckpt` files locally.

---

## Quick Start

### Input & Output Formats

- **Supported Spectrum Inputs**: `.mgf`, `.mzML`, `.mzXML`, `.parquet` (NovoBench format), or indexed `.hdf5`.
- **Model Checkpoint (`-m / --model`)**: Path to a trained `.ckpt` file.
- **Configuration (`-c / --config`)**: YAML configuration file (`configs/novobench/eval.yaml` provides the standard $T=5, K=5, M=5$, $15\text{ ppm}$ evaluation setup).
- **Output (`-o / --output`)**: Standard HUPO-PSI `.mztab` identification file containing predicted peptide sequences, precursor $m/z$, confidence scores, and per-residue scores.

### 1. De Novo Peptide Sequencing (Inference)

Run *de novo* sequencing on the included sample MGF file (or your own unlabeled spectra):

```bash
CUDA_VISIBLE_DEVICES=0 python run.py sequence \
  sample_data/sample_preprocessed_spectra.mgf \
  -m checkpoints/fairnovo_nine_species.ckpt \
  -c configs/novobench/eval.yaml \
  -o outputs/sample_predictions.mztab
```

Or using the installed `fairnovo` CLI directly:

```bash
CUDA_VISIBLE_DEVICES=0 fairnovo sequence \
  sample_data/sample_preprocessed_spectra.mgf \
  -m checkpoints/fairnovo_nine_species.ckpt \
  -c configs/novobench/eval.yaml \
  -o outputs/sample_predictions.mztab
```

### 2. Benchmark Evaluation on Annotated Spectra

To sequence an annotated NovoBench test split (`.parquet` or `.mgf`) and compute official amino-acid, peptide, PR-AUC, and PTM metrics:

```bash
# Step 1: Generate .mztab predictions
CUDA_VISIBLE_DEVICES=0 python run.py sequence \
  /path/to/nine_species_test.parquet \
  -m checkpoints/fairnovo_nine_species.ckpt \
  -c configs/novobench/eval.yaml \
  -o outputs/nine_species_test.mztab

# Step 2: Compute NovoBench metrics (AA, Peptide, AUC, PTM)
python scripts/score_novobench.py \
  --data /path/to/nine_species_test.parquet \
  --mztab outputs/nine_species_test.mztab \
  --out-json outputs/nine_species_metrics.json \
  --out-csv outputs/nine_species_predictions.csv
```

You can also run built-in annotated evaluation directly:

```bash
CUDA_VISIBLE_DEVICES=0 python run.py evaluate \
  sample_data/sample_preprocessed_spectra.mgf \
  -m checkpoints/fairnovo_nine_species.ckpt \
  -c configs/novobench/eval.yaml \
  -o outputs/sample_eval
```

---

## Two-Stage Training

FAIRNovo is trained in two stages:
- **Stage 1 (Parallel Backbone & Fragment-Ion Alignment)**: Trains masked amino-acid prediction, full-mask parallel generation, length prediction, and fragment-ion-level peptide–spectrum alignment.
- **Stage 2 (Correctness Localization & Iterative Refinement)**: Initializes from the best Stage-1 checkpoint and jointly trains focal residue-correctness prediction and multi-position masked refinement on precursor-mass-valid drafts alongside alignment supervision.

Dataset-specific configurations are provided in `configs/novobench/`:
- Nine-species: `nine_species_stage1.yaml`, `nine_species_stage2.yaml`
- Seven-species: `seven_species_stage1.yaml`, `seven_species_stage2.yaml`
- HC-PT: `hc_pt_stage1.yaml`, `hc_pt_stage2.yaml`

### Option A: One-Command Two-Stage Training

```bash
python scripts/train_two_stage.py \
  --train /path/to/train.parquet \
  --valid /path/to/valid.parquet \
  --stage1-config configs/novobench/nine_species_stage1.yaml \
  --stage2-config configs/novobench/nine_species_stage2.yaml \
  --output-dir outputs/nine_species_run
```

### Option B: Step-by-Step Stage 1 and Stage 2 Commands

```bash
# Stage 1: Parallel backbone + fragment-ion-level alignment
python run.py train \
  /path/to/train.parquet \
  -p /path/to/valid.parquet \
  -c configs/novobench/nine_species_stage1.yaml \
  -o outputs/nine_species/stage1_train

# Stage 2: Correctness localization + mass-constrained iterative refinement
python run.py train \
  /path/to/train.parquet \
  -p /path/to/valid.parquet \
  -m outputs/novobench/nine_species/stage1/best-precision-epoch=XX-step=YYYY.ckpt \
  -c configs/novobench/nine_species_stage2.yaml \
  -o outputs/nine_species/stage2_train
```

---

## Key Configuration Parameters

Generate a customizable default YAML configuration at any time via `python run.py configure -o custom.yaml`:

| Parameter | Default | Description |
| :--- | :---: | :--- |
| `precursor_mass_tol` | `15` | Precursor mass tolerance in ppm |
| `isotope_error_range` | `[0, 1]` | Allowed $^{13}\mathrm{C}$ isotope offsets |
| `phase1_top_lengths` | `5` | Number of candidate lengths $M$ selected from the length head |
| `n_beams` / `phase1_word_beam_size` | `5` | Candidate pool size $K$ retained per length and refinement step |
| `max_decoder_iters` | `5` | Maximum iterative refinement steps $T$ ($T=0$ for one-shot inference) |
| `ms2_resolution` | `high` / `low` | Fragment matching tolerance preset (`high`: $\tau=0.02\text{ Da}$; `low`: $\tau=0.50\text{ Da}$) |
| `fragment_align_eval_beta` | `0.25` | Weight $\beta_{\mathrm{align}}$ of learned fragment-ion support in candidate scoring |
| `mass_aa_weight` | `0.75` | Weight $\beta_{\mathrm{AA}}$ of mean amino-acid log-probability in candidate scoring |
| `mass_len_weight` | `0.05` | Weight $\beta_{\mathrm{len}}$ of predicted length log-probability in candidate scoring |

---

## Repository Structure

```text
FAIRNovo/
├── checkpoints/                 # Pretrained Stage-2 checkpoints (Git LFS)
├── configs/
│   └── novobench/               # Stage-1, Stage-2, and evaluation YAML configs
├── fairnovo/
│   ├── data/                    # Spectrum datasets and mzTab writer
│   ├── denovo/                  # Spec2Pep model, alignment, prefix search & runner
│   ├── depthcharge/             # Encoders, bidirectional Transformer & MS parsers
│   ├── config.py                # YAML configuration loader and validator
│   ├── config.yaml              # Default configuration template
│   └── fairnovo.py              # CLI entry point (sequence, evaluate, train, configure)
├── sample_data/                 # Example annotated MGF spectra for quick testing
├── scripts/
│   ├── score_novobench.py       # Standalone NovoBench metric evaluation script
│   └── train_two_stage.py       # Automated Stage-1 -> Stage-2 training pipeline
├── tests/                       # Unit and integration test suite
├── environment.yml              # Conda environment specification
├── pyproject.toml               # Python package metadata and CLI script definition
├── requirements.txt             # Python package dependencies
└── run.py                       # One-click CLI launcher
```

---

## License

This project is released under the [MIT License](LICENSE).
