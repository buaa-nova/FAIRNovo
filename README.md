# FAIRNovo

## Overview

The PyTorch implementation of *FAIRNovo: Enhancing Spectral Support in De Novo Peptide Sequencing via Fragment-Ion-Level Alignment and Iterative Refinement*.

> *De novo* peptide sequencing reconstructs amino acid sequences directly from tandem mass spectrometry (MS/MS) spectra without a reference protein database. Accurate sequence recovery relies on supporting fragment-ion peaks, yet abundant background noise and missing cleavage peaks in experimental spectra make these sparse signals difficult to locate. FAIRNovo introduces fragment-ion-level peptide–spectrum alignment as both a training objective and guidance for iterative refinement. During training, adjacent peptide states and ion-type embeddings are aligned with observed spectral peaks (including multiply charged and neutral-loss ions) and a learnable no-peak entry. At inference, a bidirectional peptide decoder generates precursor-mass-valid initial candidates in parallel via branch-and-bound prefix search and iteratively remasks uncertain residues, ranking candidates jointly by residue correctness, learned fragment-ion support, amino-acid probability, and length probability.

## Environment

```bash
conda create -n fairnovo python=3.10 -y
conda activate fairnovo
git lfs install
git clone https://github.com/buaa-nova/FAIRNovo.git
cd FAIRNovo
pip install -r requirements.txt
```

Alternatively, create the environment directly from `environment.yml`:

```bash
conda env create -f environment.yml
conda activate fairnovo
```

## Data Preparation

Follow [NovoBench](https://github.com/jingbo02/NovoBench) for benchmark data preparation. FAIRNovo natively accepts `.parquet`, `.mgf`, `.mzML`, `.mzXML`, and indexed `.hdf5` spectrum files.

## Usage

### 1. Training

Dataset-specific Stage-1 and Stage-2 configurations are provided under `configs/novobench/` (`nine_species`, `seven_species`, and `hc_pt`).

Run the complete two-stage training pipeline with a single command:

```bash
python scripts/train_two_stage.py \
  --train $your_train_data_path \
  --valid $your_valid_data_path \
  --stage1-config configs/novobench/nine_species_stage1.yaml \
  --stage2-config configs/novobench/nine_species_stage2.yaml \
  --output-dir outputs/nine_species
```

Or run Stage 1 and Stage 2 separately:

```bash
# Stage 1: Parallel backbone + fragment-ion-level alignment
python run.py train $your_train_data_path \
  -p $your_valid_data_path \
  -c configs/novobench/nine_species_stage1.yaml \
  -o outputs/nine_species/stage1

# Stage 2: Correctness localization + iterative refinement
python run.py train $your_train_data_path \
  -p $your_valid_data_path \
  -m $your_stage1_ckpt_path \
  -c configs/novobench/nine_species_stage2.yaml \
  -o outputs/nine_species/stage2
```

### 2. De Novo Sequencing

Run *de novo* peptide sequencing to produce standard `.mztab` identifications (example using the bundled sample MGF):

```bash
CUDA_VISIBLE_DEVICES=0 python run.py sequence \
  sample_data/sample_preprocessed_spectra.mgf \
  -m checkpoints/fairnovo_nine_species.ckpt \
  -c configs/novobench/eval.yaml \
  -o outputs/predictions.mztab
```

### 3. Evaluation

Evaluate predicted `.mztab` results on an annotated `.parquet` or `.mgf` test set:

```bash
python scripts/score_novobench.py \
  --data $your_test_data_path \
  --mztab outputs/predictions.mztab \
  --out-json outputs/metrics.json \
  --out-csv outputs/predictions.csv
```

### Pretrained Models

Pretrained Stage-2 checkpoints for the three NovoBench benchmarks are stored via Git LFS under `checkpoints/` (run `git lfs pull` if needed):

- **Nine-species**: `checkpoints/fairnovo_nine_species.ckpt`
- **Seven-species**: `checkpoints/fairnovo_seven_species.ckpt`
- **HC-PT**: `checkpoints/fairnovo_hc_pt.ckpt`

## Citation

```bibtex
@software{fairnovo2026,
  title = {FAIRNovo: Enhancing Spectral Support in De Novo Peptide Sequencing via Fragment-Ion-Level Alignment and Iterative Refinement},
  url   = {https://github.com/buaa-nova/FAIRNovo},
  year  = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).

