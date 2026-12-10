import logging
import os
import platform
import shutil

import numpy as np
import polars as pl
import pytest
import torch

from fairnovo import fairnovo
from fairnovo import utils
from fairnovo.data import ms_io
from fairnovo.data.datasets import AnnotatedSpectrumDataset, SpectrumDataset
from fairnovo.denovo.evaluate import aa_match_batch, aa_match_metrics
from fairnovo.denovo.mass_constrained import (
    build_search_residue_table,
    mass_constrained_beam_search,
    merge_isobaric_il,
)
from fairnovo.denovo.model import Spec2Pep
from fairnovo.depthcharge.data.hdf5 import AnnotatedSpectrumIndex, SpectrumIndex


def test_version():
    """Check that the version is not None."""
    assert fairnovo.__version__ is not None


def test_n_workers(monkeypatch):
    """Check that n_workers is correct without a GPU."""
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    cpu_fun = lambda x: ["foo"] * 31

    with monkeypatch.context() as mnk:
        mnk.setattr("psutil.Process.cpu_affinity", cpu_fun, raising=False)
        expected = 0 if platform.system() in ["Windows", "Darwin"] else 31
        assert utils.n_workers() == expected

    with monkeypatch.context() as mnk:
        mnk.delattr("psutil.Process.cpu_affinity", raising=False)
        mnk.setattr("os.cpu_count", lambda: 41)
        expected = 0 if platform.system() in ["Windows", "Darwin"] else 41
        assert utils.n_workers() == expected

    with monkeypatch.context() as mnk:
        mnk.setattr("torch.cuda.device_count", lambda: 4)
        mnk.setattr("psutil.Process.cpu_affinity", cpu_fun, raising=False)
        expected = 0 if platform.system() in ["Windows", "Darwin"] else 7
        assert utils.n_workers() == expected

    with monkeypatch.context() as mnk:
        mnk.delattr("psutil.Process.cpu_affinity", raising=False)
        mnk.delattr("os.cpu_count")
        if platform.system() not in ["Windows", "Darwin"]:
            with pytest.raises(AttributeError):
                utils.n_workers()
        else:
            assert utils.n_workers() == 0


def test_split_version():
    """Test that splitting the version number works as expected."""
    version = utils.split_version("2.0.1")
    assert version == ("2", "0", "1")

    version = utils.split_version("0.1.dev1+g39f8c53")
    assert version == ("0", "1", "")

    version = utils.split_version("3.0.1.dev10282blah")
    assert version == ("3", "0", "1")


def test_parquet_spectrum_index(tmp_path):
    """Test parsing NovoBench-style parquet spectra."""
    parquet_file = tmp_path / "small.parquet"
    pl.DataFrame(
        {
            "modified_sequence": [
                "M(+15.99)PEPTIDEK",
                "C(+57.02)PEPTIDEK",
            ],
            "precursor_mz": [500.2, 600.3],
            "charge": [2, 3],
            "mz_array": [[101.0, 202.0], [111.0, 222.0, 333.0]],
            "intensity_array": [[10.0, 20.0], [11.0, 22.0, 33.0]],
        }
    ).write_parquet(parquet_file)

    index_file = tmp_path / "small_unannotated"
    index = SpectrumIndex(index_file, parquet_file, valid_charge=[2, 3])
    assert len(index) == 2
    with index:
        mz_array, int_array, precursor_mz, precursor_charge = index[1]
        assert np.allclose(mz_array, np.asarray([111.0, 222.0, 333.0]))
        assert np.allclose(int_array, np.asarray([11.0, 22.0, 33.0]))
        assert precursor_mz == pytest.approx(600.3)
        assert precursor_charge == 3
        assert index.get_spectrum_id(1)[1] == "index=1"

    annotated_file = tmp_path / "small_annotated"
    annotated = AnnotatedSpectrumIndex(
        annotated_file,
        parquet_file,
        valid_charge=[2, 3],
    )
    assert len(annotated) == 2
    with annotated:
        assert annotated[0][-1] == "M+15.995PEPTIDEK"
        assert annotated[1][-1] == "C+57.021PEPTIDEK"


def test_mass_constrained_prefix_search():
    """Verify branch-and-bound prefix search recovers exact precursor-mass sequences."""
    model = Spec2Pep(dim_model=32, n_head=2, dim_feedforward=64, n_layers=1)
    aa2idx = model.decoder._aa2idx
    res_ids, res_masses, _ = build_search_residue_table(
        aa2idx, model.peptide_mass_calculator.masses, torch.device("cpu")
    )

    seq = ["P", "E", "P", "K"]
    L = len(seq)
    vocab = model.decoder.vocab_size
    logits = torch.full((1, L + 2, vocab), -10.0)
    for pos, aa in enumerate(seq, start=1):
        logits[0, pos, aa2idx[aa]] = 5.0

    lp_merged, _ = merge_isobaric_il(
        torch.log_softmax(logits, dim=-1), aa2idx.get("I"), aa2idx.get("L")
    )
    init_tokens = torch.full((1, L + 2), model.decoder.unk, dtype=torch.long)
    init_tokens[0, 0] = model.decoder.bos
    init_tokens[0, L + 1] = model.decoder.eos

    neutral_mass = (
        sum(model.peptide_mass_calculator.masses[a] for a in seq)
        + model.peptide_mass_calculator.h2o
    )
    charge = 2.0
    prec_mz = neutral_mass / charge + model.peptide_mass_calculator.proton

    out_toks, rows = mass_constrained_beam_search(
        init_tokens=init_tokens,
        log_probabilities=lp_merged,
        lengths=torch.tensor([L]),
        precursor_charges=torch.tensor([charge], dtype=torch.float64),
        precursor_mzs=torch.tensor([prec_mz], dtype=torch.float64),
        residue_token_ids=res_ids,
        residue_masses=res_masses,
        pad_id=model.decoder.pad,
        h2o_mass=model.peptide_mass_calculator.h2o,
        proton_mass=model.peptide_mass_calculator.proton,
        mass_tolerance_ppm=15.0,
        isotope_errors=(0, 1),
        beam_size=32,
        output_size=3,
        label_smoothing=0.01,
    )
    assert rows.numel() >= 1
    pred = [model.decoder._idx2aa[int(t)] for t in out_toks[0, 1 : 1 + L]]
    assert pred == seq


def test_eval_metrics():
    """Test peptide and amino acid-level evaluation metrics."""
    model = Spec2Pep(dim_model=32, n_head=2, dim_feedforward=64, n_layers=1)

    preds = [
        "SPEIK",
        "SPAEL",
        "SPAEKL",
        "ASPEKL",
        "SPEKL",
        "SPELQ",
        "PSEKL",
        "SPEK",
    ]
    gt = len(preds) * ["SPELK"]
    test_logger = logging.getLogger("test_eval")

    aa_matches, n_pred_aa, n_gt_aa = aa_match_batch(
        logger=test_logger,
        peptides1=preds,
        peptides2=gt,
        aa_dict=model.decoder._peptide_mass.masses,
        steps=[0] * len(preds),
        scores=[0.0] * len(preds),
        positional_scores=[[0.0]] * len(preds),
        mode="best",
    )

    assert n_pred_aa == 41
    assert n_gt_aa == 40

    aa_precision, aa_recall, pep_precision = aa_match_metrics(
        aa_matches, n_gt_aa, n_pred_aa
    )

    assert 2 / 8 == pytest.approx(pep_precision)
    assert 26 / 40 == pytest.approx(aa_recall)
    assert 26 / 41 == pytest.approx(aa_precision)


def test_spectrum_id_mgf(mgf_small, tmp_path):
    """Test that spectra from MGF files are specified by their index."""
    mgf_small2 = tmp_path / "mgf_small2.mgf"
    shutil.copy(mgf_small, mgf_small2)

    for index_func, dataset_func in [
        (SpectrumIndex, SpectrumDataset),
        (AnnotatedSpectrumIndex, AnnotatedSpectrumDataset),
    ]:
        index = index_func(
            tmp_path / "index.hdf5", [mgf_small, mgf_small2], overwrite=True
        )
        dataset = dataset_func(index)
        for i, (filename, mgf_i) in enumerate(
            [
                (mgf_small, 0),
                (mgf_small, 1),
                (mgf_small2, 0),
                (mgf_small2, 1),
            ]
        ):
            spectrum_id = str(filename), f"index={mgf_i}"
            assert dataset.get_spectrum_id(i) == spectrum_id


def test_spectrum_id_mzml(mzml_small, tmp_path):
    """Test that spectra from mzML files are specified by their scan number."""
    mzml_small2 = tmp_path / "mzml_small2.mzml"
    shutil.copy(mzml_small, mzml_small2)

    index = SpectrumIndex(
        tmp_path / "index.hdf5", [mzml_small, mzml_small2], overwrite=True
    )
    dataset = SpectrumDataset(index)
    for i, (filename, scan_nr) in enumerate(
        [
            (mzml_small, 17),
            (mzml_small, 111),
            (mzml_small2, 17),
            (mzml_small2, 111),
        ]
    ):
        spectrum_id = str(filename), f"scan={scan_nr}"
        assert dataset.get_spectrum_id(i) == spectrum_id


def test_train_val_step_functions(tmp_path):
    """Test train and validation step functions operating on batches."""
    import lightning.pytorch as pl
    from torch.utils.data import DataLoader

    model = Spec2Pep(
        dim_model=32,
        n_head=2,
        dim_feedforward=64,
        n_layers=1,
        n_beams=1,
        min_peptide_len=4,
        train_label_smoothing=0.1,
        calculate_precision=False,
    )
    spectra = torch.tensor([[[100.0, 0.5], [200.0, 0.8], [0.0, 0.0]]])
    precursors = torch.tensor([[469.25364, 2.0, 235.63410]])
    peptides = ["PEPK"]
    loader = DataLoader(
        [(spectra[0], precursors[0], peptides[0])],
        batch_size=1,
    )
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        default_root_dir=str(tmp_path),
        enable_checkpointing=False,
        logger=False,
    )
    trainer.fit(model, loader, loader)
    assert trainer.callback_metrics["valid_CELoss"] > 0


def test_run_map(mgf_small):
    out_writer = ms_io.MztabWriter("dummy.mztab")
    out_writer.set_ms_run([os.path.basename(mgf_small.name)])
    assert os.path.basename(mgf_small.name) not in out_writer._run_map
    assert os.path.abspath(mgf_small.name) in out_writer._run_map
    out_writer.set_ms_run([os.path.abspath(mgf_small.name)])
    assert os.path.basename(mgf_small.name) not in out_writer._run_map
    assert os.path.abspath(mgf_small.name) in out_writer._run_map
