import functools
import glob
import os
import sys
from pathlib import Path

import pyteomics.mztab
from click.testing import CliRunner

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from fairnovo import fairnovo


def test_train_and_run(
    mgf_small, mzml_small, tiny_config, tmp_path, monkeypatch
):
    monkeypatch.setattr(fairnovo, "__version__", "0.0.1")

    run = functools.partial(
        CliRunner().invoke, fairnovo.main, catch_exceptions=False
    )

    train_args = [
        "train",
        "--validation_peak_path",
        str(mgf_small),
        "--config",
        str(tiny_config),
        "--output",
        str(tmp_path / "train"),
        str(mgf_small),
    ]

    result = run(train_args)
    assert result.exit_code == 0
    ckpts = sorted(glob.glob(str(tmp_path / "*.ckpt")))
    assert len(ckpts) >= 1
    model_file = Path(ckpts[-1])

    eval_args = [
        "evaluate",
        "--model",
        str(model_file),
        "--config",
        str(tiny_config),
        "--output",
        str(tmp_path / "eval"),
        str(mgf_small),
    ]

    result = run(eval_args)
    assert result.exit_code == 0

    output_filename = tmp_path / "test.mztab"
    predict_args = [
        "sequence",
        "--model",
        str(model_file),
        "--config",
        str(tiny_config),
        "--output",
        str(output_filename),
        str(mgf_small),
        str(mzml_small),
    ]

    result = run(predict_args)
    assert result.exit_code == 0
    assert output_filename.is_file()

    mztab = pyteomics.mztab.MzTab(str(output_filename))
    for i, filename in enumerate(["small.mgf", "small.mzml"], 1):
        assert f"ms_run[{i}]-location" in mztab.metadata
        assert mztab.metadata[f"ms_run[{i}]-location"].endswith(filename)

    psms = mztab.spectrum_match_table
    refs = set(psms["spectra_ref"].tolist())
    assert "ms_run[1]:index=0" in refs
    assert "ms_run[1]:index=1" in refs
    assert "ms_run[2]:scan=17" in refs
    assert "ms_run[2]:scan=111" in refs


def test_auxilliary_cli(tmp_path, monkeypatch):
    """Test the secondary CLI commands"""
    run = functools.partial(
        CliRunner().invoke, fairnovo.main, catch_exceptions=False
    )

    monkeypatch.chdir(tmp_path)
    run("configure")
    assert Path("fairnovo.yaml").exists()

    run(["configure", "-o", "test.yaml"])
    assert Path("test.yaml").exists()

    res = run("version")
    assert "FAIRNovo:" in res.output
