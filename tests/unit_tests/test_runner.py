"""Unit tests specifically for the model_runner module."""

import pytest
import torch

from fairnovo.config import Config
from fairnovo.denovo.model_runner import ModelRunner


def test_initialize_model(tmp_path, mgf_small):
    """Test initializing a new or existing model."""
    config = Config()
    config.accelerator = "cpu"
    config.devices = 1
    config.n_workers = 0
    config.dim_model = 64
    config.n_head = 2
    config.dim_feedforward = 64
    config.n_layers = 1
    config.model_save_folder_path = str(tmp_path)
    # No model filename given, so train from scratch.
    ModelRunner(config=config).initialize_model(train=True)

    # No model filename given during inference = error.
    with pytest.raises(ValueError):
        ModelRunner(config=config).initialize_model(train=False)

    # Non-existing model filename given during inference = error.
    with pytest.raises(FileNotFoundError):
        runner = ModelRunner(config=config, model_filename="blah")
        runner.initialize_model(train=False)

    # Train a quick model.
    config.max_epochs = 1
    ckpt = tmp_path / "existing.ckpt"
    with ModelRunner(config=config) as runner:
        runner.train([mgf_small], [mgf_small])
        runner.trainer.save_checkpoint(ckpt)

    # Resume training from previous model.
    runner = ModelRunner(config=config, model_filename=str(ckpt))
    runner.initialize_model(train=True)

    # Inference with previous model.
    runner = ModelRunner(config=config, model_filename=str(ckpt))
    runner.initialize_model(train=False)

    # Empty weights file should raise EOFError.
    weights = tmp_path / "blah"
    weights.touch()
    with pytest.raises(EOFError):
        runner = ModelRunner(config=config, model_filename=str(weights))
        runner.initialize_model(train=False)


def test_save_and_load_weights(tmp_path, mgf_small, tiny_config):
    """Test saving and loading weights"""
    config = Config(tiny_config)
    config.max_epochs = 1
    config.n_layers = 1
    ckpt = tmp_path / "test.ckpt"

    with ModelRunner(config=config) as runner:
        runner.train([mgf_small], [mgf_small])
        runner.trainer.save_checkpoint(ckpt)

    # Architecture parameters come from checkpoint; inference options come from config:
    other_config = Config(tiny_config)
    other_config.n_layers = 50
    other_config.n_beams = 12
    other_config.cosine_schedule_period_iters = 2
    with pytest.warns(UserWarning):
        runner = ModelRunner(config=other_config, model_filename=str(ckpt))
        runner.initialize_model(train=False)

    obs_layers = runner.model.encoder.transformer_encoder.num_layers
    assert obs_layers == 1
    assert runner.model.n_beams == 12
    assert runner.model.cosine_schedule_period_iters == 2

    # Try without hyper_parameters in ckpt:
    ckpt_data = torch.load(ckpt, weights_only=False)
    del ckpt_data["hyper_parameters"]
    torch.save(ckpt_data, ckpt)

    # Mismatched arch without hyper_parameters fails:
    with ModelRunner(other_config, model_filename=str(ckpt)) as runner:
        with pytest.raises(RuntimeError):
            runner.evaluate([mgf_small])

    # Matching arch works:
    with ModelRunner(config=config, model_filename=str(ckpt)) as runner:
        runner.evaluate([mgf_small])


def test_save_and_load_weights_deprecated(tmp_path, mgf_small, tiny_config):
    """Test saving and loading weights with deprecated config options."""
    config = Config(tiny_config)
    config.max_epochs = 1
    config.cosine_schedule_period_iters = 5
    config.force_load_from_checkpoint = True
    ckpt = tmp_path / "test.ckpt"

    with ModelRunner(config=config) as runner:
        runner.train([mgf_small], [mgf_small])
        runner.trainer.save_checkpoint(ckpt)

    ckpt_data = torch.load(ckpt, weights_only=False)
    ckpt_data["hyper_parameters"]["max_iters"] = 5
    del ckpt_data["hyper_parameters"]["cosine_schedule_period_iters"]
    torch.save(ckpt_data, str(ckpt))

    with ModelRunner(config=config, model_filename=str(ckpt)) as runner:
        with pytest.warns(DeprecationWarning):
            runner.initialize_model(train=False)
        assert runner.model.cosine_schedule_period_iters == 5


def test_calculate_precision(tmp_path, mgf_small, tiny_config):
    """Test checkpoint monitoring with and without calculate_precision."""
    config = Config(tiny_config)
    config.n_layers = 1
    config.max_epochs = 1
    config.calculate_precision = False

    runner = ModelRunner(config=config)
    assert len(runner.callbacks) == 1
    assert runner.callbacks[0].monitor == "valid_CELoss"
    with runner:
        runner.train([mgf_small], [mgf_small])

    config.calculate_precision = True
    runner = ModelRunner(config=config)
    assert runner.callbacks[0].monitor == "Peptide precision at coverage=1"
    with runner:
        runner.train([mgf_small], [mgf_small])
