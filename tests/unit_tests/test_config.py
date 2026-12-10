"""Test configuration loading"""

import pytest
import yaml

from fairnovo.config import Config


def test_default():
    """Test that loading the default works"""
    config = Config()
    assert config.random_seed == 454
    assert config["random_seed"] == 454
    assert config.accelerator == "auto"
    assert config.file == "default"


def test_override(tmp_path, tiny_config):
    # Omitted config options fall back to defaults.
    filename = str(tmp_path / "config_missing.yml")
    with open(tiny_config, "r") as f_in, open(filename, "w") as f_out:
        cfg = yaml.safe_load(f_in)
        del cfg["random_seed"]
        yaml.safe_dump(cfg, f_out)

    loaded = Config(filename)
    assert loaded.random_seed == 454

    # Invalid/unknown config option raises KeyError.
    filename = str(tmp_path / "config_invalid.yml")
    with open(tiny_config, "r") as f_in, open(filename, "w") as f_out:
        cfg = yaml.safe_load(f_in)
        cfg["random_seed_"] = 354
        yaml.safe_dump(cfg, f_out)

    with pytest.raises(KeyError):
        Config(filename)


def test_deprecated(tmp_path, tiny_config):
    filename = str(tmp_path / "config_deprecated.yml")
    with open(tiny_config, "r") as f_in, open(filename, "w") as f_out:
        cfg = yaml.safe_load(f_in)
        # Insert deprecated config option.
        cfg["max_iters"] = 1
        yaml.safe_dump(cfg, f_out)

    with pytest.warns(DeprecationWarning):
        Config(filename)
