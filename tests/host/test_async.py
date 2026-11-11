"""Asynchronous training (docs/superpowers/specs/2026-11-10-async-design.md): config, engine, replay, resume."""
import pytest

from host.experiments.config import RunConfig, buffer_size, load_config


def _write(tmp_path, text):
    p = tmp_path / "c.toml"
    p.write_text(text, encoding="utf-8")
    return p


def test_config_mode_and_buffer(tmp_path):
    cfg = load_config(_write(tmp_path, '[rounds]\nmode = "async"\nbuffer = 3\n'))
    assert (cfg.mode, cfg.buffer) == ("async", 3)
    assert RunConfig().mode == "sync" and RunConfig().buffer is None
    assert buffer_size(RunConfig(mode="async", min_devices=2)) == 2
    assert buffer_size(cfg) == 3
    with pytest.raises(ValueError, match="mode"):
        load_config(_write(tmp_path, '[rounds]\nmode = "both"\n'))
    for bad in ("0", "1.5", "true"):
        with pytest.raises(ValueError, match="buffer"):
            load_config(_write(tmp_path, f'[rounds]\nmode = "async"\nbuffer = {bad}\n'))
    with pytest.raises(ValueError, match="buffer"):
        load_config(_write(tmp_path, '[rounds]\nbuffer = 2\n'))  # sync mode has no buffer
