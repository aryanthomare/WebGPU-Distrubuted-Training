"""Streaming DiLoCo, stage 1 (docs/superpowers/specs/2026-11-17-streaming-diloco-design.md): config, groups,
simulated devices, the engine."""
from pathlib import Path

import pytest

from host.experiments.config import RunConfig, load_config, streaming_settings

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def _write(tmp_path, text):
    p = tmp_path / "c.toml"
    p.write_text(text, encoding="utf-8")
    return p


# ---- Task 1: config ----
def test_streaming_config(tmp_path):
    cfg = load_config(_write(tmp_path, '[rounds]\nmode = "streaming"\nfragments = 4\nmerge_alpha = 0\n'))
    assert (cfg.mode, cfg.fragments, cfg.merge_alpha) == ("streaming", 4, 0)
    assert streaming_settings(cfg) == (4, 0.0)
    assert streaming_settings(RunConfig(mode="streaming")) == (2, 0.5)


@pytest.mark.parametrize("text, match", [
    ('[rounds]\nfragments = 2', "fragments applies to"),            # sync
    ('[rounds]\nmerge_alpha = 0.5', "merge_alpha applies to"),
    ('[rounds]\nmode = "streaming"\nfragments = 0', "fragments must be"),
    ('[rounds]\nmode = "streaming"\nfragments = 1.5', "fragments must be"),
    ('[rounds]\nmode = "streaming"\nmerge_alpha = 1', "merge_alpha must be"),
    ('[rounds]\nmode = "streaming"\nmerge_alpha = -0.1', "merge_alpha must be"),
    ('[rounds]\nmode = "streaming"\nmerge_alpha = true', "merge_alpha must be"),
    ('[rounds]\nmode = "streaming"\nverify_every = 2', "verify_every needs"),
    ('[rounds]\nmode = "streaming"\nquick_checks = true', "quick_checks needs"),
    ('[rounds]\nmode = "streaming"\nbuffer = 2', "buffer applies to"),
    ('[train]\nlr_schedule = "cosine"\n[rounds]\nmode = "streaming"', 'needs mode = "sync"'),
])
def test_streaming_config_errors(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        load_config(_write(tmp_path, text + "\n"))
