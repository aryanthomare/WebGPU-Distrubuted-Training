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


# ---- Task 2: weight groups ----
from host.coordinator.engine import build_run  # noqa: E402
from host.coordinator.groups import groups  # noqa: E402


def test_groups_of_baby_gpt():
    w = build_run(load_config(CONFIGS / "nanogpt-baby-lan.toml")).weights
    size = lambda names: sum(w[n].numel() for n in names)  # noqa: E731
    assert [size(g) for g in groups(w, 2)] == [402_048, 402_048]
    assert [size(g) for g in groups(w, 4)] == [221_568, 188_544, 180_608, 213_376]
    assert sorted(n for g in groups(w, 4) for n in g) == sorted(w)  # each tensor in exactly one group
    assert groups(w, 4) == groups(w, 4) and groups(w, 1) == [list(w)]
    with pytest.raises(ValueError, match="28"):
        groups(w, 28)
    with pytest.raises(ValueError, match="0"):
        groups(w, 0)
