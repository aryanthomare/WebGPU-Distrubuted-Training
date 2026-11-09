"""Run configs (TOML). Unknown keys are refused so a typo can't silently fall back to a default."""
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class RunConfig:
    name: str = "run"
    seed: int = 0
    model: str = "spiral"
    test_fraction: float = 0.2
    batch_size: int = 8
    lr: float = 0.1
    strategy: str = "fedavg"
    server_optimizer: str = ""  # fedopt only: sgd, momentum, adam, yogi; unset server_* keys take its defaults
    server_lr: float | None = None
    server_momentum: float | None = None
    server_beta1: float | None = None
    server_beta2: float | None = None
    server_tau: float | None = None
    target_seconds: float = 2.0
    deadline_factor: float = 3.0
    min_devices: int = 2
    max_rounds: int = 200
    target_accuracy: float = 0.0  # 0 = off
    checkpoint_every: int = 10
    timing_override: bool = False  # deterministic mode: size chunks from fixed_s/per_sample_s, not measurements
    fixed_s: float = 0.05
    per_sample_s: float = 0.001
    port: int = 8443  # HTTPS port of the host server (build step 3b)
    verify_every: int = 10  # full M3 check of one device every K rounds; 0 = off (build step 5b)
    verify_tolerance: float = 1e-4  # max |gpu - ref| / (1 + |ref|)


# TOML layout: top-level keys plus these sections, flattened into RunConfig fields
SECTIONS = {
    "data": {"test_fraction"},
    "train": {"batch_size", "lr", "strategy", "server_optimizer", "server_lr", "server_momentum", "server_beta1",
              "server_beta2", "server_tau"},
    "rounds": {"target_seconds", "deadline_factor", "min_devices", "max_rounds", "target_accuracy", "checkpoint_every",
               "verify_every", "verify_tolerance"},
    "timing_override": {"enabled", "fixed_s", "per_sample_s"},
    "server": {"port"},
}
TOP = {"name", "seed", "model"}


def load_config(path: Path) -> RunConfig:
    from host.coordinator.strategy import make_strategy
    from host.models import MODELS

    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    values = {}
    for key, value in raw.items():
        if key in TOP:
            values[key] = value
        elif key in SECTIONS and isinstance(value, dict):
            for k, v in value.items():
                if k not in SECTIONS[key]:
                    raise ValueError(f"{path}: unknown key [{key}] {k}")
                values["timing_override" if (key, k) == ("timing_override", "enabled") else k] = v
        else:
            raise ValueError(f"{path}: unknown key {key}")
    assert set(values) <= {f.name for f in fields(RunConfig)}
    cfg = RunConfig(**values)
    if cfg.model not in MODELS:
        raise ValueError(f"{path}: unknown model {cfg.model!r} (known: {', '.join(MODELS)})")
    try:
        make_strategy(cfg)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from e
    return cfg
