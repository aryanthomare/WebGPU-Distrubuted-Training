"""Run configs (TOML). Unknown keys are refused so a typo can't silently fall back to a default."""
import math
import tomllib
import typing
from dataclasses import dataclass, fields, replace
from pathlib import Path


@dataclass(frozen=True)
class RunConfig:
    name: str = "run"
    seed: int = 0
    model: str = "spiral"
    test_fraction: float = 0.2
    val_fraction: float = 0.0  # held out next to the test set; picks the best round and drives stopping. 0 = off
    window_stride: int = 0  # text models: training windows every N characters, test text held out; 0 = off
    batch_size: int = 8
    lr: float = 0.1
    lr_schedule: str = "constant"  # or "cosine": lr_warmup rounds up to lr, then cosine down to lr_min at max_rounds
    lr_min: float | None = None  # cosine only; default lr / 10
    lr_warmup: int = 0  # cosine only: rounds
    strategy: str = "fedavg"
    server_optimizer: str = ""  # fedopt only: sgd, momentum, adam, yogi; unset server_* keys take its defaults
    server_lr: float | None = None
    server_momentum: float | None = None
    server_beta1: float | None = None
    server_beta2: float | None = None
    server_tau: float | None = None
    dropout: float = 0.0  # nanoGPT models only: the drop rate, run as round(p * 256) / 256 (graph version 4)
    optimizer: str = "sgd"  # the device-side optimizer in the graph: sgd, adamw or muon (Muon + AdamW for the rest)
    beta1: float | None = None  # adamw / muon (their AdamW part); unset keys take torch's defaults
    beta2: float | None = None
    eps: float | None = None
    weight_decay: float | None = None
    momentum: float | None = None  # muon only
    ns_steps: int | None = None
    muon_weight_decay: float | None = None
    target_seconds: float = 2.0
    deadline_factor: float = 3.0
    min_devices: int = 2
    max_rounds: int = 200
    target_accuracy: float = 0.0  # 0 = off; read on the validation set when there is one, else the test set
    target_loss: float = 0.0  # 0 = off; stop when the loss is at or below it (validation set if any, else test)
    patience: int = 0  # 0 = off; stop after this many rounds without a better loss (validation set if any, else test)
    checkpoint_every: int = 10
    timing_override: bool = False  # deterministic mode: size chunks from fixed_s/per_sample_s, not measurements
    fixed_s: float = 0.05
    per_sample_s: float = 0.001
    port: int = 8443  # HTTPS port of the host server (build step 3b)
    verify_steps: int = 16  # steps of a device's first round that M3 redoes to check it (every device, once)
    verify_every: int = 0  # also check one device every K rounds, in rotation; 0 = off
    quick_checks: bool = False  # also check every device every round, on 2 steps
    verify_tolerance: float = 1e-4  # checked losses: max |gpu - ref| / (1 + |ref|)
    # a device whose matmul inputs are bfloat16: rounding flips make even M3 against M3 drift apart after ~4 steps
    bf16_verify_steps: int = 4  # at most this many of its steps are checked
    bf16_verify_tolerance: float = 1e-3  # against this instead of verify_tolerance
    round_tolerance: float = 0.05  # weights, when the whole round fits in the steps: ||gpu - ref|| / ||ref - start||
    mode: str = "sync"  # "sync": rounds; "async": results applied as they arrive, every `buffer` of them
    buffer: int | None = None  # async only: results per host update (default: min_devices)
    fragments: int | None = None  # streaming only: weight groups, one averaged per round (default 2)
    merge_alpha: float | None = None  # streaming only: how much of its own weights a device keeps on a merge (0)
    weights: str = "float32"  # "float16": devices download float16 weights and upload their change as float16
    compress_uploads: bool = False  # float16 runs: devices gzip their change uploads (protocol 5)


# TOML layout: top-level keys plus these sections, flattened into RunConfig fields
SECTIONS = {
    "data": {"test_fraction", "val_fraction", "window_stride"},
    "train": {"batch_size", "lr", "dropout", "lr_schedule", "lr_min", "lr_warmup", "strategy", "server_optimizer", "server_lr", "server_momentum", "server_beta1",
              "server_beta2", "server_tau", "optimizer", "beta1", "beta2", "eps", "weight_decay", "momentum", "ns_steps",
              "muon_weight_decay"},
    "rounds": {"target_seconds", "deadline_factor", "min_devices", "max_rounds", "target_accuracy", "target_loss", "patience",
               "checkpoint_every", "verify_steps", "verify_every", "quick_checks", "verify_tolerance", "bf16_verify_steps",
               "bf16_verify_tolerance",
               "round_tolerance", "mode",
               "buffer", "fragments", "merge_alpha"},
    "timing_override": {"enabled", "fixed_s", "per_sample_s"},
    "server": {"port"},
    "network": {"weights", "compress_uploads"},
}
TOP = {"name", "seed", "model"}


ADAMW_KEYS = ("beta1", "beta2", "eps", "weight_decay")
MUON_KEYS = ("momentum", "ns_steps", "muon_weight_decay")


def optimizer_spec(cfg: RunConfig) -> dict | None:
    """The exporter's `optimizer` argument (host/exporter/trace.py) for this run; None for plain SGD.
    Raises ValueError for an unknown optimizer or a key that doesn't belong to the chosen one."""
    allowed = {"sgd": (), "adamw": ADAMW_KEYS, "muon": ADAMW_KEYS + MUON_KEYS}
    if cfg.optimizer not in allowed:
        raise ValueError(f"unknown optimizer {cfg.optimizer!r} (sgd, adamw or muon)")
    for key in ADAMW_KEYS + MUON_KEYS:
        if getattr(cfg, key) is not None and key not in allowed[cfg.optimizer]:
            raise ValueError(f"{key} doesn't apply to optimizer {cfg.optimizer!r}")
    if cfg.optimizer == "sgd":
        return None
    return {"name": cfg.optimizer, **{k: getattr(cfg, k) for k in allowed[cfg.optimizer] if getattr(cfg, k) is not None}}


def lr_at(cfg: RunConfig, r: int) -> float:
    """The learning rate of round r (1..max_rounds)."""
    if cfg.lr_schedule == "constant":
        return cfg.lr
    w, lo = cfg.lr_warmup, cfg.lr / 10 if cfg.lr_min is None else cfg.lr_min
    if r <= w:
        return cfg.lr * r / w
    p = min(1.0, (r - w - 1) / max(1, cfg.max_rounds - w - 1))
    return lo + 0.5 * (cfg.lr - lo) * (1 + math.cos(math.pi * p))


def _check_lr(cfg: RunConfig) -> None:
    if cfg.lr_schedule not in ("constant", "cosine"):
        raise ValueError(f"unknown lr_schedule {cfg.lr_schedule!r} (constant or cosine)")
    if cfg.lr_schedule == "constant":
        if cfg.lr_min is not None or cfg.lr_warmup:
            raise ValueError("lr_min and lr_warmup apply to lr_schedule = \"cosine\" only")
        return
    if cfg.mode != "sync":
        raise ValueError("lr_schedule = \"cosine\" needs mode = \"sync\"")
    if type(cfg.lr_warmup) is not int or cfg.lr_warmup < 0:
        raise ValueError(f"lr_warmup must be an integer >= 0, not {cfg.lr_warmup!r}")
    if cfg.lr_min is not None and not 0 <= cfg.lr_min <= cfg.lr:
        raise ValueError(f"lr_min must be between 0 and lr ({cfg.lr}), not {cfg.lr_min!r}")


def _check_patience(cfg: RunConfig) -> None:
    if type(cfg.patience) is not int or cfg.patience < 0:
        raise ValueError(f"patience must be an integer >= 0 (rounds; 0 = off), not {cfg.patience!r}")


def _check_verify(cfg: RunConfig) -> None:
    if type(cfg.verify_steps) is not int or cfg.verify_steps < 2:
        raise ValueError(f"verify_steps must be an integer >= 2, not {cfg.verify_steps!r}")
    if type(cfg.bf16_verify_steps) is not int or cfg.bf16_verify_steps < 2:
        raise ValueError(f"bf16_verify_steps must be an integer >= 2, not {cfg.bf16_verify_steps!r}")
    if type(cfg.verify_every) is not int or cfg.verify_every < 0:
        raise ValueError(f"verify_every must be an integer >= 0 (rounds; 0 = off), not {cfg.verify_every!r}")
    if type(cfg.quick_checks) is not bool:
        raise ValueError(f"quick_checks must be true or false, not {cfg.quick_checks!r}")


def _check_held_out(cfg: RunConfig) -> None:
    if not (0 <= cfg.val_fraction and cfg.val_fraction + cfg.test_fraction < 1):
        raise ValueError(f"val_fraction must be >= 0 and val_fraction + test_fraction < 1, not {cfg.val_fraction!r} "
                         f"+ {cfg.test_fraction!r}")


def _check_dropout(cfg: RunConfig) -> None:
    from host.dropout import threshold
    from host.models import TEXT_BLOCKS
    if cfg.dropout == 0:
        return
    if cfg.model not in TEXT_BLOCKS:
        raise ValueError(f"dropout applies to the nanoGPT models ({', '.join(TEXT_BLOCKS)}), not {cfg.model!r}")
    threshold(cfg.dropout)  # a ValueError naming the rate when it rounds to 0 or 256 / 256


def _check_stride(cfg: RunConfig) -> None:
    from host.models import TEXT_BLOCKS
    s = cfg.window_stride
    if s == 0:
        return
    if cfg.model not in TEXT_BLOCKS:
        raise ValueError(f"window_stride applies to text models ({', '.join(TEXT_BLOCKS)}), not {cfg.model!r}")
    if type(s) is not int or not 0 < s <= TEXT_BLOCKS[cfg.model]:
        raise ValueError(f"window_stride must be an integer 1..{TEXT_BLOCKS[cfg.model]} (the window), not {s!r}")


def buffer_size(cfg: RunConfig) -> int:
    """Async mode's K: results per host update."""
    return cfg.buffer or cfg.min_devices


NO_REPLAY = 'replay does not support mode = "streaming" (merge steps are not replayed)'


def streaming_settings(cfg: RunConfig) -> tuple[int, float]:
    """Streaming mode's (fragments, merge_alpha), with their defaults."""
    return (2 if cfg.fragments is None else cfg.fragments), (0.0 if cfg.merge_alpha is None else float(cfg.merge_alpha))


def _check_mode(cfg: RunConfig) -> None:
    if cfg.mode not in ("sync", "async", "streaming"):
        raise ValueError(f"unknown mode {cfg.mode!r} (sync, async or streaming)")
    for key in ("fragments", "merge_alpha"):
        if getattr(cfg, key) is not None and cfg.mode != "streaming":
            raise ValueError(f'{key} applies to mode = "streaming" only')
    if cfg.mode == "streaming":
        f, a = cfg.fragments, cfg.merge_alpha
        if f is not None and (type(f) is not int or f < 1):
            raise ValueError(f"fragments must be an integer >= 1, not {f!r}")
        if a is not None and (type(a) not in (int, float) or not 0 <= a < 1):
            raise ValueError(f"merge_alpha must be a number, 0 <= merge_alpha < 1, not {a!r}")
        if cfg.verify_every:
            raise ValueError('verify_every needs mode = "sync" or "async" (streaming checks each device when it joins only)')
        if cfg.quick_checks:
            raise ValueError('quick_checks needs mode = "sync" or "async" (streaming checks each device when it joins only)')
    if cfg.buffer is not None:
        if cfg.mode != "async":
            raise ValueError("buffer applies to mode = \"async\" only")
        if type(cfg.buffer) is not int or cfg.buffer < 1:
            raise ValueError(f"buffer must be an integer >= 1, not {cfg.buffer!r}")


def _check_weights(cfg: RunConfig) -> None:
    if cfg.weights not in ("float32", "float16"):
        raise ValueError(f"unknown weights {cfg.weights!r} (float32 or float16)")
    if type(cfg.compress_uploads) is not bool:
        raise ValueError(f"compress_uploads must be true or false, not {cfg.compress_uploads!r}")
    if cfg.compress_uploads and cfg.weights != "float16":
        raise ValueError('compress_uploads needs weights = "float16" (only change uploads are compressed)')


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
    try:
        check_config(cfg)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from e
    return cfg


def check_config(cfg: RunConfig) -> None:
    """The checks a config file gets, for a config built any way; raises ValueError."""
    from host.coordinator.strategy import make_strategy
    from host.models import MODELS

    if cfg.model not in MODELS:
        raise ValueError(f"unknown model {cfg.model!r} (known: {', '.join(MODELS)})")
    make_strategy(cfg)
    optimizer_spec(cfg)
    _check_mode(cfg)
    _check_lr(cfg)
    _check_stride(cfg)
    _check_dropout(cfg)
    _check_held_out(cfg)
    _check_patience(cfg)
    _check_verify(cfg)
    _check_weights(cfg)


def with_overrides(cfg: RunConfig, pairs: list[str]) -> RunConfig:
    """cfg with `key=value` pairs applied, then checked like a config file. A value that reads as a TOML number or
    boolean is one, anything else a string; each must match its field's declared type."""
    types = {f.name: f.type for f in fields(RunConfig)}
    changes = {}
    for pair in pairs:
        key, eq, text = pair.partition("=")
        if not eq:
            raise ValueError(f"override {pair!r}: expected key=value")
        if key not in types:
            raise ValueError(f"override {pair!r}: {key} is not a config setting")
        try:
            value = tomllib.loads(f"v = {text}")["v"]
        except tomllib.TOMLDecodeError:
            value = text
        if not isinstance(value, (int, float, bool)):
            value = text
        allowed = [t for t in typing.get_args(types[key]) or (types[key],) if t is not type(None)]
        ok = any(type(value) is t or (t is float and type(value) is int) for t in allowed)  # bool is not a number
        if not ok:
            raise ValueError(f"override {pair!r}: {key} takes {' or '.join(t.__name__ for t in allowed)}")
        changes[key] = value
    cfg = replace(cfg, **changes)
    try:
        check_config(cfg)
    except ValueError as e:
        raise ValueError(f"with {' '.join(pairs)}: {e}" if pairs else str(e)) from e
    return cfg
