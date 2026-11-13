"""Sync rounds vs async mode on simulated devices with measured speeds, timed by the virtual clock
(docs/superpowers/specs/2026-11-10-async-design.md, section 5).

python -m host.experiments.compare <config> --profile lan|lan-stalls [--runs DIR] [--target-seconds S]
    [--modes sync,async] [--devices rtx5080,m4,iphone] [--seed N] [--max-rounds N]
"""
import argparse
import json
import random
from dataclasses import dataclass, replace
from pathlib import Path

from host.coordinator.async_engine import make_coordinator
from host.coordinator.sim import SimDevice
from host.coordinator.simclock import run_virtual
from host.experiments.config import RunConfig, load_config, with_overrides

# RTX 5080 seconds per training sample at each LAN config's batch size (docs/benchmarks.md)
MODEL_SECONDS = {"lenet5": 1.70e-3 / 32, "nanogpt-baby": 4.59e-3 / 12}


@dataclass(frozen=True)
class DeviceSpec:
    name: str
    speed: float  # seconds per sample as a multiple of the RTX 5080's
    fixed_s: float  # per-phase fixed cost (transfer, dispatch)
    stall_every: int = 0  # stalls before 1 job in this many (0 = never), for 3 x target_seconds


# speeds from bench_mlp GFLOP/s: RTX 5080 6,811, Apple M4 1,114, iPhone 153; the Intel PC's 10x is assumed
LAN = [DeviceSpec("rtx5080", 1.0, 0.2), DeviceSpec("m4", 6.1, 0.2), DeviceSpec("intel", 10.0, 0.2),
       DeviceSpec("iphone", 44.5, 0.5)]
PROFILES = {"lan": LAN, "lan-stalls": [replace(d, stall_every=10) if d.name == "iphone" else d for d in LAN]}


def pick_devices(profile: list[DeviceSpec], names: str) -> list[DeviceSpec]:
    """The profile's devices named in a comma-separated list, in that order."""
    known = {d.name: d for d in profile}
    wanted = [n.strip() for n in names.split(",") if n.strip()]
    unknown = [n for n in wanted if n not in known]
    if unknown:
        raise ValueError(f"unknown device {', '.join(unknown)} (the profile has {', '.join(known)})")
    return [known[n] for n in wanted]


def _devices(cfg: RunConfig, profile: list[DeviceSpec], base: float) -> list[SimDevice]:
    out = []
    for i, d in enumerate(profile):
        stalls = None
        if d.stall_every:
            rng = random.Random(cfg.seed * 1000 + i)
            stalls = lambda rng=rng, n=d.stall_every: 3 * cfg.target_seconds if rng.random() < 1 / n else 0.0  # noqa: E731
        out.append(SimDevice(d.name, d.fixed_s, base * d.speed, wait=True, stalls=stalls))
    return out


def compare_modes(cfg: RunConfig, profile: list[DeviceSpec] | str, runs_root: Path, buffers=(1, 2, None),
                  base_seconds: float | None = None, modes=("sync", "async")) -> list[dict]:
    """One sync run, then one async run per buffer size (None = the device count), each on fresh devices; `modes`
    leaves out either. Returns per run: mode, buffer, seconds (virtual, to the stop), reached (a target stopped it),
    rows trained, versions (rounds for sync), final loss and accuracy, the best round and its test loss."""
    profile = PROFILES[profile] if isinstance(profile, str) else profile
    if base_seconds is None:
        if cfg.model not in MODEL_SECONDS:
            raise ValueError(f"no measured speed for model {cfg.model!r} (known: {', '.join(MODEL_SECONDS)})")
        base_seconds = MODEL_SECONDS[cfg.model]
    runs = ([replace(cfg, mode="sync", buffer=None)] if "sync" in modes else []) + \
        ([replace(cfg, mode="async", buffer=b or len(profile)) for b in buffers] if "async" in modes else [])
    rows = []
    for run_cfg in runs:
        run_cfg = replace(run_cfg, timing_override=False, name=f"{cfg.name}-{run_cfg.mode}{run_cfg.buffer or ''}")
        c = make_coordinator(run_cfg, _devices(run_cfg, profile, base_seconds), Path(runs_root))
        summary, seconds = run_virtual(c.run_async())
        events = [json.loads(x) for x in (summary.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        rows.append({"mode": run_cfg.mode, "buffer": run_cfg.buffer, "seconds": round(seconds, 3),
                     "reached": summary.stopped_by in ("target_loss", "target_accuracy"),
                     "rows": sum(e["samples_trained"] for e in events if e["event"] == "result"),
                     "versions": summary.rounds, "loss": summary.loss, "accuracy": summary.accuracy,
                     "stopped_by": summary.stopped_by, "best_round": summary.best_round,
                     "best_loss": summary.best_loss})
    return rows


def parse_args(argv: list[str] | None = None) -> tuple[RunConfig, list[DeviceSpec], tuple[str, ...], Path]:
    """The CLI's config (with its overrides, checked again), device profile, modes and runs folder."""
    p = argparse.ArgumentParser(prog="python -m host.experiments.compare", description=__doc__.splitlines()[0])
    p.add_argument("config", type=Path)
    p.add_argument("--profile", choices=sorted(PROFILES), default="lan")
    p.add_argument("--runs", type=Path, default=Path("runs") / "compare")
    p.add_argument("--target-seconds", type=float, help="override the config's (shorter jobs simulate faster)")
    p.add_argument("--modes", default="sync,async", help="which modes to run (default: sync,async)")
    p.add_argument("--devices", help="only these devices from the profile, e.g. rtx5080,m4,iphone")
    p.add_argument("--seed", type=int, help="override the config's seed")
    p.add_argument("--max-rounds", type=int, help="override the config's max_rounds")
    p.add_argument("--dropout", type=float, help="override the config's [train] dropout (nanoGPT models)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override any config setting, e.g. --set server_optimizer=nesterov (repeatable)")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    modes = tuple(m.strip() for m in a.modes.split(","))
    if not modes or set(modes) - {"sync", "async"}:
        p.error(f"--modes takes sync and/or async, not {a.modes!r}")
    profile = pick_devices(PROFILES[a.profile], a.devices) if a.devices else PROFILES[a.profile]
    overrides = {"target_seconds": a.target_seconds, "seed": a.seed, "max_rounds": a.max_rounds, "dropout": a.dropout}
    cfg = replace(cfg, **{k: v for k, v in overrides.items() if v is not None})
    cfg = with_overrides(cfg, a.set)  # also runs every config check
    return cfg, profile, modes, a.runs


if __name__ == "__main__":
    cfg, profile, modes, runs = parse_args()
    print(f"{'mode':<6} {'buffer':>6} {'seconds':>9} {'reached':>8} {'rows':>9} {'versions':>9} {'loss':>7} {'acc':>6} "
          f"{'stopped by':>15} {'best':>5} {'best loss':>9}")
    for r in compare_modes(cfg, profile, runs, modes=modes):
        print(f"{r['mode']:<6} {r['buffer'] or '':>6} {r['seconds']:>9.1f} {str(r['reached']):>8} {r['rows']:>9} "
              f"{r['versions']:>9} {r['loss']:>7.4f} {r['accuracy']:>6.3f} {r['stopped_by']:>15} {r['best_round']:>5} "
              f"{r['best_loss']:>9.4f}", flush=True)
