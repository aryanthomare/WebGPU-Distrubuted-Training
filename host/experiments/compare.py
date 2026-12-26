"""Sync rounds vs async and streaming modes on simulated devices with measured speeds, timed by the virtual clock
(docs/superpowers/specs/2026-11-10-async-design.md, section 5; streaming: 2026-11-17-streaming-diloco-design.md).

python -m host.experiments.compare <config> --profile lan|lan-stalls [--runs DIR] [--target-seconds S]
    [--modes sync,async,streaming] [--devices rtx5080,m4,iphone] [--seed N] [--max-rounds N]
    [--fragments N] [--merge-alpha A] [--merge-delay S] [--seconds-to LOSS]
"""
import asyncio
import argparse
import json
import random
from dataclasses import dataclass, replace
from pathlib import Path

from host.coordinator.async_engine import make_coordinator
from host.coordinator.sim import SimDevice
from host.coordinator.simclock import run_virtual
from host.experiments.config import RunConfig, check_config, load_config, with_overrides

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


def crossing(evals: list[tuple[float, float, int]], target: float) -> tuple[float, float] | None:
    """(seconds, rows) where the loss first reaches target, interpolated linearly between the two evaluations around
    it, from (seconds, loss, rows so far) per evaluation in order; None when never reached."""
    for i, (s, loss, n) in enumerate(evals):
        if loss <= target:
            if i == 0:
                return s, n
            ps, pl, pn = evals[i - 1]
            f = (pl - target) / (pl - loss)
            return ps + f * (s - ps), pn + f * (n - pn)
    return None


def _devices(cfg: RunConfig, profile: list[DeviceSpec], base: float, merge_delay: float = 1.0) -> list[SimDevice]:
    out = []
    for i, d in enumerate(profile):
        stalls = None
        if d.stall_every:
            rng = random.Random(cfg.seed * 1000 + i)
            stalls = lambda rng=rng, n=d.stall_every: 3 * cfg.target_seconds if rng.random() < 1 / n else 0.0  # noqa: E731
        out.append(SimDevice(d.name, d.fixed_s, base * d.speed, wait=True, stalls=stalls, merge_delay_s=merge_delay))
    return out


def compare_modes(cfg: RunConfig, profile: list[DeviceSpec] | str, runs_root: Path, buffers=(1, 2, None),
                  base_seconds: float | None = None, modes=("sync", "async"), merge_delay: float = 1.0,
                  seconds_to: float | None = None, fragments: int | None = None,
                  merge_alpha: float | None = None) -> list[dict]:
    """One sync run, one async run per buffer size (None = the device count), then one streaming run (with
    fragments, merge_alpha, and merge_delay seconds for each merge to reach a device), each on fresh devices; `modes`
    picks which. Returns per run: mode, buffer, seconds (virtual, to the stop), reached (a target stopped it),
    rows trained, versions (rounds for sync), final loss and accuracy, the best round and its test loss; with
    seconds_to, also seconds_to and rows_to: when the validation loss (test loss without one) first reached it."""
    profile = PROFILES[profile] if isinstance(profile, str) else profile
    if base_seconds is None:
        if cfg.model not in MODEL_SECONDS:
            raise ValueError(f"no measured speed for model {cfg.model!r} (known: {', '.join(MODEL_SECONDS)})")
        base_seconds = MODEL_SECONDS[cfg.model]
    runs = ([replace(cfg, mode="sync", buffer=None)] if "sync" in modes else []) + \
        ([replace(cfg, mode="async", buffer=b or len(profile)) for b in buffers] if "async" in modes else []) + \
        ([replace(cfg, mode="streaming", buffer=None, fragments=fragments, merge_alpha=merge_alpha)]
         if "streaming" in modes else [])
    rows = []
    for run_cfg in runs:
        run_cfg = replace(run_cfg, timing_override=False, name=f"{cfg.name}-{run_cfg.mode}{run_cfg.buffer or ''}")
        c = make_coordinator(run_cfg, _devices(run_cfg, profile, base_seconds, merge_delay), Path(runs_root))
        evals, trained = [], [0]

        def watch(e):  # the virtual time of each evaluation, and the rows trained by then
            if e["event"] == "result":
                trained[0] += e["samples_trained"]
            elif e["event"] == "eval":
                evals.append((asyncio.get_running_loop().time(), e.get("val_loss", e["loss"]), trained[0]))

        c.log.listeners.append(watch)
        summary, seconds = run_virtual(c.run_async())
        events = [json.loads(x) for x in (summary.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        rows.append({"mode": run_cfg.mode, "buffer": run_cfg.buffer, "seconds": round(seconds, 3),
                     "reached": summary.stopped_by in ("target_loss", "target_accuracy"),
                     "rows": sum(e["samples_trained"] for e in events if e["event"] == "result"),
                     "versions": summary.rounds, "loss": summary.loss, "accuracy": summary.accuracy,
                     "stopped_by": summary.stopped_by, "best_round": summary.best_round,
                     "best_loss": summary.best_loss})
        if seconds_to is not None:
            hit = crossing(evals, seconds_to)
            rows[-1] |= {"seconds_to": hit and round(hit[0], 3), "rows_to": hit and round(hit[1])}
    return rows


def parse_args(argv: list[str] | None = None) -> tuple[RunConfig, list[DeviceSpec], tuple[str, ...], Path]:
    """The CLI's config (with its overrides, checked again), device profile, modes and runs folder."""
    return _parse(argv)[:4]


def _parse(argv: list[str] | None = None) -> tuple[RunConfig, list[DeviceSpec], tuple[str, ...], Path, dict]:
    """parse_args, plus the streaming and reading options: fragments, merge_alpha, merge_delay, seconds_to."""
    p = argparse.ArgumentParser(prog="python -m host.experiments.compare", description=__doc__.splitlines()[0])
    p.add_argument("config", type=Path)
    p.add_argument("--profile", choices=sorted(PROFILES), default="lan")
    p.add_argument("--runs", type=Path, default=Path("runs") / "compare")
    p.add_argument("--target-seconds", type=float, help="override the config's (shorter jobs simulate faster)")
    p.add_argument("--modes", default="sync,async", help="which of sync, async, streaming to run (default: sync,async)")
    p.add_argument("--fragments", type=int, help="streaming: weight groups, one averaged per round (default 2)")
    p.add_argument("--merge-alpha", type=float, help="streaming: share of its own weights a device keeps (default 0.5)")
    p.add_argument("--merge-delay", type=float, default=1.0, help="streaming: seconds for a merge to reach a device")
    p.add_argument("--seconds-to", type=float, metavar="LOSS",
                   help="also report when the validation loss first reached LOSS (simulated seconds, rows trained)")
    p.add_argument("--devices", help="only these devices from the profile, e.g. rtx5080,m4,iphone")
    p.add_argument("--seed", type=int, help="override the config's seed")
    p.add_argument("--max-rounds", type=int, help="override the config's max_rounds")
    p.add_argument("--dropout", type=float, help="override the config's [train] dropout (nanoGPT models)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override any config setting, e.g. --set server_optimizer=nesterov (repeatable)")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    modes = tuple(m.strip() for m in a.modes.split(","))
    if not modes or set(modes) - {"sync", "async", "streaming"}:
        p.error(f"--modes takes sync, async and/or streaming, not {a.modes!r}")
    profile = pick_devices(PROFILES[a.profile], a.devices) if a.devices else PROFILES[a.profile]
    overrides = {"target_seconds": a.target_seconds, "seed": a.seed, "max_rounds": a.max_rounds, "dropout": a.dropout}
    cfg = replace(cfg, **{k: v for k, v in overrides.items() if v is not None})
    cfg = with_overrides(cfg, a.set)  # also runs every config check
    if "streaming" in modes:  # checked as the streaming run will use them
        check_config(replace(cfg, mode="streaming", buffer=None, fragments=a.fragments, merge_alpha=a.merge_alpha))
    opts = {"fragments": a.fragments, "merge_alpha": a.merge_alpha, "merge_delay": a.merge_delay,
            "seconds_to": a.seconds_to}
    return cfg, profile, modes, a.runs, opts


if __name__ == "__main__":
    cfg, profile, modes, runs, opts = _parse()
    to = opts["seconds_to"] is not None
    print(f"{'mode':<9} {'buffer':>6} {'seconds':>9} {'reached':>8} {'rows':>9} {'versions':>9} {'loss':>7} {'acc':>6} "
          f"{'stopped by':>15} {'best':>5} {'best loss':>9}" + (f" {'secs to':>8} {'rows to':>9}" if to else ""))
    for r in compare_modes(cfg, profile, runs, modes=modes, **opts):
        print(f"{r['mode']:<9} {r['buffer'] or '':>6} {r['seconds']:>9.1f} {str(r['reached']):>8} {r['rows']:>9} "
              f"{r['versions']:>9} {r['loss']:>7.4f} {r['accuracy']:>6.3f} {r['stopped_by']:>15} {r['best_round']:>5} "
              f"{r['best_loss']:>9.4f}" + (f" {str(r['seconds_to']):>8} {str(r['rows_to']):>9}" if to else ""),
              flush=True)
