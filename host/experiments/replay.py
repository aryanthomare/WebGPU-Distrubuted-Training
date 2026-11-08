"""Replay a logged run with M3 (no devices): the same samples per device per round, averaged the same way.
Should reproduce the run's final weights; for browser runs, within GPU rounding."""
import json
from dataclasses import fields
from pathlib import Path

import torch

from host.coordinator.engine import build_run
from host.coordinator.strategy import STRATEGIES, Result
from host.experiments.config import RunConfig
from host.interp import run_chunk


def replay(run_dir: Path, upto: int | None = None) -> dict[str, torch.Tensor]:
    """upto: stop after this many rounds (default: every round in the log)."""
    meta = json.loads((Path(run_dir) / "config.json").read_text(encoding="utf-8"))
    cfg = RunConfig(**{f.name: meta[f.name] for f in fields(RunConfig) if f.name in meta})  # older runs lack newer fields
    setup = build_run(cfg)
    strategy, hyper = STRATEGIES[cfg.strategy](), {"lr": cfg.lr}
    batch = lambda idx: {"x": setup.x[torch.tensor(idx)], "y": setup.y[torch.tensor(idx)]}

    rounds: list[dict] = []  # per round: device -> {"probe": idx, "job": idx, "done": bool}
    for line in (Path(run_dir) / "events.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e["event"] == "run_resumed":
            del rounds[e["round"]:]  # rounds after the resumed checkpoint were redone; drop the crashed attempt
        elif e["event"] == "round_start":
            rounds.append({})
        elif e["event"] in ("probe", "job"):
            rounds[-1].setdefault(e["device"], {})[e["event"]] = e["samples"]
        elif e["event"] == "result":
            rounds[-1][e["device"]]["done"] = True

    weights = setup.weights
    for devices in rounds[:upto]:
        results = []
        for did, d in devices.items():
            if not d.get("done"):
                continue  # dropped: not in this round's average
            w, probe_losses = run_chunk(setup.ir, weights, batch(d["probe"]), hyper)
            w, losses = run_chunk(setup.ir, w, batch(d["job"]), hyper)
            results.append(Result(did, w, len(d["probe"]) + len(d["job"]), probe_losses + losses))
        weights = strategy.combine(weights, results)
    return weights


def max_rel_err(run_dir: Path) -> tuple[float, int]:
    """Replay up to the run's latest checkpoint and compare: max |run - replay| / (1 + |replay|) over all weights."""
    from host.encoding import decode_tensor_set
    latest = sorted((Path(run_dir) / "checkpoints").glob("round-*.wgts"))[-1]
    rnd = int(latest.stem.split("-")[1])
    run_w, ref = decode_tensor_set(latest.read_bytes()), replay(run_dir, upto=rnd)
    err = max(((run_w[k] - ref[k]).abs() / (1 + ref[k].abs())).max().item() for k in ref)
    return err, rnd


if __name__ == "__main__":
    import sys
    err, rnd = max_rel_err(Path(sys.argv[1]))
    print(json.dumps({"max_rel_err": err, "round": rnd}))
