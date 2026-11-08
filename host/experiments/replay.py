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


def replay(run_dir: Path, upto: int | None = None, start_round: int = 0,
           start_weights: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
    """Replay rounds start_round+1 .. upto (default: all) from start_weights (default: the run's initial weights)."""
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

    weights = setup.weights if start_weights is None else start_weights
    for devices in rounds[start_round:upto]:
        results = []
        for did, d in devices.items():
            if not d.get("done"):
                continue  # dropped: not in this round's average
            w, probe_losses = run_chunk(setup.ir, weights, batch(d["probe"]), hyper)
            w, losses = run_chunk(setup.ir, w, batch(d["job"]), hyper)
            results.append(Result(did, w, len(d["probe"]) + len(d["job"]), probe_losses + losses))
        weights = strategy.combine(weights, results)
    return weights


def _rel_err(run_w: dict, ref: dict) -> float:
    return max(((run_w[k] - ref[k]).abs() / (1 + ref[k].abs())).max().item() for k in ref)


def compare(run_dir: Path) -> dict:
    """How far the run's weights are from an M3 replay, as max |run - replay| / (1 + |replay|):
    - max_rel_err: the whole run up to its latest checkpoint (float differences compound over rounds);
    - per_round: each round replayed alone from the run's own weights before it (needs both checkpoints),
      the measure live verification uses."""
    from host.encoding import decode_tensor_set
    ckpts = {int(f.stem.split("-")[1]): f for f in (Path(run_dir) / "checkpoints").glob("round-*.wgts")}
    load = lambda r: decode_tensor_set(ckpts[r].read_bytes())
    last = max(ckpts)
    per_round = {}
    for r in sorted(ckpts):
        if r - 1 in ckpts or r == 1:
            start = load(r - 1) if r > 1 else None
            per_round[str(r)] = _rel_err(load(r), replay(run_dir, upto=r, start_round=r - 1, start_weights=start))
    return {"max_rel_err": _rel_err(load(last), replay(run_dir, upto=last)), "round": last, "per_round": per_round}


if __name__ == "__main__":
    import sys
    print(json.dumps(compare(Path(sys.argv[1]))))
