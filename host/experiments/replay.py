"""Replay a logged run with M3 (no devices): the same samples per device per round, averaged the same way.
Should reproduce the run's final weights; for browser runs, within GPU rounding."""
import json
from dataclasses import fields
from pathlib import Path

import torch

from host.coordinator.engine import build_run
from host.coordinator.strategy import Result, make_strategy
from host.coordinator.async_engine import staleness_weight
from host.coordinator.verify import _round, rel_err, round_err
from host.experiments.config import NO_REPLAY, RunConfig, lr_at
from host.experiments.runlog import load_optimizer, load_samples
from host.transfer import sim_change, start_weights as f16_start


def _config(run_dir: Path) -> RunConfig:
    meta = json.loads((Path(run_dir) / "config.json").read_text(encoding="utf-8"))
    return RunConfig(**{f.name: meta[f.name] for f in fields(RunConfig) if f.name in meta})  # older runs lack newer fields


def _async_log(run_dir: Path) -> tuple[dict[int, dict], list[dict]]:
    """(job -> {"probe": idx, "job": idx}, the apply events in order). A resume drops the applies its crashed
    attempt logged after the checkpoint it resumed from."""
    jobs, applies = {}, []
    for line in (Path(run_dir) / "events.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e["event"] in ("probe", "job") and "job" in e:
            jobs.setdefault(e["job"], {})[e["event"]] = load_samples(run_dir, e)
            if "seed" in e:  # the job's dropout seed (graph version 4)
                jobs[e["job"]]["seed"] = e["seed"]
        elif e["event"] == "apply":
            applies.append(e)
        elif e["event"] == "run_resumed":
            applies = [a for a in applies if a["round"] <= e["round"]]
    return jobs, applies


def _device_round(setup, half: bool, weights: dict, probe: dict, chunk: dict, hyper: dict):
    """A device's round from the master `weights`, as the engines run it: (trained params, the change or None in
    float32 runs, losses). In float16 runs it starts from float16-rounded weights and its change goes through
    float16 (sim_change), as a device's upload does."""
    start = f16_start(weights) if half else weights
    trained, probe_losses, losses = _round(setup.ir, {**start, **setup.consts}, probe, chunk, hyper)
    return trained, sim_change(trained, start) if half else None, probe_losses + losses


def _apply_one(setup, strategy, hyper, jobs: dict, a: dict, g: dict, start_of, half: bool) -> dict:
    """One logged update: each job re-run with M3 from its start version, scaled by its staleness, combined."""
    batch = lambda idx: {"x": setup.x[torch.tensor(idx)], "y": setup.y[torch.tensor(idx)]}  # noqa: E731
    results = []
    for j in a["jobs"]:
        start = start_of(j["version"])
        seeded = {**hyper, "seed": jobs[j["job"]]["seed"]} if "seed" in jobs[j["job"]] else hyper
        w_dev, change, losses = _device_round(setup, half, start, batch(jobs[j["job"]]["probe"]),
                                              batch(jobs[j["job"]]["job"]), seeded)
        w = staleness_weight(j["staleness"])
        moved = {k: g[k] + w * (w_dev[k] - start[k] if change is None else change[k]) for k in g}
        results.append(Result(j["device"], moved, len(jobs[j["job"]]["probe"]) + len(jobs[j["job"]]["job"]), losses))
    return strategy.combine(g, results)


def replay_async(run_dir: Path, upto: int | None = None) -> dict[str, torch.Tensor]:
    """An async run's params at version `upto` (default: its last update), from its initial weights."""
    cfg = _config(run_dir)
    setup, hyper = build_run(cfg), {"lr": cfg.lr}
    strategy = make_strategy(cfg, setup.stats)
    jobs, applies = _async_log(run_dir)
    applies = [a for a in applies if upto is None or a["round"] <= upto]
    last_use = {}  # start version -> index of the last update that needs it
    for i, a in enumerate(applies):
        for j in a["jobs"]:
            last_use[j["version"]] = i
    versions, weights = {0: setup.weights}, setup.weights
    for i, a in enumerate(applies):
        weights = _apply_one(setup, strategy, hyper, jobs, a, weights, versions.__getitem__, cfg.weights == "float16")
        if a["round"] in last_use:  # a later job starts from this version
            versions[a["round"]] = weights
        for v in [v for v, last in last_use.items() if last == i]:
            versions.pop(v, None)  # no later update starts from it
    return weights


def _compare_async(run_dir: Path, ckpts: dict, load, opt_state) -> dict:
    """compare() for async runs: version r alone needs the checkpoints of r - 1 and of every job's start version."""
    cfg = _config(run_dir)
    setup, hyper = build_run(cfg), {"lr": cfg.lr}
    jobs, applies = _async_log(run_dir)
    get = lambda v: setup.weights if v == 0 else load(v)  # noqa: E731
    have = lambda v: v == 0 or v in ckpts  # noqa: E731
    per_round = {}
    for a in applies:
        r = a["round"]
        if r in ckpts and have(r - 1) and all(have(j["version"]) for j in a["jobs"]):
            strategy = make_strategy(cfg, setup.stats)
            if r > 1:
                strategy.load_state(*opt_state(r - 1))
            ref = _apply_one(setup, strategy, hyper, jobs, a, get(r - 1), get, cfg.weights == "float16")
            per_round[str(r)] = round_err(load(r), ref, get(r - 1))
    last = max(ckpts)
    return {"max_rel_err": rel_err(load(last), replay_async(run_dir, upto=last)), "round": last, "per_round": per_round}


def replay(run_dir: Path, upto: int | None = None, start_round: int = 0,
           start_weights: dict[str, torch.Tensor] | None = None,
           start_state: tuple[dict[str, torch.Tensor], int] | None = None) -> dict[str, torch.Tensor]:
    """Replay rounds start_round+1 .. upto (default: all) from start_weights (default: the run's initial weights)
    and start_state, the server optimizer's (tensors, steps) at that point (default: fresh)."""
    cfg = _config(run_dir)
    if cfg.mode == "streaming":
        raise ValueError(NO_REPLAY)
    if cfg.mode == "async":
        assert start_round == 0 and start_weights is None and start_state is None, "async: use replay_async"
        return replay_async(run_dir, upto)
    setup = build_run(cfg)
    strategy = make_strategy(cfg, setup.stats)
    if start_state is not None:
        strategy.load_state(*start_state)
    batch = lambda idx: {"x": setup.x[torch.tensor(idx)], "y": setup.y[torch.tensor(idx)]}

    rounds: list[dict] = []  # per round: device -> {"probe": idx, "job": idx, "done": bool}
    lrs: list[float | None] = []  # per round: the lr its round_start logged (None in logs from before lr schedules)
    for line in (Path(run_dir) / "events.jsonl").read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e["event"] == "run_resumed":
            del rounds[e["round"]:], lrs[e["round"]:]  # rounds after the resumed checkpoint were redone; drop the crashed attempt
        elif e["event"] == "round_start":
            rounds.append({})
            lrs.append(e.get("lr"))  # the engine's lr, also after a Continue that changed max_rounds
        elif e["event"] in ("probe", "job"):
            rounds[-1].setdefault(e["device"], {})[e["event"]] = load_samples(run_dir, e)
            if "seed" in e:  # the device's dropout seed this round (graph version 4)
                rounds[-1][e["device"]]["seed"] = e["seed"]
        elif e["event"] == "result":
            rounds[-1][e["device"]]["done"] = True

    weights = setup.weights if start_weights is None else start_weights
    for r, devices in enumerate(rounds[start_round:upto], start_round + 1):
        hyper = {"lr": lrs[r - 1] if lrs[r - 1] is not None else lr_at(cfg, r)}
        results = []
        for did, d in devices.items():
            if not d.get("done"):
                continue  # dropped: not in this round's average
            seeded = {**hyper, "seed": d["seed"]} if "seed" in d else hyper
            w, change, losses = _device_round(setup, cfg.weights == "float16", weights, batch(d["probe"]),
                                              batch(d["job"]), seeded)
            moved = w if change is None else {k: weights[k] + change[k] for k in weights}
            results.append(Result(did, moved, len(d["probe"]) + len(d["job"]), losses))
        weights = strategy.combine(weights, results)
    return weights


def initial(run_dir: Path) -> dict[str, torch.Tensor]:
    """The run's initial weights (round 0, before any device trained)."""
    return replay(run_dir, upto=0)


def compare(run_dir: Path) -> dict:
    """How far the run's weights are from an M3 replay:
    - max_rel_err: the whole run up to its latest checkpoint, max |run - replay| / (1 + |replay|) (float differences
      compound over rounds);
    - per_round: each round replayed alone from the run's own weights before it (needs both checkpoints), as
      ||run - replay|| / ||replay - start||, the measure checks use for weights."""
    from host.encoding import decode_tensor_set
    ckpts = {int(f.stem.split("-")[1]): f for f in (Path(run_dir) / "checkpoints").glob("round-*.wgts")}
    load = lambda r: decode_tensor_set(ckpts[r].read_bytes())
    steps = lambda r: json.loads(ckpts[r].with_suffix(".json").read_text(encoding="utf-8")).get("server_steps", 0)
    opt_state = lambda r: (load_optimizer(run_dir, r), steps(r))
    last = max(ckpts)
    if _config(run_dir).mode == "streaming":
        raise ValueError(NO_REPLAY)
    if _config(run_dir).mode == "async":
        return _compare_async(run_dir, ckpts, load, opt_state)
    per_round = {}
    for r in sorted(ckpts):
        if r - 1 in ckpts or r == 1:
            start, state = (load(r - 1), opt_state(r - 1)) if r > 1 else (None, None)
            ref = replay(run_dir, upto=r, start_round=r - 1, start_weights=start, start_state=state)
            per_round[str(r)] = round_err(load(r), ref, start if start is not None else initial(run_dir))
    return {"max_rel_err": rel_err(load(last), replay(run_dir, upto=last)), "round": last, "per_round": per_round}


if __name__ == "__main__":
    import sys
    print(json.dumps(compare(Path(sys.argv[1]))))
