"""M7 core: the round loop (probe -> size -> train -> average) and the run lifecycle, in one process.
Devices are anything with probe()/train() raising DeviceDropped (SimDevice now, network devices in 3b)."""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from host.coordinator.evaluate import evaluate
from host.coordinator.sim import DeviceDropped
from host.coordinator.sizing import chunk_rows, fit_timing
from host.coordinator.strategy import STRATEGIES, Result
from host.data import SamplePool, split_train_test
from host.experiments.config import RunConfig
from host.experiments.runlog import RunLog
from host.exporter import export
from host.models import MODELS


@dataclass
class RunSummary:
    rounds: int
    accuracy: float
    loss: float
    stopped_by: str  # "max_rounds" | "target_accuracy" | "stop" | "no_devices"
    run_dir: Path


class _MissedDeadline(Exception):
    pass


STOP_FIELDS = {"max_rounds", "target_accuracy"}  # may change on resume (e.g. to extend a run); nothing else may


def _check_resume_config(cfg: RunConfig, run_dir: Path) -> None:
    saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    changed = [k for k, v in asdict(cfg).items() if k not in STOP_FIELDS and k in saved and saved[k] != v]
    if changed:
        raise ValueError(f"{run_dir}: resume config differs from the run's config.json in {', '.join(changed)}")


@dataclass
class RunSetup:
    """Everything a run derives from its config; shared by Coordinator and replay so both see the same run."""
    model: torch.nn.Module
    loss_fn: object
    x: torch.Tensor
    y: torch.Tensor
    train_idx: torch.Tensor
    test_idx: torch.Tensor
    ir: dict
    weights: dict[str, torch.Tensor]


def build_run(cfg: RunConfig) -> RunSetup:
    model_fn, loss_fn, data_fn = MODELS[cfg.model]
    model = model_fn(cfg.seed)
    x, y = data_fn()
    train_idx, test_idx = split_train_test(len(x), cfg.test_fraction, cfg.seed)
    b = cfg.batch_size
    res = export(model, loss_fn, x[train_idx[:b]], y[train_idx[:b]])
    return RunSetup(model, loss_fn, x, y, train_idx, test_idx, res.ir, res.weights)


class Coordinator:
    def __init__(self, cfg: RunConfig, devices: list, runs_root: Path, resume_from: Path | None = None):
        """resume_from: an earlier run folder; continue from its latest checkpoint, logging into the same folder."""
        self.cfg = cfg
        setup = build_run(cfg)
        self.model, self.loss_fn, self.x, self.y = setup.model, setup.loss_fn, setup.x, setup.y
        self.ir, self.weights = setup.ir, setup.weights
        self.test_x, self.test_y = self.x[setup.test_idx], self.y[setup.test_idx]
        self.pool = SamplePool(setup.train_idx, cfg.seed)
        self.strategy = STRATEGIES[cfg.strategy]()
        self.devices = {d.device_id: d for d in devices}
        self.active = set(self.devices)
        self.last_chunk: dict[str, tuple[int, float]] = {}  # device -> (rows, seconds) of its previous chunk
        self.round = 0
        self._stop = False
        self.log = RunLog(runs_root, cfg, run_dir=resume_from)
        if resume_from is not None:
            try:
                _check_resume_config(cfg, Path(resume_from))
                found = self.log.latest_checkpoint()
                if found is None:
                    raise ValueError(f"{resume_from}: no checkpoint to resume from")
            except Exception:
                self.log.close()
                raise
            self.round, self.weights, state = found
            self.pool = SamplePool.from_state(setup.train_idx, cfg.seed, state["pool"])
            self.last_chunk = {d: tuple(v) for d, v in state["last_chunk"].items()}
            self.log.event("run_resumed", round=self.round, devices=sorted(self.active))

    def stop(self) -> None:
        """Finish the current round, then stop."""
        self._stop = True

    def join(self, device) -> None:
        """A (re)joining device takes part from the next round."""
        self.devices[device.device_id] = device
        self.active.add(device.device_id)

    def _batch(self, idx: torch.Tensor) -> dict:
        return {"x": self.x[idx], "y": self.y[idx]}

    def _checkpoint(self) -> None:
        state = {"round": self.round, "pool": self.pool.state(), "active": sorted(self.active),
                 "last_chunk": {d: list(v) for d, v in self.last_chunk.items()}}
        self.log.checkpoint(self.round, self.weights, state)
        self.log.event("checkpoint", round=self.round)

    def _round(self) -> dict:
        cfg, b = self.cfg, self.cfg.batch_size
        self.round += 1
        r, hyper = self.round, {"lr": cfg.lr}
        deadline = cfg.deadline_factor * cfg.target_seconds
        self.log.event("round_start", round=r, epoch=self.pool.epoch, devices=sorted(self.active))
        results = []
        for did in sorted(self.active):
            dev, chunk_idx = self.devices[did], None
            probe_idx = self.pool.take(b)
            try:
                p = dev.probe(r, self.ir, self.weights, self._batch(probe_idx), hyper)
                self.log.event("probe", device=did, samples=probe_idx.tolist(), loss=p.loss, seconds=p.seconds)
                if p.seconds > deadline:
                    raise _MissedDeadline()
                fixed, per = ((cfg.fixed_s, cfg.per_sample_s) if cfg.timing_override
                              else fit_timing((b, p.seconds), self.last_chunk.get(did)))
                # the chunk fills the time left after the probe; deterministic mode uses the predicted probe time
                probe_s = fixed + per * b if cfg.timing_override else p.seconds
                rows = chunk_rows(fixed, per, cfg.target_seconds - probe_s, b)
                chunk_idx = self.pool.take(rows)
                self.log.event("job", device=did, samples=chunk_idx.tolist(), steps=rows // b)
                t = dev.train(r, self._batch(chunk_idx), hyper)
                if p.seconds + t.seconds > deadline:
                    raise _MissedDeadline()
                self.log.event("result", device=did, samples_trained=t.samples, losses=t.losses, seconds=t.seconds)
                self.last_chunk[did] = (rows, t.seconds)
                results.append(Result(did, t.weights, t.samples, t.losses))
            except (DeviceDropped, _MissedDeadline) as e:
                served = probe_idx if chunk_idx is None else torch.cat([probe_idx, chunk_idx])
                self.pool.give_back(served)  # its samples are served next
                self.active.discard(did)
                self.log.event("dropped", device=did, reason="deadline" if isinstance(e, _MissedDeadline) else "dropped",
                               phase="probe" if chunk_idx is None else "train")
        self.weights = self.strategy.combine(self.weights, results)
        metrics = evaluate(self.model, self.loss_fn, self.weights, self.test_x, self.test_y)
        self.log.event("eval", round=r, **metrics)
        if r % cfg.checkpoint_every == 0:
            self._checkpoint()
        return metrics

    def run(self) -> RunSummary:
        try:
            return self._run()
        finally:
            self.log.close()  # also on a crash, so the run folder isn't left locked (Windows)

    def _run(self) -> RunSummary:
        cfg = self.cfg
        metrics = evaluate(self.model, self.loss_fn, self.weights, self.test_x, self.test_y)
        self.log.event("run_start", round=self.round, devices=sorted(self.active))
        while True:
            if self.round >= cfg.max_rounds:
                stopped_by = "max_rounds"
                break
            if len(self.active) < cfg.min_devices:
                # shortcut: in-process runs can't gain devices mid-run, so a pause ends the run; 3b waits instead
                self.log.event("paused", round=self.round, devices=sorted(self.active))
                stopped_by = "no_devices"
                break
            metrics = self._round()
            if cfg.target_accuracy > 0 and metrics["accuracy"] >= cfg.target_accuracy:
                stopped_by = "target_accuracy"
                break
            if self._stop:
                stopped_by = "stop"
                break
        if self.round % cfg.checkpoint_every != 0:  # the final checkpoint is always written
            self._checkpoint()
        self.log.event("run_end", round=self.round, stopped_by=stopped_by, **metrics)
        return RunSummary(self.round, metrics["accuracy"], metrics["loss"], stopped_by, self.log.dir)
