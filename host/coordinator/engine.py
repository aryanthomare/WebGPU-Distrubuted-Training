"""M7 core: the round loop (probe -> size -> train -> average) and the run lifecycle.
A device is anything with device_id, async probe()/train() (raising DeviceDropped) and optionally `alive`:
SimDevice in-process, NetDevice over the network."""
import asyncio
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from host.coordinator.evaluate import evaluate
from host.coordinator.netdevice import StartSet
from host.coordinator.simclock import VirtualClockLoop, offload
from host.coordinator.sim import DeviceDropped
from host.coordinator.sizing import chunk_rows, first_round, fit_timing
from host.coordinator.strategy import Result, make_strategy
from host.coordinator.verify import check
from host.data import SamplePool, split_by_position, split_train_test
from host.experiments.config import RunConfig, _check_held_out, _check_weights, buffer_size, lr_at, optimizer_spec
from host.experiments.runlog import RunLog, load_optimizer
from host.exporter import export
from host.models import MODELS
from host.transfer import start_weights


@dataclass
class RunSummary:
    rounds: int
    accuracy: float
    loss: float
    stopped_by: str  # "max_rounds" | "target_accuracy" | "target_loss" | "patience" | "stop" | "no_devices"
    run_dir: Path
    best_round: int = 0
    best_loss: float = float("nan")  # test loss at the best round


STOP_FIELDS = {"max_rounds", "target_accuracy", "target_loss", "patience"}  # may change on resume (e.g. to extend a run)
CHECK_FIELDS = {"verify_steps", "verify_every", "quick_checks", "verify_tolerance", "bf16_verify_steps", "bf16_verify_tolerance",
                "round_tolerance"}  # only read
RESUME_FREE = STOP_FIELDS | CHECK_FIELDS | {"port", "min_devices"}  # the only fields allowed to differ on resume


def decision(metrics: dict) -> tuple[float, float]:
    """(loss, accuracy) that best round, stopping and targets read: validation when there is a validation set."""
    if "val_loss" in metrics:
        return metrics["val_loss"], metrics["val_accuracy"]
    return metrics["loss"], metrics["accuracy"]


def better(loss: float, best: float | None) -> bool:
    """Whether loss beats the best so far: a NaN (diverged) never does, and anything beats a NaN best."""
    if loss != loss:
        return False
    return best is None or best != best or loss < best


def _check_resume_config(cfg: RunConfig, run_dir: Path) -> None:
    saved = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    default = asdict(RunConfig())  # a key an older run folder lacks had its default then
    changed = [k for k, v in asdict(cfg).items() if k not in RESUME_FREE and saved.get(k, default[k]) != v]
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
    val_idx: torch.Tensor  # empty when val_fraction is 0
    test_idx: torch.Tensor
    ir: dict
    weights: dict[str, torch.Tensor]
    consts: dict[str, torch.Tensor]  # model buffers: sent with the weights, never averaged or checkpointed
    stats: list[str]  # the weights that are running statistics (BatchNorm): averaged, never optimized


def build_run(cfg: RunConfig) -> RunSetup:
    _check_held_out(cfg)  # also for configs built in code, which skip load_config
    _check_weights(cfg)
    model_fn, loss_fn, data_fn = MODELS[cfg.model]
    model = model_fn(cfg.seed, cfg.dropout) if cfg.dropout else model_fn(cfg.seed)
    if cfg.window_stride:  # overlapping text windows: split by position so no test text is trained on
        x, y, pos = data_fn(cfg.window_stride)
        train_idx, val_idx, test_idx = split_by_position(pos, x.shape[1], cfg.test_fraction, cfg.val_fraction)
    else:
        x, y = data_fn()
        train_idx, val_idx, test_idx = split_train_test(len(x), cfg.test_fraction, cfg.seed, cfg.val_fraction)
    if cfg.val_fraction > 0 and len(val_idx) == 0:
        raise ValueError(f"val_fraction {cfg.val_fraction} leaves no validation rows")
    b = cfg.batch_size
    res = export(model, loss_fn, x[train_idx[:b]], y[train_idx[:b]], optimizer=optimizer_spec(cfg))
    model.eval()  # traced in training mode (dropout on); the host's evaluation runs with dropout off
    return RunSetup(model, loss_fn, x, y, train_idx, val_idx, test_idx, res.ir, res.weights, res.consts, res.stats)


def job_seed(run_seed: int, n: int, device: str) -> int:
    """The dropout seed (int32) of round n (async: job n) on a device: a different mask stream for every job."""
    return int.from_bytes(hashlib.sha256(f"{run_seed}/{n}/{device}".encode()).digest()[:4], "little", signed=True)


@dataclass
class Work:
    """What a device did in one round, as a check needs it."""
    job: int  # the round, or the job number in async mode: its lr and dropout seed come from it
    device: str
    start: dict  # the params + consts it started from
    probe: torch.Tensor  # sample indices
    chunk: torch.Tensor
    probe_loss: float
    losses: list[float]  # every job step's
    weights: dict  # what it trained to (start + change in float16 runs)


class Coordinator:
    def __init__(self, cfg: RunConfig, devices: list, runs_root: Path, resume_from: Path | None = None,
                 wait_for_devices: bool = False, on_state=None):
        """resume_from: an earlier run folder; continue from its latest checkpoint, logging into the same folder.
        wait_for_devices: with too few devices, wait for joins (network) instead of ending the run (in-process).
        on_state(state, round): called on every run-state change (waiting/running/paused/stopping/done)."""
        self.cfg = cfg
        setup = build_run(cfg)
        self.model, self.loss_fn, self.x, self.y = setup.model, setup.loss_fn, setup.x, setup.y
        self.ir, self.weights, self.consts = setup.ir, setup.weights, setup.consts
        self.half = cfg.weights == "float16"  # devices get float16 weights and send back their change
        self.compress = cfg.compress_uploads  # ... gzipped (protocol 5)
        if self.half:
            start_weights(self.weights)  # weights float16 can't hold are refused now, not in round 1
        self.test_x, self.test_y = self.x[setup.test_idx], self.y[setup.test_idx]
        self.val_x, self.val_y = (self.x[setup.val_idx], self.y[setup.val_idx]) if len(setup.val_idx) else (None, None)
        self.pool = SamplePool(setup.train_idx, cfg.seed)
        self.strategy = make_strategy(cfg, setup.stats)
        self.devices = {d.device_id: d for d in devices}
        self.active = set(self.devices)
        self.last_chunk: dict[str, tuple[int, float]] = {}  # device -> (rows, seconds) of its previous chunk
        self.round = 0
        self.best: dict | None = None  # {"round", **metrics} of the best round so far (checkpoints/best.json)
        self.checkpoint_round: int | None = None  # round of the latest checkpoint (a dashboard's Continue needs one)
        self.wait_for_devices = wait_for_devices
        self.on_state = on_state
        self.state: str | None = None
        self._stop = False
        self._wake = asyncio.Event()  # set by join() and stop() to end a wait for devices
        self._checked: set[str] = set()  # devices whose join check is requested
        self._checks: set[asyncio.Task] = set()  # checks queued or running
        self._verifier: ThreadPoolExecutor | None = None
        self._scoring: asyncio.Task | None = None  # the latest round's evaluation, running while the next one trains
        self._unscored: tuple[int, dict] | None = None  # (round, weights) whose evaluation hasn't started
        self._metrics: dict = {}  # the latest evaluation read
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
            self.checkpoint_round = self.round
            self.pool = SamplePool.from_state(setup.train_idx, cfg.seed, state["pool"])
            self.last_chunk = {d: tuple(v) for d, v in state["last_chunk"].items()}
            self.strategy.load_state(load_optimizer(resume_from, self.round), state.get("server_steps", 0))
            found_best = RunLog.read_best(resume_from)
            self.best = found_best[2] if found_best else None
            self.log.event("run_resumed", round=self.round, devices=sorted(self.active))

    def _set_state(self, state: str) -> None:
        if state != self.state:
            self.state = state
            if self.on_state:
                self.on_state(state, self.round)

    def stop(self) -> None:
        """Finish the current round, then stop (also ends a wait for devices)."""
        self._stop = True
        self._set_state("stopping")
        self._wake.set()

    def set_min_devices(self, n: int) -> None:
        """Devices needed, set from the dashboard: a waiting run starts once that many are in; a running one pauses
        at the end of its round if fewer are. An async run keeps the buffer it started with."""
        was = self.cfg.min_devices
        self.cfg = replace(self.cfg, min_devices=n, buffer=buffer_size(self.cfg))
        self.log.event("min_devices", round=self.round, value=n, was=was)
        self._wake.set()

    def join(self, device) -> None:
        """A (re)joining device takes part from the next round."""
        self.devices[device.device_id] = device
        self.active.add(device.device_id)
        info = {k: getattr(device, k) for k in ("name", "gpu", "platform", "matmul_inputs") if hasattr(device, k)}
        self.log.event("joined", device=device.device_id, round=self.round, **info)
        self._wake.set()

    def leave(self, device) -> None:
        """A device disconnected. Ignored if a newer connection with the same ID has already joined."""
        did = device.device_id
        if self.devices.get(did) is device:
            self.active.discard(did)
            self.log.event("left", device=did, round=self.round)

    def _start(self) -> StartSet:
        """The weights devices get now (also what verification replays): float16 runs round the params through
        float16; consts are sent as they are. A new set each call: network devices encode it once and share it."""
        return StartSet({**(start_weights(self.weights) if self.half else self.weights), **self.consts})

    def _moved(self, t) -> dict:
        """A device's result as full weights: the master plus its change in float16 runs, else its weights."""
        return t.weights if t.change is None else {k: self.weights[k] + t.change[k] for k in self.weights}

    def _batch(self, idx: torch.Tensor) -> dict:
        return {"x": self.x[idx], "y": self.y[idx]}

    def _note(self, rnd: int, weights: dict, metrics: dict) -> None:
        """Keep round rnd's weights if its loss (validation when there is a validation set) is the best so far."""
        if self.best is not None and not better(decision(metrics)[0], decision(self.best)[0]):
            return
        self.best = {"round": rnd, **metrics}
        self.log.best(rnd, weights, metrics)
        self.log.event("best", round=rnd, **metrics)

    def _target_reached(self, rnd: int, metrics: dict) -> str | None:
        """Why the run should stop after round rnd's evaluation, if a target or patience says so."""
        cfg = self.cfg
        loss, accuracy = decision(metrics)
        if cfg.target_accuracy > 0 and accuracy >= cfg.target_accuracy:
            return "target_accuracy"
        if cfg.target_loss > 0 and loss <= cfg.target_loss:
            return "target_loss"
        if cfg.patience > 0 and rnd - self.best["round"] >= cfg.patience:
            return "patience"
        return None

    def _best_fields(self) -> dict:
        return {"best_round": self.best["round"], "best_loss": self.best["loss"]}

    def _checkpoint(self) -> None:
        state = {"round": self.round, "pool": self._pool_state(), "active": sorted(self.active),
                 "last_chunk": {d: list(v) for d, v in self.last_chunk.items()}, "server_steps": self.strategy.steps}
        self.log.checkpoint(self.round, self.weights, state, optimizer=self.strategy.state())
        self.checkpoint_round = self.round
        self.log.event("checkpoint", round=self.round)

    def _rows_for(self, did: str, p, deadline: float) -> int:
        """Chunk rows for one device after its probe `p`: fills target_seconds (assumptions.md, sizing model)."""
        cfg, b = self.cfg, self.cfg.batch_size
        last = None if cfg.timing_override else self.last_chunk.get(did)
        first = None if cfg.timing_override or last else first_round(b, p.gpu_ms, cfg.target_seconds, p.seconds,
                                                                     deadline)
        if first:  # a device's first chunk: sized from the probe's GPU time
            fixed, per, budget = first
        else:
            fixed, per = (cfg.fixed_s, cfg.per_sample_s) if cfg.timing_override else fit_timing((b, p.seconds), last)
            # the chunk fills the time left after the probe; deterministic mode uses the predicted probe time
            budget = cfg.target_seconds - (fixed + per * b if cfg.timing_override else p.seconds)
        return chunk_rows(fixed, per, budget, b, last)

    def keep_from(self, rnd: int) -> int:
        """The oldest round whose bulk objects the host must still serve, given the newest (ObjectStore)."""
        return rnd - 1

    def _pool_state(self) -> dict:
        return self.pool.state()

    @staticmethod
    async def _phase(call, timeout: float):
        """Run one device phase under the host-side deadline. Returns its result, or the drop reason."""
        try:
            return await asyncio.wait_for(call(), timeout)
        except TimeoutError:
            return "deadline"
        except DeviceDropped:
            return "dropped"

    def _drop(self, did: str, dev, reason: str, phase: str, served: torch.Tensor) -> None:
        self.pool.give_back(served)  # its samples are served next
        # a still-connected device takes part again next round; a newer connection with this ID is left alone
        if not getattr(dev, "alive", False) and self.devices.get(did) is dev:
            self.active.discard(did)
        self.log.event("dropped", device=did, reason=reason, phase=phase)

    def _log_verify(self, n: int, w: Work, level: str, fields: dict) -> None:
        self.log.event("verify", round=n, device=w.device, level=level, **fields)

    async def _check(self, n: int, w: Work, level: str, steps: int) -> None:
        """On the verify worker (it can take longer than a round); the event is logged on the event loop."""
        cfg, inputs = self.cfg, getattr(self.devices.get(w.device), "matmul_inputs", "float32")
        tolerance = cfg.verify_tolerance
        if inputs == "bfloat16":  # docs/assumptions.md, "Live verification"
            steps, tolerance = min(steps, cfg.bf16_verify_steps), cfg.bf16_verify_tolerance
        rows = (steps - 1) * cfg.batch_size
        weights = w.weights if len(w.chunk) <= rows else None  # comparable only when the whole round is replayed
        try:
            fields = await offload(self._verifier, check, self.ir, w.start, self._batch(w.probe),
                                   self._batch(w.chunk[:rows]), self.hyper_for(w.job, w.device, lr_at(cfg, w.job)),
                                   w.probe_loss, w.losses, steps, tolerance, cfg.round_tolerance,
                                   weights, self.half, inputs)
        except Exception:  # a failed check is a failed verification, never the end of the run
            fields = {"steps": min(steps, 1 + len(w.chunk) // cfg.batch_size), "error": None, "ok": False}
        self._log_verify(n, w, level, fields)

    def _request_checks(self, n: int, works: list[Work], periodic: bool = True) -> None:
        """Queue the checks due for round (async: version) n's results: each device's first, one device in rotation
        every verify_every rounds, and with quick_checks every device. A result picked by several is checked once, as
        the first of these. Nothing waits for a check but the end of the run."""
        cfg, k = self.cfg, self.cfg.verify_every
        ids = sorted({w.device for w in works})
        turn = ids[(n // k) % len(ids)] if periodic and ids and k and n % k == 0 else None
        for w in sorted(works, key=lambda w: w.device):
            if w.device not in self._checked:
                self._checked.add(w.device)
                level, steps = "join", cfg.verify_steps
            elif w.device == turn:
                level, steps = "periodic", cfg.verify_steps
            elif cfg.quick_checks:
                level, steps = "quick", 2
            else:
                continue
            if w.device == turn:
                turn = None  # async: a device can have several results in one update
            if 1 + len(w.chunk) // cfg.batch_size > steps:
                w = replace(w, weights=None)  # not compared: don't hold them while the check waits its turn
            # shortcut: one worker and an unbounded queue; quick_checks slower than a round pile up (each holds its
            # round's start weights), so add workers or skip checks when that happens
            task = asyncio.create_task(self._check(n, w, level, steps))
            self._checks.add(task)
            task.add_done_callback(self._checks.discard)

    def hyper_for(self, n: int, did: str, lr: float) -> dict:
        """A job's hyper object: the lr, plus the device's dropout seed when the graph has one (version 4)."""
        if any(i["role"] == "hyper" and i["hyper_name"] == "seed" for i in self.ir["inputs"]):
            return {"lr": lr, "seed": job_seed(self.cfg.seed, n, did)}
        return {"lr": lr}

    async def _round(self) -> None:
        """One round, up to its averaged weights and the checkpoint when one is due."""
        cfg, b = self.cfg, self.cfg.batch_size
        self.round += 1
        r = self.round
        lr = lr_at(cfg, r)
        hyper = {did: self.hyper_for(r, did, lr) for did in self.active}  # per device: its own dropout seed
        start = self._start()  # what devices get this round (also what verification replays)
        deadline = cfg.deadline_factor * cfg.target_seconds
        self._set_state("running")
        ids = sorted(self.active)
        devs = {did: self.devices[did] for did in ids}  # this round's connections, even if one rejoins mid-round
        self.log.event("round_start", round=r, epoch=self.pool.epoch, devices=ids, lr=lr)

        # probe every device at once; probe samples are taken in device-ID order
        probe_idx = {did: self.pool.take(b) for did in ids}
        probes, chunk_idx, trained = {}, {}, {}

        async def probe_one(did):  # each probe is logged as its device answers (the dashboard's live map)
            p = await self._phase(lambda: devs[did].probe(
                r, self.ir, start, self._batch(probe_idx[did]), hyper[did], half=self.half), deadline)
            self._start_scoring()  # the round's weights are packed and sent: an evaluation no longer slows that down
            if isinstance(p, str):
                return self._drop(did, devs[did], p, "probe", probe_idx[did])
            self.log.event("probe", device=did, samples=probe_idx[did], loss=p.loss, seconds=p.seconds,
                           gpu_ms=p.gpu_ms, **({"matmul": p.matmul} if p.matmul else {}),
                           **({"seed": hyper[did]["seed"]} if "seed" in hyper[did] else {}))
            if p.seconds > deadline:
                return self._drop(did, devs[did], "deadline", "probe", probe_idx[did])
            probes[did] = p

        async def train_one(did):
            rows = self._rows_for(did, probes[did], deadline)
            chunk_idx[did] = self.pool.take(rows)
            self.log.event("job", device=did, samples=chunk_idx[did], steps=rows // b)
            trained[did] = await self._phase(lambda: devs[did].train(
                r, self._batch(chunk_idx[did]), hyper[did], change=self.half, compress=self.compress), deadline)

        async def probe_and_train(did):
            await probe_one(did)
            if did in probes:
                await train_one(did)

        if cfg.timing_override:  # deterministic mode: chunks taken in device-ID order, so once every probe is over
            await asyncio.gather(*(probe_one(did) for did in ids))
            await asyncio.gather(*(train_one(did) for did in ids if did in probes))
        else:  # a fast device doesn't wait for a slow one's probe; the log records who got which samples
            await asyncio.gather(*(probe_and_train(did) for did in ids))
        results, works = [], []
        for did in (did for did in ids if did in trained):
            t = trained[did]
            served = torch.cat([probe_idx[did], chunk_idx[did]])
            if isinstance(t, str):
                self._drop(did, devs[did], t, "train", served)
                continue
            if probes[did].seconds + t.seconds > deadline:
                self._drop(did, devs[did], "deadline", "train", served)
                continue
            self.log.event("result", device=did, samples_trained=t.samples, losses=t.losses, seconds=t.seconds,
                           gpu_ms=t.gpu_ms)
            self.last_chunk[did] = (len(chunk_idx[did]), t.seconds)
            results.append(Result(did, self._moved(t), t.samples, t.losses))
            works.append(Work(r, did, start, probe_idx[did], chunk_idx[did], probes[did].loss, t.losses, t.weights))

        self._request_checks(r, works)
        self.weights = self.strategy.combine(self.weights, results)
        if r % cfg.checkpoint_every == 0:
            self._checkpoint()

    async def _score(self, rnd: int, weights: dict) -> tuple[int, dict]:
        """Evaluate round rnd's weights: log it, keep them if they are the best."""
        metrics = await self._evaluate(weights)
        self.log.event("eval", round=rnd, **metrics)
        self._note(rnd, weights, metrics)
        return rnd, metrics

    def _start_scoring(self) -> None:
        """Start evaluating the latest round's weights, unless that has started or there is no such round."""
        if self._unscored is not None:
            self._scoring, self._unscored = asyncio.create_task(self._score(*self._unscored)), None

    async def _settle(self) -> str | None:
        """Read the latest round's evaluation, starting it if need be and waiting for it. Returns why the run should
        stop, if its metrics say so (None also when there is nothing to read)."""
        self._start_scoring()
        if self._scoring is None:
            return None
        rnd, self._metrics = await self._scoring
        self._scoring = None
        return self._target_reached(rnd, self._metrics)

    async def _evaluate(self, weights: dict) -> dict:
        """Test-set loss and accuracy, plus val_loss and val_accuracy when there is a validation set; off the event
        loop, so heartbeats keep going."""
        metrics = await offload(None, evaluate, self.model, self.loss_fn, weights, self.test_x, self.test_y)
        if self.val_x is not None:
            val = await offload(None, evaluate, self.model, self.loss_fn, weights, self.val_x, self.val_y)
            metrics |= {"val_loss": val["loss"], "val_accuracy": val["accuracy"]}
        return metrics

    def run(self) -> RunSummary:
        return asyncio.run(self.run_async())

    async def run_async(self) -> RunSummary:
        self._verifier = ThreadPoolExecutor(max_workers=1, thread_name_prefix="verify")
        try:
            return await self._run()
        except asyncio.CancelledError:  # force stop: the run is abandoned, but devices and dashboards hear it ended
            self._set_state("done")
            raise
        finally:
            self._verifier.shutdown(wait=False, cancel_futures=True)
            if self._scoring is not None:  # a crash or force stop: nothing is written once the log is closed
                self._scoring.cancel()
            self.log.close()  # also on a crash, so the run folder isn't left locked (Windows)

    async def _run(self) -> RunSummary:
        cfg = self.cfg
        self._metrics = await self._evaluate(self.weights)
        self.log.event("run_start", round=self.round, devices=sorted(self.active))
        self._note(self.round, self.weights, self._metrics)
        while True:
            if self.round >= cfg.max_rounds:
                stopped_by = "max_rounds"
                break
            if len(self.active) < self.cfg.min_devices:  # self.cfg: the dashboard can change it mid-run
                stopped_by = await self._settle()  # a run that met its target ends instead of waiting for devices
                if stopped_by:
                    break
                self.log.event("paused", round=self.round, devices=sorted(self.active), need=self.cfg.min_devices)
                if not self.wait_for_devices:  # in-process runs can't gain devices mid-run
                    stopped_by = "no_devices"
                    break
                if not self._stop:
                    self._set_state("waiting" if self.round == 0 else "paused")
                while len(self.active) < self.cfg.min_devices and not self._stop:
                    self._wake.clear()
                    await self._wake.wait()
                if self._stop:
                    stopped_by = "stop"
                    break
                continue
            await self._round()
            stopped_by = await self._settle()  # the round before's evaluation: a target stops the run a round late
            self._unscored = (self.round, self.weights)  # evaluated once the next round's weights are out
            if isinstance(asyncio.get_running_loop(), VirtualClockLoop):  # simulated runs stop at the round that got there
                stopped_by = stopped_by or await self._settle()
            if stopped_by:
                break
            if self._stop:
                stopped_by = "stop"
                break
        last = await self._settle()  # the final weights' evaluation
        if stopped_by in ("max_rounds", "stop", "no_devices"):
            stopped_by = last or stopped_by
        if self.round % cfg.checkpoint_every != 0:  # the final checkpoint is always written
            self._checkpoint()
        await asyncio.gather(*self._checks)  # every verify event lands in the log before run_end
        self.log.event("run_end", round=self.round, stopped_by=stopped_by, **self._metrics, **self._best_fields())
        self._set_state("done")
        return RunSummary(self.round, self._metrics["accuracy"], self._metrics["loss"], stopped_by, self.log.dir,
                          **self._best_fields())
