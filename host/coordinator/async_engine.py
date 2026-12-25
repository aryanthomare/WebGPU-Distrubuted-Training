"""Asynchronous training (docs/superpowers/specs/2026-11-10-async-design.md): every device runs its own probe ->
train -> report loop; results are buffered and every `buffer` of them is applied through the strategy, each change
scaled by 1/sqrt(1 + staleness) (FedBuff). `round` is the version: the number of updates applied."""
import asyncio
import json
import math
from dataclasses import dataclass, replace

import torch

from host.coordinator.engine import Coordinator, RunSummary
from host.coordinator.simclock import offload
from host.coordinator.strategy import Result
from host.coordinator.verify import quick_check, verdict
from host.experiments.config import RunConfig, buffer_size


def staleness_weight(s: int) -> float:
    return 1 / math.sqrt(1 + s)


def make_coordinator(cfg: RunConfig, devices: list, runs_root, **kw) -> Coordinator:
    return (AsyncCoordinator if cfg.mode == "async" else Coordinator)(cfg, devices, runs_root, **kw)


@dataclass
class _Done:
    """A reported job waiting in the buffer."""
    job: int
    device: str
    version: int
    start: dict  # the start version's params + consts
    probe: torch.Tensor
    chunk: torch.Tensor
    weights: dict  # what the device trained to (start + change in float16 runs)
    samples: int
    losses: list
    change: dict | None = None  # float16 runs: the job's change, as the host decoded it


class AsyncCoordinator(Coordinator):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        if self.cfg.lr_schedule != "constant":  # load_config refuses it; this catches replace(cfg, mode="async")
            raise ValueError(f"lr_schedule = {self.cfg.lr_schedule!r} needs mode = \"sync\"")
        self.versions: dict[int, dict] = {}  # start weights of versions that unfinished jobs started from
        self._holds: dict[int, int] = {}  # version -> unfinished jobs started from it
        self._inflight: dict[int, torch.Tensor] = {}  # job -> its samples, until applied, dropped or discarded
        self._buffer: list[_Done] = []
        # device -> (job number, probe samples, chunk samples) of its next job, chosen while it trains the current
        # one so a network device can download them early (network design, section 4)
        self._reserved: dict[str, tuple[int, torch.Tensor, torch.Tensor]] = {}
        self._sending: set[asyncio.Task] = set()  # prefetch messages on their way
        self._loops: dict[str, asyncio.Task] = {}
        self._job = 0
        self._end: str | None = None  # why the run ends, once decided
        self._apply_lock = asyncio.Lock()
        if kw.get("resume_from") is not None:
            saved = json.loads((self.log.dir / "config.json").read_text(encoding="utf-8"))
            # min_devices may differ now; the run keeps the buffer it started with (spec/protocol.md, `min_devices`)
            self.cfg = replace(self.cfg, buffer=self.cfg.buffer or saved["min_devices"])
            # job numbers stay unique across the crashed attempt and this one
            lines = (self.log.dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
            self._job = max((json.loads(x).get("job", 0) for x in lines
                             if '"job_start"' in x or '"reserved"' in x), default=0)

    # ---- plumbing ----
    def leave(self, device) -> None:
        super().leave(device)
        self._wake.set()

    def _accepting(self) -> bool:
        return self._end is None and not self._stop and len(self.active) >= self.cfg.min_devices

    def _hold(self, v: int) -> dict:
        if v not in self.versions:
            self.versions[v] = self._start()
        self._holds[v] = self._holds.get(v, 0) + 1
        return self.versions[v]

    def _release(self, v: int) -> None:
        self._holds[v] -= 1
        if not self._holds[v]:
            del self._holds[v], self.versions[v]

    def keep_from(self, rnd: int) -> int:
        """Objects are tagged by job number: keep every unfinished job's (its parts download while it trains)."""
        return min(self._inflight, default=rnd)

    def _pool_state(self) -> dict:
        """Samples of unapplied jobs go back at the front, so a resumed run serves them again."""
        state = self.pool.state()
        pending = [i for idx in self._inflight.values() for i in idx.tolist()]
        return {**state, "remaining": pending + state["remaining"]}

    def _log_verify(self, job: int, did: str, level: str, steps: int, error: float) -> None:
        error, ok = verdict(error, self.cfg.verify_tolerance if level == "quick" else self.cfg.round_tolerance)
        self.log.event("verify", job=job, round=self.round, device=did, level=level, steps=steps, error=error, ok=ok)

    def _full(self, d: _Done, level: str) -> None:
        task = asyncio.create_task(self._full_check(d.job, d.device, level, d.start, d.probe, d.chunk, d.weights))
        self._checks.add(task)
        task.add_done_callback(self._checks.discard)

    def _drop_job(self, j: int, did: str, dev, reason: str, phase: str) -> None:
        self.pool.give_back(self._inflight.pop(j))
        if not getattr(dev, "alive", False) and self.devices.get(did) is dev:
            self.active.discard(did)
        self.log.event("dropped", job=j, device=did, reason=reason, phase=phase)

    def _discard(self, d: _Done, reason: str) -> None:
        self.pool.give_back(self._inflight.pop(d.job))
        self.log.event("discarded", job=d.job, device=d.device, reason=reason)

    # ---- one device ----
    async def _device_loop(self, did: str) -> None:
        dev = self.devices[did]
        try:
            while self._accepting() and self.devices.get(did) is dev and did in self.active:
                await self._one_job(did, dev)
        except asyncio.CancelledError:  # force stop: the run is abandoned, nothing more is logged
            self._reserved.pop(did, None)
            raise
        finally:
            if did in self._reserved:  # this device won't run its reserved job: its samples are served next
                nj = self._reserved.pop(did)[0]
                self.pool.give_back(self._inflight.pop(nj))
                self.log.event("discarded", job=nj, device=did, reason="unused_prefetch")
            self._wake.set()

    def _reserve_next(self, did: str, dev, p, deadline: float) -> None:
        """Choose the device's next job now (sized from this job's probe and its history) and tell the device, so
        it downloads that job's probe batch and first chunk part while it trains."""
        if not self._accepting() or not callable(getattr(dev, "prefetch", None)):
            return
        self._job += 1
        nj, b = self._job, self.cfg.batch_size
        probe_idx = self.pool.take(b)
        chunk_idx = self.pool.take(self._rows_for(did, p, deadline))
        self._inflight[nj] = torch.cat([probe_idx, chunk_idx])
        self._reserved[did] = (nj, probe_idx, chunk_idx)
        self.log.event("reserved", job=nj, device=did)

        async def send():
            try:
                await dev.prefetch(nj, self._batch(probe_idx), self._batch(chunk_idx))
            except Exception:  # the device is gone or slow: the job, if it runs, downloads its data as usual
                pass

        task = asyncio.ensure_future(send())
        self._sending.add(task)
        task.add_done_callback(self._sending.discard)

    async def _one_job(self, did: str, dev) -> None:
        cfg, b = self.cfg, self.cfg.batch_size
        reserved = self._reserved.pop(did, None)
        if reserved is None:
            self._job += 1
        j, v = reserved[0] if reserved else self._job, self.round
        hyper = self.hyper_for(j, did, cfg.lr)  # the job's own dropout seed, when the graph has one
        deadline = cfg.deadline_factor * cfg.target_seconds
        start = self._hold(v)
        try:
            self.log.event("job_start", job=j, device=did, round=v)
            if reserved:  # chosen (and prefetched) during the device's previous job
                _, probe_idx, chunk_idx = reserved
            else:
                probe_idx, chunk_idx = self.pool.take(b), None
                self._inflight[j] = probe_idx
            p = await self._phase(lambda: dev.probe(j, self.ir, start, self._batch(probe_idx), hyper,
                                                     half=self.half), deadline)
            if isinstance(p, str) or p.seconds > deadline:
                return self._drop_job(j, did, dev, p if isinstance(p, str) else "deadline", "probe")
            self.log.event("probe", job=j, device=did, samples=probe_idx, loss=p.loss, seconds=p.seconds,
                           gpu_ms=p.gpu_ms, **({"matmul": p.matmul} if p.matmul else {}),
                           **({"seed": hyper["seed"]} if "seed" in hyper else {}))
            if chunk_idx is None:
                chunk_idx = self.pool.take(self._rows_for(did, p, deadline))
                self._inflight[j] = torch.cat([probe_idx, chunk_idx])
            rows = len(chunk_idx)
            self.log.event("job", job=j, device=did, samples=chunk_idx, steps=rows // b)
            self._reserve_next(did, dev, p, deadline)
            t = await self._phase(lambda: dev.train(j, self._batch(chunk_idx), hyper, change=self.half, compress=self.compress), deadline)
            if isinstance(t, str):
                return self._drop_job(j, did, dev, t, "train")
            if p.seconds + t.seconds > deadline:
                return self._drop_job(j, did, dev, "deadline", "train")
            if self.devices.get(did) is not dev:  # a newer connection with this ID took over
                return self._drop_job(j, did, dev, "replaced", "train")
            self.log.event("result", job=j, device=did, samples_trained=t.samples, losses=t.losses,
                           seconds=t.seconds, gpu_ms=t.gpu_ms)
            self.last_chunk[did] = (rows, t.seconds)
            try:  # 2 M3 steps off the event loop; a failed check never ends the run
                error = await offload(None, quick_check, self.ir, start, self._batch(probe_idx),
                                      self._batch(chunk_idx[:b]), hyper, p.loss, t.losses[0])
            except Exception:
                error = float("nan")
            self._log_verify(j, did, "quick", 2, error)
            d = _Done(j, did, v, start, probe_idx, chunk_idx, t.weights, t.samples, t.losses, t.change)
            if did not in self._checked:
                self._checked.add(did)
                self._full(d, "join")
            if self._end is not None and self._end != "stop":
                return self._discard(d, "run_end")
            self._buffer.append(d)
        except BaseException:  # an unexpected error (or a force stop): the job's samples go back to the pool
            if j in self._inflight and not any(d.job == j for d in self._buffer):
                self.pool.give_back(self._inflight.pop(j))
            raise
        finally:
            self._release(v)
        if self._end is None:
            await self._apply(force=False)

    # ---- applying results ----
    async def _apply(self, force: bool) -> None:
        """Apply every `buffer` results (all of them when forced, at a stop), then evaluate and check targets."""
        k = buffer_size(self.cfg)
        if not force and len(self._buffer) < k:  # nothing to apply: this device's next job starts right away
            return
        async with self._apply_lock:
            while self._buffer and (force or len(self._buffer) >= k) and (force or self._end is None):
                take = len(self._buffer) if force else k
                done, self._buffer = self._buffer[:take], self._buffer[take:]
                self._combine(done)
                metrics = await self._evaluate()
                self._metrics = metrics
                self.log.event("eval", round=self.round, **metrics)
                self._note(metrics)
                kv = self.cfg.verify_every
                if kv and self.round % kv == 0:
                    ids = sorted({d.device for d in done})
                    pick = ids[(self.round // kv) % len(ids)]
                    self._full(next(d for d in done if d.device == pick), "periodic")
                if self.round % self.cfg.checkpoint_every == 0:
                    self._checkpoint()
                self._check_end(metrics)
                if force:
                    break

    def _combine(self, done: list[_Done]) -> None:
        g, results, jobs = self.weights, [], []
        for d in done:
            s = self.round - d.version
            w = staleness_weight(s)
            moved = {k: g[k] + w * (d.weights[k] - d.start[k] if d.change is None else d.change[k]) for k in g}
            results.append(Result(d.device, moved, d.samples, d.losses))
            jobs.append({"job": d.job, "device": d.device, "version": d.version, "staleness": s, "weight": w})
            del self._inflight[d.job]
        self.weights = self.strategy.combine(g, results)
        self.round += 1
        self.log.event("apply", round=self.round, jobs=jobs)

    def _check_end(self, metrics: dict) -> None:
        cfg = self.cfg
        if self._end is not None:
            return
        if self.round >= cfg.max_rounds:
            self._end = "max_rounds"
        else:
            self._end = self._target_reached(metrics)
        if self._end is not None:
            self._wake.set()

    # ---- the run ----
    async def _run(self) -> RunSummary:
        cfg = self.cfg
        self._metrics = await self._evaluate()
        self.log.event("run_start", round=self.round, devices=sorted(self.active), mode="async",
                       buffer=buffer_size(cfg))
        self._note(self._metrics)
        if self.round >= cfg.max_rounds:
            self._end = "max_rounds"
        paused = False
        while self._end is None:
            if self._stop:
                self._end = "stop"
                break
            for t in self._loops.values():  # a device loop that crashed ends the run, as a crash does in sync mode
                if t.done() and not t.cancelled() and t.exception() is not None:
                    for other in self._loops.values():
                        other.cancel()
                    raise t.exception()
            running = [t for t in self._loops.values() if not t.done()]
            if len(self.active) < self.cfg.min_devices:  # the dashboard can change it mid-run
                if not paused:
                    self.log.event("paused", round=self.round, devices=sorted(self.active), need=self.cfg.min_devices)
                    paused = True
                if not self.wait_for_devices and not running:  # in-process runs can't gain devices mid-run
                    self._end = "no_devices"
                    break
                self._set_state("waiting" if self.round == 0 else "paused")
            else:
                paused = False
                self._set_state("running")
                for did in sorted(self.active):
                    if did not in self._loops or self._loops[did].done():
                        self._loops[did] = asyncio.create_task(self._device_loop(did))
            self._wake.clear()
            try:
                await self._wake.wait()
            except asyncio.CancelledError:  # force stop: running jobs are abandoned
                for t in self._loops.values():
                    t.cancel()
                raise
        await asyncio.gather(*self._loops.values())  # jobs in flight finish (each under its deadline)
        for t in self._sending:  # prefetches for jobs that won't run: done before the next run reuses the devices
            t.cancel()
        await asyncio.gather(*self._sending, return_exceptions=True)
        if self._end in ("stop", "no_devices"):
            await self._apply(force=True)
        else:
            for d in self._buffer:
                self._discard(d, "run_end")
            self._buffer = []
        if self.checkpoint_round != self.round:  # the final checkpoint is always written
            self._checkpoint()
        await asyncio.gather(*self._checks)  # every verify event lands in the log before run_end
        m = self._metrics
        self.log.event("run_end", round=self.round, stopped_by=self._end, mode="async", buffer=buffer_size(cfg), **m,
                       **self._best_fields())
        self._set_state("done")
        return RunSummary(self.round, m["accuracy"], m["loss"], self._end, self.log.dir, **self._best_fields())
