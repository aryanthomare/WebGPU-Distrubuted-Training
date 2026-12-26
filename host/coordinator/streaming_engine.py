"""Streaming DiLoCo on simulated devices (docs/superpowers/specs/2026-11-17-streaming-diloco-design.md): every device
trains job after job from its own weights and optimizer state, never waiting for the host. Rounds run on a clock of
target_seconds; round r averages only weight group r mod F, and each device blends that group into its own weights
(merge_alpha) when it arrives. `round` is the number of rounds closed."""
import asyncio
from dataclasses import dataclass, field

import torch

from host.coordinator.engine import Coordinator, RunSummary, Work
from host.coordinator.groups import groups
from host.coordinator.sizing import chunk_rows, first_round, fit_timing
from host.coordinator.strategy import Result
from host.experiments.config import streaming_settings
from host.transfer import start_weights


@dataclass
class _Round:
    issued: set = field(default_factory=set)  # devices given a job for this round
    reported: set = field(default_factory=set)  # ... whose job has ended (result, drop or cut-off)
    results: list = field(default_factory=list)  # (device, TrainResult)
    last_upload: float | None = None  # virtual time of its last result


class StreamingCoordinator(Coordinator):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        try:
            if kw.get("wait_for_devices"):
                raise ValueError('mode = "streaming" runs on simulated devices only for now (python -m host.experiments.compare)')
            if self.cfg.lr_schedule != "constant":
                raise ValueError(f"lr_schedule = {self.cfg.lr_schedule!r} needs mode = \"sync\"")
            self.fragments, self.alpha = streaming_settings(self.cfg)
            self.groups = groups(self.weights, self.fragments)
        except Exception:
            self.log.close()
            raise
        self._rounds: dict[int, _Round] = {}  # rounds not closed yet
        self._inflight: dict[tuple[int, str], torch.Tensor] = {}  # (round, device) -> samples, until closed or dropped
        self._loops: dict[str, asyncio.Task] = {}
        self._ready: dict[str, int] = {}  # device -> the round its download held (it has weights to train)
        self._last: dict[str, int] = {}  # device -> the round of its latest job
        self._probed: dict[str, tuple[int, float]] = {}  # device -> (rows, seconds) of its probe, until the next fit
        self._uploads: dict[int, float] = {}  # closed round -> time of its last result (merge delays)
        self._reported = asyncio.Event()
        self._end: str | None = None
        self._t0 = 0.0
        self._r0 = self.round

    # ---- the round clock ----
    def _start_of(self, r: int) -> float:
        return self._t0 + (r - self._r0 - 1) * self.cfg.target_seconds

    def _due(self, r: int) -> float:
        return self._t0 + (r - self._r0) * self.cfg.target_seconds

    def _next_round(self, did: str, now: float) -> int | None:
        """The earliest round after the device's last (and after every closed one) whose end is at least half a
        round away; None past max_rounds."""
        r = max(self._last.get(did, self.round), self.round) + 1
        while self._due(r) - now < self.cfg.target_seconds / 2 - 1e-9:
            r += 1
        return r if r <= self.cfg.max_rounds else None

    def _round(self, r: int) -> _Round:
        if r not in self._rounds:
            self._rounds[r] = _Round()
            self.log.event("round_start", round=r, epoch=self.pool.epoch, lr=self.cfg.lr)
        return self._rounds[r]

    def _rows(self, did: str, p, time_left: float) -> int:
        """Rows for a job that should end time_left from now: from the device's last job, else from its probe."""
        cfg, b = self.cfg, self.cfg.batch_size
        if cfg.timing_override:
            return chunk_rows(cfg.fixed_s, cfg.per_sample_s, time_left, b)
        last = self.last_chunk.get(did)
        if last and did in self._probed:  # the job after a download, whose time held the download's fixed costs
            _, per = fit_timing(self._probed.pop(did), last)
            return chunk_rows(0.0, per, time_left, b)
        if last:
            return chunk_rows(0.0, last[1] / last[0], time_left, b, last)
        first = first_round(b, p.gpu_ms, time_left)
        if first:
            fixed, per, budget = first
            return chunk_rows(fixed, per, budget, b)
        return chunk_rows(0.0, p.seconds / b, time_left, b)

    def _pool_state(self) -> dict:
        """Samples of jobs not averaged yet go back at the front, so a resumed run serves them again."""
        state = self.pool.state()
        pending = [i for idx in self._inflight.values() for i in idx.tolist()]
        return {**state, "remaining": pending + state["remaining"]}

    # ---- one device ----
    async def _device_loop(self, did: str) -> None:
        dev, loop = self.devices[did], asyncio.get_running_loop()
        try:
            while self._end is None and self.devices.get(did) is dev and did in self.active:
                r = self._next_round(did, loop.time())
                if r is None:
                    break
                await self._one_job(did, dev, r)
        finally:
            self._wake.set()

    async def _one_job(self, did: str, dev, r: int) -> None:
        cfg, b, loop = self.cfg, self.cfg.batch_size, asyncio.get_running_loop()
        rnd = self._round(r)
        rnd.issued.add(did)
        self._last[did] = r
        hyper = self.hyper_for(r, did, cfg.lr)
        g = r % self.fragments
        first = did not in self._ready
        p = start = probe_idx = None
        try:
            if first:  # the device downloads the global model and runs the probe step
                start, held = self._start(), self.round
                probe_idx = self.pool.take(b)
                self._inflight[(r, did)] = probe_idx
                p = await self._phase(lambda: dev.probe(r, self.ir, start, self._batch(probe_idx), hyper,
                                                         half=self.half), None)
                if isinstance(p, str):
                    return self._drop(r, did, p, "probe")
                self._ready[did] = held
                self._probed[did] = (b, p.seconds)
                self.log.event("probe", round=r, device=did, samples=probe_idx, loss=p.loss, seconds=p.seconds,
                               gpu_ms=p.gpu_ms, **({"seed": hyper["seed"]} if "seed" in hyper else {}))
            chunk_idx = self.pool.take(self._rows(did, p, self._due(r) - loop.time()))
            served = chunk_idx if probe_idx is None else torch.cat([probe_idx, chunk_idx])
            self._inflight[(r, did)] = served
            self.log.event("job", round=r, device=did, samples=chunk_idx, steps=len(chunk_idx) // b)
            t = await self._phase(lambda: dev.stream(r, self._batch(chunk_idx), hyper, self.groups[g],
                                                      change=self.half), None)
            if isinstance(t, str):
                return self._drop(r, did, t, "train")
            now = loop.time()
            self.log.event("result", round=r, device=did, group=g, samples_trained=t.samples, losses=t.losses,
                           seconds=t.seconds, gpu_ms=t.gpu_ms)
            for m in t.merges or []:
                self.log.event("merge", round=m["round"], group=m["round"] % self.fragments, device=did,
                               step=m["step"], delay_s=round(m["t"] - self._uploads[m["round"]], 6))
            self.last_chunk[did] = (len(chunk_idx), t.seconds)
            rnd.results.append((did, t))
            rnd.last_upload = now
            if first:
                self._request_checks(r, [Work(r, did, start, probe_idx, chunk_idx, p.loss, t.losses, None)],
                                     periodic=False)
        finally:
            rnd.reported.add(did)
            self._reported.set()

    def _drop(self, r: int, did: str, reason: str, phase: str) -> None:
        self.pool.give_back(self._inflight.pop((r, did)))
        self.log.event("dropped", round=r, device=did, reason=reason, phase=phase)

    # ---- closing rounds ----
    async def _close_rounds(self) -> None:
        loop = asyncio.get_running_loop()
        while self._end is None:
            r = self.round + 1
            await asyncio.sleep(max(0.0, self._due(r) - loop.time()))
            rnd = self._round(r)
            while not rnd.issued <= rnd.reported:
                self._reported.clear()
                await self._reported.wait()
            await self._close(r, self._rounds.pop(r))

    async def _close(self, r: int, rnd: _Round) -> None:
        group = self.groups[r % self.fragments]
        results = [Result(did, {k: t.weights[k] for k in group}, t.samples, t.losses)
                   for did, t in sorted(rnd.results, key=lambda x: x[0])]
        if results:
            self.weights = {**self.weights, **self.strategy.combine({k: self.weights[k] for k in group}, results)}
        for did, _ in rnd.results:
            del self._inflight[(r, did)]
        self.round = r
        self._uploads[r] = rnd.last_upload
        self._metrics = await self._evaluate(self.weights)
        self.log.event("eval", round=r, **self._metrics)
        self._note(r, self.weights, self._metrics)
        end = "max_rounds" if r >= self.cfg.max_rounds else self._target_reached(r, self._metrics)
        if r % self.cfg.checkpoint_every == 0:
            self._checkpoint()
        if not end and self._stop:
            end = "stop"
        if results:  # every device whose download is older than this round blends the group in
            sent = start_weights({k: self.weights[k] for k in group}) if self.half else \
                {k: self.weights[k] for k in group}
            for did in sorted(self.active):
                if self._ready.get(did, r) < r:
                    self.devices[did].merge(r, sent, self.alpha)
        if end:
            self._end = end
            self._wake.set()

    # ---- the run ----
    async def _run(self) -> RunSummary:
        cfg, loop = self.cfg, asyncio.get_running_loop()
        self._metrics = await self._evaluate(self.weights)
        self.log.event("run_start", round=self.round, devices=sorted(self.active), mode="streaming",
                       fragments=self.fragments, merge_alpha=self.alpha)
        self._note(self.round, self.weights, self._metrics)
        if self.round >= cfg.max_rounds:
            self._end = "max_rounds"
        self._t0, self._r0 = loop.time(), self.round
        self._set_state("running")
        closer = asyncio.create_task(self._close_rounds())
        try:
            while self._end is None:
                for t in [closer, *self._loops.values()]:  # a crash in a device loop or the closer ends the run
                    if t.done() and not t.cancelled() and t.exception() is not None:
                        raise t.exception()
                for did in sorted(self.active):  # a device's loop runs to the end of the run, or until it leaves
                    if did not in self._loops:
                        self._loops[did] = asyncio.create_task(self._device_loop(did))
                self._wake.clear()
                await self._wake.wait()
        finally:
            for t in [closer, *self._loops.values()]:
                t.cancel()
            await asyncio.gather(closer, *self._loops.values(), return_exceptions=True)
        if self.checkpoint_round != self.round:  # the final checkpoint is always written
            self._checkpoint()
        await asyncio.gather(*self._checks)  # every verify event lands in the log before run_end
        m = self._metrics
        self.log.event("run_end", round=self.round, stopped_by=self._end, mode="streaming", fragments=self.fragments,
                       merge_alpha=self.alpha, **m, **self._best_fields())
        self._set_state("done")
        return RunSummary(self.round, m["accuracy"], m["loss"], self._end, self.log.dir, **self._best_fields())
