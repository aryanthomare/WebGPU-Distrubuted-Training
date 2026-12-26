"""Streaming DiLoCo (docs/superpowers/specs/2026-11-17-streaming-diloco-design.md; real devices: protocol 6): every device
trains job after job from its own weights and optimizer state, never waiting for the host. Rounds run on a clock of
target_seconds; round r averages only weight group r mod F, and each device blends that group into its own weights
(merge_alpha) when it arrives. `round` is the number of rounds closed."""
import asyncio
import math
from dataclasses import dataclass, field

import torch

from host.coordinator.engine import Coordinator, RunSummary, Work
from host.coordinator.groups import groups
from host.coordinator.netdevice import StartSet
from host.coordinator.sizing import chunk_rows, first_round
from host.coordinator.strategy import Result
from host.experiments.config import streaming_settings
from host.transfer import start_weights


@dataclass
class _Round:
    issued: set = field(default_factory=set)  # devices given a job for this round
    reported: set = field(default_factory=set)  # ... whose job has ended (result, drop or cut-off)
    results: list = field(default_factory=list)  # (device, TrainResult, the group's weights it holds)
    last_upload: float | None = None  # virtual time of its last result


class StreamingCoordinator(Coordinator):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        try:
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
        self._probes: dict[str, tuple] = {}  # device -> (start weights, probe samples, ProbeResult) for its first job
        self._uploads: dict[int, float] = {}  # closed round -> time of its last result (merge delays)
        # what each device's float16 changes are measured from: per tensor, the master it was last sent and has applied
        self._base: dict[str, dict[str, torch.Tensor]] = {}
        self._unapplied: dict[str, dict[int, dict]] = {}  # device -> {round: master group}: sent, not reported applied
        self._reported = asyncio.Event()
        self._sending: set[asyncio.Task] = set()  # merge sends to network devices, not awaited
        self._unscored: tuple[int, dict] | None = None  # the newest closed round and its weights, not evaluated yet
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

    def _cut_off(self, r: int, now: float) -> float:
        """Seconds left before round r's jobs are cut off."""
        return max(0.0, self._start_of(r) + self.cfg.deadline_factor * self.cfg.target_seconds - now)

    def keep_from(self, rnd: int) -> int:
        """Bulk objects of the rounds a job may still be running in (it is cut off deadline_factor rounds in)."""
        return rnd - math.ceil(self.cfg.deadline_factor) - 1

    def join(self, device) -> None:
        """A (re)joining device downloads the global model again for its next job."""
        did = device.device_id
        self._ready.pop(did, None)
        self._probes.pop(did, None)
        if did in self._loops and self._loops[did].done():
            del self._loops[did]
        super().join(device)

    def leave(self, device) -> None:
        super().leave(device)
        if self.devices.get(device.device_id) is device:
            self._unapplied.pop(device.device_id, None)
        self._wake.set()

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
        # no fit through the probe: its time holds the graph download and shader compile, which jobs don't pay (LAN,
        # 2026-12-25: that line sized the M4's second job at 16,073 steps, ~96 s, for a 15 s round)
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
                if did not in self._ready:  # its first job's round is chosen once its download and probe are done
                    if not await self._download(did, dev):
                        break
                    continue
                r = self._next_round(did, loop.time())
                if r is None:
                    break
                await self._one_job(did, dev, r)
        finally:
            if self.devices.get(did) is not dev and self._loops.get(did) is asyncio.current_task():
                del self._loops[did]  # replaced by a newer connection: the main loop starts one for it
            self._wake.set()

    async def _download(self, did: str, dev) -> bool:
        """The global model and the probe step. Merges of rounds closed from now on are sent to the device.
        False when no round is left to train."""
        cfg, loop = self.cfg, asyncio.get_running_loop()
        r = self._next_round(did, loop.time())
        if r is None:
            return False
        self._last[did] = r  # a probe that fails moves the device on, so a retry is for a later round
        hyper = self.hyper_for(r, did, cfg.lr)
        start, self._ready[did] = self._start(), self.round
        self._base[did], self._unapplied[did] = dict(self.weights), {}
        probe_idx = self.pool.take(cfg.batch_size)
        p = await self._phase(lambda: dev.probe(r, self.ir, start, self._batch(probe_idx), hyper, half=self.half),
                              cfg.deadline_factor * cfg.target_seconds)
        if isinstance(p, str):
            self._ready.pop(did, None)
            self._drop(r, did, dev, p, "probe", probe_idx)
            return True
        self.log.event("probe", round=r, device=did, samples=probe_idx, loss=p.loss, seconds=p.seconds,
                       gpu_ms=p.gpu_ms, **({"seed": hyper["seed"]} if "seed" in hyper else {}))
        self._probes[did] = (start, probe_idx, p)
        self._last[did] = self.round  # the first job takes the earliest round still far enough away
        return True

    async def _one_job(self, did: str, dev, r: int) -> None:
        cfg, b, loop = self.cfg, self.cfg.batch_size, asyncio.get_running_loop()
        rnd = self._round(r)
        rnd.issued.add(did)
        self._last[did] = r
        hyper = self.hyper_for(r, did, cfg.lr)
        g = r % self.fragments
        first = did in self._probes
        start, probe_idx, p = self._probes.pop(did) if first else (None, None, None)
        try:
            chunk_idx = self.pool.take(self._rows(did, p, self._due(r) - loop.time()))
            served = chunk_idx if probe_idx is None else torch.cat([probe_idx, chunk_idx])
            self._inflight[(r, did)] = served
            self.log.event("job", round=r, device=did, samples=chunk_idx, steps=len(chunk_idx) // b)
            t = await self._phase(lambda: dev.stream(r, self._batch(chunk_idx), hyper, self.groups[g],
                                                      change=self.half, compress=self.compress),
                                  self._cut_off(r, loop.time()))
            if isinstance(t, str):  # cut off: the device keeps what it trained and gets its next job
                return self._drop(r, did, dev, t, "train", self._inflight.pop((r, did)))
            now = loop.time()
            self.log.event("result", round=r, device=did, group=g, samples_trained=t.samples, losses=t.losses,
                           seconds=t.seconds, gpu_ms=t.gpu_ms)
            for m in t.merges or []:
                applied = self._unapplied.get(did, {}).pop(m["round"], None)
                if applied is None:
                    continue  # not a merge this device was sent
                self._base[did].update(applied)
                self.log.event("merge", round=m["round"], group=m["round"] % self.fragments, device=did,
                               step=m["step"], delay_s=round(m["t"] - self._uploads[m["round"]], 6))
            self.last_chunk[did] = (len(chunk_idx), t.seconds)
            # float16 runs: the change goes on the float32 master it was measured from, never on the float16 values the
            # device holds. That is not always the newest master: a device can upload before the last merge reaches it
            held = t.weights if t.change is None else {k: self._base[did][k] + d for k, d in t.change.items()}
            rnd.results.append((did, t, held))
            rnd.last_upload = now
            if first:
                self._request_checks(r, [Work(r, did, start, probe_idx, chunk_idx, p.loss, t.losses, None)],
                                     periodic=False)
        finally:
            rnd.reported.add(did)
            self._reported.set()

    def _drop(self, r: int, did: str, dev, reason: str, phase: str, served: torch.Tensor) -> None:
        self.pool.give_back(served)
        if reason != "deadline":  # an error: its reference may not be the host's any more, so it downloads again
            self._ready.pop(did, None)
            if not getattr(dev, "alive", False) and self.devices.get(did) is dev:
                self.active.discard(did)  # gone; a still-connected device carries on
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
        results = [Result(did, {k: held[k] for k in group}, t.samples, t.losses)
                   for did, t, held in sorted(rnd.results, key=lambda x: x[0])]
        if results:
            self.weights = {**self.weights, **self.strategy.combine({k: self.weights[k] for k in group}, results)}
        for did, *_ in rnd.results:
            del self._inflight[(r, did)]
        self.round = r
        self._uploads[r] = rnd.last_upload
        end = "max_rounds" if r >= self.cfg.max_rounds else None
        if r % self.cfg.checkpoint_every == 0:
            self._checkpoint()
        if not end and not self.wait_for_devices and len(self.active) < self.cfg.min_devices:
            end = "no_devices"  # network devices: the run carries on with those it has
        if not end and self._stop:
            end = "stop"
        if results:  # every device whose download is older than this round blends the group in
            master = {k: self.weights[k] for k in group}
            sent = StartSet(start_weights(master) if self.half else master)  # one encode for every network device
            for did in sorted(self.active):
                if self._ready.get(did, r) < r:
                    self._unapplied[did][r] = master
                    task = self.devices[did].merge(r, sent, self.alpha)
                    if task is not None:
                        self._sending.add(task)
                        task.add_done_callback(self._sending.discard)
        if end and self._end is None:
            self._end = end
            self._wake.set()
        self._unscored = (r, self.weights)
        if self._scoring is None or self._scoring.done():
            self._scoring = asyncio.create_task(self._score_newest())
        await asyncio.sleep(0)  # in virtual time this runs it, so simulated runs stop at the round that got there

    async def _score_newest(self) -> None:
        """Evaluate the newest closed round while the next ones train, one at a time: rounds that closed during an
        evaluation, but the newest, are skipped. A target or patience ends the run when its evaluation is done."""
        try:
            while self._unscored is not None:
                (rnd, weights), self._unscored = self._unscored, None
                _, self._metrics = await self._score(rnd, weights)
                reached = self._target_reached(rnd, self._metrics)
                if reached and self._end in (None, "max_rounds", "stop", "no_devices"):
                    self._end = reached
        finally:
            self._wake.set()  # the main loop sees the end, or this task's failure

    # ---- the run ----
    async def _run(self) -> RunSummary:
        cfg, loop = self.cfg, asyncio.get_running_loop()
        self._metrics = await self._evaluate(self.weights)
        self.log.event("run_start", round=self.round, devices=sorted(self.active), mode="streaming",
                       fragments=self.fragments, merge_alpha=self.alpha)
        self._note(self.round, self.weights, self._metrics)
        if self.round >= cfg.max_rounds:
            self._end = "max_rounds"
        while self._end is None and self.wait_for_devices and len(self.active) < self.cfg.min_devices:
            if self._stop:
                self._end = "stop"
                break
            self._set_state("waiting")
            self._wake.clear()
            await self._wake.wait()
        self._t0, self._r0 = loop.time(), self.round
        self._set_state("running")
        closer = asyncio.create_task(self._close_rounds())
        try:
            while self._end is None:
                # a crash in a device loop, the closer or an evaluation ends the run
                for t in [closer, *self._loops.values(), *([self._scoring] if self._scoring else [])]:
                    if t.done() and not t.cancelled() and t.exception() is not None:
                        raise t.exception()
                for did in sorted(self.active):  # a device's loop runs to the end of the run, or until it leaves
                    if did not in self._loops:
                        self._loops[did] = asyncio.create_task(self._device_loop(did))
                self._wake.clear()
                await self._wake.wait()
        finally:
            for t in [closer, *self._loops.values(), *self._sending]:
                t.cancel()
            await asyncio.gather(closer, *self._loops.values(), *self._sending, return_exceptions=True)
        if self._scoring is not None:
            await self._scoring  # the final weights' evaluation
        if self.checkpoint_round != self.round:  # the final checkpoint is always written
            self._checkpoint()
        await asyncio.gather(*self._checks)  # every verify event lands in the log before run_end
        m = self._metrics
        self.log.event("run_end", round=self.round, stopped_by=self._end, mode="streaming", fragments=self.fragments,
                       merge_alpha=self.alpha, **m, **self._best_fields())
        self._set_state("done")
        return RunSummary(self.round, m["accuracy"], m["loss"], self._end, self.log.dir, **self._best_fields())
