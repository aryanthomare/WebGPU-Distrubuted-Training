"""Simulated devices: train with M3 and report simulated seconds (fixed + per_sample * rows), so runs are
deterministic and fast. Build step 3b replaces them with devices over the network behind the same interface."""
import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from host.interp import run_chunk
from host.transfer import sim_change


@dataclass
class ProbeResult:
    loss: float
    seconds: float
    gpu_ms: float | None = None  # device-reported GPU time (round time minus this = network)
    matmul: dict | None = None  # the device's matmul kernel (probe_result.matmul, checked), recorded only


@dataclass
class TrainResult:
    weights: dict[str, torch.Tensor]  # with a change: start + change (what the device's upload stands for)
    losses: list[float]
    samples: int  # probe + chunk
    seconds: float
    gpu_ms: float | None = None
    change: dict[str, torch.Tensor] | None = None  # float16 runs: the round's change, as the host decoded it
    merges: list[dict] | None = None  # streaming: {round, step, t} of each merge applied since the last result


class DeviceDropped(Exception):
    pass


@dataclass
class SimDevice:
    device_id: str
    fixed_s: float
    per_sample_s: float
    drop_rounds: set[int] = field(default_factory=frozenset)
    drop_phase: str = "probe"  # "probe" or "train"
    wait: bool = False  # sleep the simulated seconds on the running loop (the virtual clock: simclock.py)
    stalls: Callable[[], float] | None = None  # called once per probe: seconds to stall first (0 = none)
    merge_delay_s: float = 0.0  # streaming: simulated seconds from merge() until the device can apply it
    matmul_inputs: str = "float32"  # as a device's hello says (protocol.md): M3 trains with that rounding
    _inbox: list = field(default_factory=list, init=False, repr=False)  # streaming: (usable at, round, tensors, alpha)

    def _rows(self, batch: dict) -> int:
        return next(iter(batch.values())).shape[0]

    def _maybe_drop(self, rnd: int, phase: str) -> None:
        if rnd in self.drop_rounds and self.drop_phase == phase:
            raise DeviceDropped(f"{self.device_id} dropped in round {rnd} ({phase})")

    async def probe(self, rnd: int, ir: dict, weights: dict, batch: dict, hyper: dict,
                    half: bool = False) -> ProbeResult:
        """half (float16 downloads) only changes the bytes a network device is sent: ignored here."""
        self._maybe_drop(rnd, "probe")
        self._inbox = []  # this is a download: merges sent from now on are on top of these weights
        if self.stalls is not None and (stall := self.stalls()) > 0:
            await asyncio.sleep(stall)  # a paused app: the host's deadline sees it
        self._ir = ir
        self._state = {}  # optimizer state starts from zero every round, as on a real device
        self._weights, losses = run_chunk(ir, weights, batch, hyper, state=self._state, matmul_inputs=self.matmul_inputs)
        self._consts = {k: v for k, v in weights.items() if k not in self._weights}
        self._start = {k: weights[k] for k in self._weights}  # the params this round started from
        self._probe_rows = self._rows(batch)
        self._ref = dict(self._start)  # streaming: per tensor, the last global values the device was sent
        self._jobs = 0  # streaming jobs since this download
        self._merges: list[dict] = []  # streaming: merges applied since the last result (a cut-off job's too)
        seconds = self.fixed_s + self.per_sample_s * self._probe_rows
        if self.wait:
            await asyncio.sleep(seconds)
        return ProbeResult(loss=losses[0], seconds=seconds, gpu_ms=seconds * 1000)  # simulated: all GPU

    async def train(self, rnd: int, chunk: dict, hyper: dict, change: bool = False, compress: bool = False) -> TrainResult:
        """change: return the round's change put through float16 (sim_change), as a float16 upload would be.
        compress: ignored (gzip is lossless and only the wire sees it)."""
        self._maybe_drop(rnd, "train")
        # continues from the probe's weights and optimizer state
        weights, losses = run_chunk(self._ir, {**self._weights, **self._consts}, chunk, hyper, state=self._state,
                                    matmul_inputs=self.matmul_inputs)
        rows = self._rows(chunk)
        seconds = self.fixed_s + self.per_sample_s * rows
        delta = sim_change(weights, self._start) if change else None
        if delta is not None:
            weights = {k: self._start[k] + delta[k] for k in delta}
        if self.wait:
            await asyncio.sleep(seconds)
        return TrainResult(weights=weights, losses=losses, samples=self._probe_rows + rows, seconds=seconds,
                           gpu_ms=seconds * 1000, change=delta)

    # ---- streaming mode (docs/superpowers/specs/2026-11-17-streaming-diloco-design.md) ----
    def merge(self, rnd: int, tensors: dict[str, torch.Tensor], alpha: float) -> None:
        """Round rnd's averaged group, usable merge_delay_s from now; applied before a later step of a later job."""
        self._inbox.append((asyncio.get_running_loop().time() + self.merge_delay_s, rnd, tensors, alpha))

    def _apply_merges(self, now: float, step: int) -> None:
        ready = sorted((m for m in self._inbox if m[0] <= now), key=lambda m: m[1])
        for m in ready:
            self._inbox.remove(m)
            _, rnd, tensors, alpha = m
            for k, g in tensors.items():  # the optimizer state is left alone
                self._weights[k] = alpha * self._weights[k] + (1 - alpha) * g
                self._ref[k] = g
            self._merges.append({"round": rnd, "step": step, "t": now})

    async def stream(self, rnd: int, chunk: dict, hyper: dict, group: list[str], change: bool = False,
                     compress: bool = False) -> TrainResult:
        """One streaming job, one step at a time from the device's own weights and optimizer state, applying the
        merges that have arrived before each step (none during the first job after a download). Returns the group's
        tensors: the change since their reference (through float16 with `change`) and reference + change.
        compress: ignored (gzip is lossless and only the wire sees it)."""
        self._maybe_drop(rnd, "train")
        loop, b = asyncio.get_running_loop(), self._ir["batch_size"]
        first = self._jobs == 0
        self._jobs += 1
        rows, seconds, losses = self._rows(chunk), 0.0, []
        if first:  # only the first job after a download pays the fixed cost
            seconds += self.fixed_s
            if self.wait:
                await asyncio.sleep(self.fixed_s)
        for i in range(rows // b):
            if not first:
                self._apply_merges(loop.time(), i)
            part = {k: v[i * b:(i + 1) * b] for k, v in chunk.items()}
            self._weights, step_losses = run_chunk(self._ir, {**self._weights, **self._consts}, part, hyper,
                                                   state=self._state, matmul_inputs=self.matmul_inputs)
            losses += step_losses
            seconds += self.per_sample_s * b
            if self.wait:
                await asyncio.sleep(self.per_sample_s * b)
        local = {k: self._weights[k] for k in group}
        delta = sim_change(local, {k: self._ref[k] for k in group}) if change else None
        weights = local if delta is None else {k: self._ref[k] + delta[k] for k in group}
        merges, self._merges = self._merges, []
        return TrainResult(weights=weights, losses=losses, samples=rows + (self._probe_rows if first else 0),
                           seconds=seconds, gpu_ms=seconds * 1000, change=delta, merges=merges)
