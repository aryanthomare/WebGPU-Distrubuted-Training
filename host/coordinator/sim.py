"""Simulated devices: train with M3 and report simulated seconds (fixed + per_sample * rows), so runs are
deterministic and fast. Build step 3b replaces them with devices over the network behind the same interface."""
import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from host.interp import run_chunk


@dataclass
class ProbeResult:
    loss: float
    seconds: float
    gpu_ms: float | None = None  # device-reported GPU time (round time minus this = network)
    matmul: dict | None = None  # the device's matmul kernel (probe_result.matmul, checked), recorded only


@dataclass
class TrainResult:
    weights: dict[str, torch.Tensor]
    losses: list[float]
    samples: int  # probe + chunk
    seconds: float
    gpu_ms: float | None = None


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

    def _rows(self, batch: dict) -> int:
        return next(iter(batch.values())).shape[0]

    def _maybe_drop(self, rnd: int, phase: str) -> None:
        if rnd in self.drop_rounds and self.drop_phase == phase:
            raise DeviceDropped(f"{self.device_id} dropped in round {rnd} ({phase})")

    async def probe(self, rnd: int, ir: dict, weights: dict, batch: dict, hyper: dict) -> ProbeResult:
        self._maybe_drop(rnd, "probe")
        if self.stalls is not None and (stall := self.stalls()) > 0:
            await asyncio.sleep(stall)  # a paused app: the host's deadline sees it
        self._ir = ir
        self._state = {}  # optimizer state starts from zero every round, as on a real device
        self._weights, losses = run_chunk(ir, weights, batch, hyper, state=self._state)
        self._consts = {k: v for k, v in weights.items() if k not in self._weights}
        self._probe_rows = self._rows(batch)
        seconds = self.fixed_s + self.per_sample_s * self._probe_rows
        if self.wait:
            await asyncio.sleep(seconds)
        return ProbeResult(loss=losses[0], seconds=seconds, gpu_ms=seconds * 1000)  # simulated: all GPU

    async def train(self, rnd: int, chunk: dict, hyper: dict) -> TrainResult:
        self._maybe_drop(rnd, "train")
        # continues from the probe's weights and optimizer state
        weights, losses = run_chunk(self._ir, {**self._weights, **self._consts}, chunk, hyper, state=self._state)
        rows = self._rows(chunk)
        seconds = self.fixed_s + self.per_sample_s * rows
        if self.wait:
            await asyncio.sleep(seconds)
        return TrainResult(weights=weights, losses=losses, samples=self._probe_rows + rows, seconds=seconds,
                           gpu_ms=seconds * 1000)
