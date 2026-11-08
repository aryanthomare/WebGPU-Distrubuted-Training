"""Simulated devices: train with M3 and report simulated seconds (fixed + per_sample * rows), so runs are
deterministic and fast. Build step 3b replaces them with devices over the network behind the same interface."""
from dataclasses import dataclass, field

import torch

from host.interp import run_chunk


@dataclass
class ProbeResult:
    loss: float
    seconds: float


@dataclass
class TrainResult:
    weights: dict[str, torch.Tensor]
    losses: list[float]
    samples: int  # probe + chunk
    seconds: float


class DeviceDropped(Exception):
    pass


@dataclass
class SimDevice:
    device_id: str
    fixed_s: float
    per_sample_s: float
    drop_rounds: set[int] = field(default_factory=frozenset)
    drop_phase: str = "probe"  # "probe" or "train"

    def _rows(self, batch: dict) -> int:
        return next(iter(batch.values())).shape[0]

    def _maybe_drop(self, rnd: int, phase: str) -> None:
        if rnd in self.drop_rounds and self.drop_phase == phase:
            raise DeviceDropped(f"{self.device_id} dropped in round {rnd} ({phase})")

    async def probe(self, rnd: int, ir: dict, weights: dict, batch: dict, hyper: dict) -> ProbeResult:
        self._maybe_drop(rnd, "probe")
        self._ir = ir
        self._weights, losses = run_chunk(ir, weights, batch, hyper)
        self._probe_rows = self._rows(batch)
        return ProbeResult(loss=losses[0], seconds=self.fixed_s + self.per_sample_s * self._probe_rows)

    async def train(self, rnd: int, chunk: dict, hyper: dict) -> TrainResult:
        self._maybe_drop(rnd, "train")
        weights, losses = run_chunk(self._ir, self._weights, chunk, hyper)  # continues from the probe weights
        rows = self._rows(chunk)
        return TrainResult(weights=weights, losses=losses, samples=self._probe_rows + rows,
                           seconds=self.fixed_s + self.per_sample_s * rows)
