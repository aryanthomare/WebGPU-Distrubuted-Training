"""Round strategies: how device results become the next global weights."""
from dataclasses import dataclass

import torch


@dataclass
class Result:
    device_id: str
    weights: dict[str, torch.Tensor]
    samples: int
    losses: list[float]


class FedAvg:
    """Federated averaging weighted by samples trained, summed in device-ID order (arrival order can't matter)."""

    name = "fedavg"

    def combine(self, global_weights: dict[str, torch.Tensor], results: list[Result]) -> dict[str, torch.Tensor]:
        if not results:
            return dict(global_weights)
        ordered = sorted(results, key=lambda res: res.device_id)
        total = sum(res.samples for res in ordered)
        return {k: sum(res.weights[k] * (res.samples / total) for res in ordered) for k in global_weights}


STRATEGIES = {"fedavg": FedAvg}
