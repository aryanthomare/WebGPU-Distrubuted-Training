"""Round strategies: how device results become the next global weights."""
from collections.abc import Collection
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

    def __init__(self, stats: Collection[str] = ()):
        self.stats = stats  # BatchNorm's running statistics: averaged, never optimized (spec/protocol.md)

    def combine(self, global_weights: dict[str, torch.Tensor], results: list[Result]) -> dict[str, torch.Tensor]:
        if not results:
            return dict(global_weights)
        ordered = sorted(results, key=lambda res: res.device_id)
        total = sum(res.samples for res in ordered)
        out = {k: sum(res.weights[k] * (res.samples / total) for res in ordered) for k in global_weights}
        # float16 rounding or a stale change can take a variance below 0, whose square root is NaN
        return {k: w.clamp(min=0) if k in self.stats and k.endswith("running_var") else w for k, w in out.items()}

    steps = 0

    def state(self) -> dict[str, torch.Tensor]:
        return {}

    def load_state(self, tensors: dict[str, torch.Tensor], steps: int) -> None:
        pass


# server optimizer defaults (Reddi et al., "Adaptive Federated Optimization"); config keys are server_<name>
OPTIMIZERS = {
    "sgd": {"lr": 1.0},
    "momentum": {"lr": 1.0, "momentum": 0.9},
    "nesterov": {"lr": 0.7, "momentum": 0.9},  # DiLoCo's outer step (Douillard et al. 2023)
    "adam": {"lr": 0.01, "beta1": 0.9, "beta2": 0.99, "tau": 1e-3},
    "yogi": {"lr": 0.01, "beta1": 0.9, "beta2": 0.99, "tau": 1e-3},
}


class FedOpt:
    """FedAvg's average as a pseudo-gradient: delta = avg - global, then a server optimizer step on the global
    weights. A round with no results takes no step. Optimizers: sgd (w += lr*d), momentum (FedAvgM: m = mu*m + d,
    w += lr*m), nesterov (m = mu*m + d, w += lr*(mu*m + d)), adam and yogi (Reddi et al.)."""

    name = "fedopt"

    def __init__(self, optimizer: str, lr: float, momentum=0.9, beta1=0.9, beta2=0.99, tau=1e-3,
                 stats: Collection[str] = ()):
        self.stats = stats
        self.optimizer, self.lr, self.momentum = optimizer, lr, momentum
        self.beta1, self.beta2, self.tau = beta1, beta2, tau
        self.m: dict[str, torch.Tensor] = {}
        self.v: dict[str, torch.Tensor] = {}
        self.steps = 0

    def combine(self, global_weights: dict[str, torch.Tensor], results: list[Result]) -> dict[str, torch.Tensor]:
        if not results:
            return dict(global_weights)
        avg = FedAvg(self.stats).combine(global_weights, results)
        adaptive = self.optimizer in ("adam", "yogi")
        out = {}
        for k, w in global_weights.items():
            if k in self.stats:
                out[k] = avg[k]
                continue
            d = avg[k] - w
            if self.optimizer == "sgd":
                out[k] = w + self.lr * d
                continue
            m = self.m.get(k, torch.zeros_like(w))
            if not adaptive:
                self.m[k] = m = self.momentum * m + d
                out[k] = w + self.lr * (self.momentum * m + d if self.optimizer == "nesterov" else m)
                continue
            v = self.v.get(k, torch.full_like(w, self.tau ** 2))
            self.m[k] = m = self.beta1 * m + (1 - self.beta1) * d
            d2 = d * d
            if self.optimizer == "adam":
                v = self.beta2 * v + (1 - self.beta2) * d2
            else:
                v = v - (1 - self.beta2) * d2 * torch.sign(v - d2)
            self.v[k] = v
            out[k] = w + self.lr * m / (v.sqrt() + self.tau)
        self.steps += 1
        return out

    def state(self) -> dict[str, torch.Tensor]:
        return {**{f"m/{k}": t for k, t in self.m.items()}, **{f"v/{k}": t for k, t in self.v.items()}}

    def load_state(self, tensors: dict[str, torch.Tensor], steps: int) -> None:
        self.m = {k[2:]: t for k, t in tensors.items() if k.startswith("m/")}
        self.v = {k[2:]: t for k, t in tensors.items() if k.startswith("v/")}
        self.steps = steps


STRATEGIES = {"fedavg": FedAvg, "fedopt": FedOpt}


def make_strategy(cfg, stats: Collection[str] = ()) -> FedAvg | FedOpt:
    """The run's strategy from its config (RunConfig); raises ValueError for settings that would be ignored.
    stats: the names of the weights that are running statistics (ExportResult.stats)."""
    given = {k: getattr(cfg, f"server_{k}") for k in ("lr", "momentum", "beta1", "beta2", "tau")}
    given = {k: v for k, v in given.items() if v is not None}
    if cfg.strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {cfg.strategy!r} (known: {', '.join(STRATEGIES)})")
    if cfg.strategy == "fedavg":
        if cfg.server_optimizer or given:
            names = (["server_optimizer"] if cfg.server_optimizer else []) + [f"server_{k}" for k in given]
            raise ValueError(f"{', '.join(names)} needs strategy = \"fedopt\"")
        return FedAvg(stats)
    if not cfg.server_optimizer:
        raise ValueError(f"strategy \"fedopt\" needs server_optimizer ({', '.join(OPTIMIZERS)})")
    if cfg.server_optimizer not in OPTIMIZERS:
        raise ValueError(f"unknown server_optimizer {cfg.server_optimizer!r} (known: {', '.join(OPTIMIZERS)})")
    defaults = OPTIMIZERS[cfg.server_optimizer]
    unused = [f"server_{k}" for k in given if k not in defaults]
    if unused:
        raise ValueError(f"{', '.join(unused)} not used by server_optimizer {cfg.server_optimizer!r}")
    return FedOpt(cfg.server_optimizer, **{**defaults, **given}, stats=stats)
