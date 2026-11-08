"""M10 host half: train/test split and the training-sample pool (sampling without replacement, epoch by epoch)."""
import torch


def split_train_test(n: int, test_fraction: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    n_test = round(n * test_fraction)
    return perm[n_test:], perm[:n_test]


class SamplePool:
    """Serves training indices without repeats within an epoch; given-back indices are served first."""

    def __init__(self, indices: torch.Tensor, seed: int):
        self.indices, self.seed, self.epoch = indices, seed, 0
        self._remaining = self._order(0)

    def _order(self, epoch: int) -> list[int]:
        g = torch.Generator().manual_seed(self.seed + epoch)
        return self.indices[torch.randperm(len(self.indices), generator=g)].tolist()

    def take(self, n: int) -> torch.Tensor:
        out: list[int] = []
        while len(out) < n:
            if not self._remaining:
                self.epoch += 1
                self._remaining = self._order(self.epoch)
            k = n - len(out)
            out += self._remaining[:k]
            del self._remaining[:k]
        return torch.tensor(out, dtype=torch.int64)

    def give_back(self, idx: torch.Tensor) -> None:
        self._remaining[:0] = idx.tolist()

    def state(self) -> dict:
        return {"remaining": list(self._remaining), "epoch": self.epoch}

    @classmethod
    def from_state(cls, indices: torch.Tensor, seed: int, state: dict) -> "SamplePool":
        pool = cls(indices, seed)
        pool.epoch, pool._remaining = state["epoch"], list(state["remaining"])
        return pool
