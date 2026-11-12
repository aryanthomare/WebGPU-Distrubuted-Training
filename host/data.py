"""M10 host half: train/test split and the training-sample pool (sampling without replacement, epoch by epoch)."""
import torch


def split_train_test(n: int, test_fraction: float, seed: int,
                     val_fraction: float = 0.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(train, validation, test): test is the first slice of one shuffle, validation the next, so a validation set
    leaves the test set as it was without one."""
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    n_test, n_val = round(n * test_fraction), round(n * val_fraction)
    return perm[n_test + n_val:], perm[n_test:n_test + n_val], perm[:n_test]


def _spaced(pos: torch.Tensor, keep: torch.Tensor, block: int) -> torch.Tensor:
    """The windows in `keep`, skipping any that overlap the previous one taken."""
    out, last = [], None
    for i in torch.nonzero(keep).flatten().tolist():
        if last is None or pos[i] >= last + block:
            out.append(i)
            last = int(pos[i])
    return torch.tensor(out, dtype=torch.int64)


def split_by_position(pos: torch.Tensor, block: int, test_fraction: float,
                      val_fraction: float = 0.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Text windows starting at characters `pos`, as (train, validation, test): train = windows wholly before
    1 - test_fraction - val_fraction of the text, validation = non-overlapping windows from there wholly before
    1 - test_fraction, test = non-overlapping windows after that, so no held-out character is ever trained on."""
    length = int(pos[-1]) + block + 1
    cut_test = round(length * (1 - test_fraction))
    cut_val = round(length * (1 - test_fraction - val_fraction))
    train = torch.nonzero(pos + block + 1 <= cut_val).flatten()
    val = _spaced(pos, (pos >= cut_val) & (pos + block + 1 <= cut_test), block)
    return train, val, _spaced(pos, pos >= cut_test, block)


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
