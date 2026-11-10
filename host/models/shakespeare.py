"""Tiny-Shakespeare (Andrej Karpathy's char-rnn data, ~1.1 MB of plays), character-level, for the GPT models.
Downloaded once into data/shakespeare/ and checked; cut into non-overlapping windows so a random train/test split of
windows can't put the same text on both sides."""
import hashlib
import urllib.request
from pathlib import Path

import torch

DATA = Path(__file__).resolve().parents[2] / "data" / "shakespeare"
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
SIZE = 1_115_394
SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"


def read_text(root: Path = DATA) -> str:
    path = Path(root) / "input.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.replace(path)
    data = path.read_bytes()
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
        path.unlink()
        raise ValueError(f"{path}: not the expected file (deleted; the next run downloads it again)")
    return data.decode("utf-8")


def windows(text: str, block: int) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """(x, y, chars): row i is characters [i*block, (i+1)*block) as ids into the sorted vocabulary `chars`; y is the
    same window shifted by one (the next character at every position). int64, (rows, block)."""
    chars = sorted(set(text))
    lookup = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([lookup[c] for c in text], dtype=torch.int64)
    rows = (len(ids) - 1) // block
    x = ids[:rows * block].view(rows, block)
    y = ids[1:rows * block + 1].view(rows, block)
    return x, y, chars


def load_shakespeare(block: int, root: Path = DATA) -> tuple[torch.Tensor, torch.Tensor]:
    x, y, _ = windows(read_text(root), block)
    return x, y


def vocabulary(root: Path = DATA) -> list[str]:
    return sorted(set(read_text(root)))
