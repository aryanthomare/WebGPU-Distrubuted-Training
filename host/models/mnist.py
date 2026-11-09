"""MNIST handwritten digits and a small ReLU MLP for them.

The four standard files are downloaded once from PyTorch's mirror into data/mnist/ (git-ignored) and checked
by MD5. All 70k images (train + test files) form one dataset; the run's seeded split picks the test part."""
import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn

DATA = Path(__file__).resolve().parents[2] / "data" / "mnist"
MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
FILES = [  # (name, md5), as published with torchvision
    ("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
    ("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432"),
    ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3"),
    ("t10k-labels-idx1-ubyte.gz", "ec29112dd5afa0611ce80d1b7f02629c"),
]


def read_idx(path: Path) -> torch.Tensor:
    """A gzipped IDX file of unsigned bytes (the MNIST format) as a uint8 tensor."""
    with gzip.open(path, "rb") as f:
        zero, code, ndim = struct.unpack(">HBB", f.read(4))
        if zero != 0 or code != 0x08:
            raise ValueError(f"{path.name}: not an IDX file of unsigned bytes")
        dims = struct.unpack(f">{ndim}I", f.read(4 * ndim))
        data = np.frombuffer(f.read(), dtype=np.uint8)
    if data.size != int(np.prod(dims)):
        raise ValueError(f"{path.name}: {data.size} bytes of data, header says {dims}")
    return torch.from_numpy(data.copy()).reshape(dims)


def fetch(root: Path, name: str, md5: str, download: bool = True) -> Path:
    """root/name, downloaded if missing; a file with the wrong checksum is deleted and refused."""
    path = Path(root) / name
    if not path.exists() and download:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MIRROR + name, tmp)
        tmp.replace(path)
    if hashlib.md5(path.read_bytes()).hexdigest() != md5:
        path.unlink()
        raise ValueError(f"{name}: checksum mismatch (deleted; the next run downloads it again)")
    return path


def load_mnist(root: Path = DATA) -> tuple[torch.Tensor, torch.Tensor]:
    """(x, y): 70,000 images as float32 rows of 784 pixels in [0, 1], and int64 labels 0-9."""
    images, labels = [], []
    for (img, img_md5), (lab, lab_md5) in (FILES[0:2], FILES[2:4]):
        images.append(read_idx(fetch(root, img, img_md5)))
        labels.append(read_idx(fetch(root, lab, lab_md5)))
    x = torch.cat(images).reshape(-1, 784).to(torch.float32) / 255
    return x, torch.cat(labels).to(torch.int64)


def mnist_mlp(seed: int = 0) -> nn.Sequential:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
