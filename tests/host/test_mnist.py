"""MNIST data and the mnist-mlp model."""
import gzip
import struct

import pytest
import torch

from host.coordinator.sizing import MAX_CHUNK_BYTES, MAX_STEPS, chunk_rows, rows_that_fit
from host.exporter import export
from host.models import MODELS
from host.models import mnist


def write_idx(path, data: bytes, dims: list[int], code: int = 0x08):
    with gzip.open(path, "wb") as f:
        f.write(bytes([0, 0, code, len(dims)]) + struct.pack(f">{len(dims)}I", *dims) + data)


def test_read_idx_images_and_labels(tmp_path):
    write_idx(tmp_path / "i.gz", bytes(range(2 * 2 * 3)), [2, 2, 3])
    write_idx(tmp_path / "l.gz", bytes([7, 1]), [2])
    images, labels = mnist.read_idx(tmp_path / "i.gz"), mnist.read_idx(tmp_path / "l.gz")
    assert images.shape == (2, 2, 3) and images.dtype == torch.uint8 and images[1, 1, 2].item() == 11
    assert labels.tolist() == [7, 1]


def test_corrupt_file_is_refused_and_removed(tmp_path):
    bad = tmp_path / mnist.FILES[0][0]
    bad.write_bytes(b"not mnist")
    with pytest.raises(ValueError, match=mnist.FILES[0][0]):
        mnist.fetch(tmp_path, *mnist.FILES[0], download=False)
    assert not bad.exists()  # the next run downloads it again


def test_mnist_mlp_uses_relu():
    model_fn, loss_fn, _ = MODELS["mnist-mlp"]
    res = export(model_fn(0), loss_fn, torch.rand(8, 784), torch.randint(0, 10, (8,)))
    assert {"aten.relu.default", "aten.le.Scalar"} <= set(res.ir["ops"])
    assert [tuple(w.shape) for w in res.weights.values()] == [(128, 784), (128,), (10, 128), (10,)]


@pytest.mark.skipif(not all((mnist.DATA / f).exists() for f, _ in mnist.FILES), reason="MNIST not downloaded")
def test_real_mnist_loads():
    x, y = mnist.load_mnist()
    assert x.shape == (70000, 784) and x.dtype == torch.float32 and 0 <= x.min() and x.max() <= 1
    assert y.shape == (70000,) and y.dtype == torch.int64 and set(y.unique().tolist()) == set(range(10))


def test_chunk_capped_to_one_gpu_buffer():
    assert rows_that_fit(784 * 4, 8) == MAX_CHUNK_BYTES // (784 * 4) // 8 * 8   # MNIST: ~10.7k steps of 8
    assert rows_that_fit(8, 8) == MAX_STEPS * 8                                 # spiral: the step cap binds
    assert chunk_rows(0.0, 1e-9, 2.0, 8, max_rows=96) == 96
