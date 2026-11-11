"""Bytes one job moves over the network, before and after the lossless measures of the network design
(docs/superpowers/specs/2026-11-10-network-design.md): byte-shuffled float tensors and zstd.

python -m scripts.measure_network <model> <batch> <steps>      e.g. nanogpt-baby 12 200
"""
import sys
from dataclasses import replace

from host.coordinator.engine import build_run
from host.coordinator.netdevice import split_chunk
from host.coordinator.store import compress_if_smaller, gzip_if_smaller
from host.encoding import encode_tensor_set
from host.experiments.config import RunConfig


def before(data: bytes) -> int:
    """Wire bytes as served until protocol 2: the gzip copy if it saves 10%."""
    return len(gzip_if_smaller(data) or data)


def after(data: bytes) -> int:
    """Wire bytes for a client that accepts zstd: the zstd copy if kept, else gzip if kept, else raw."""
    gz, zst = compress_if_smaller(data)
    return len(zst or gz or data)


def measure(model: str, batch: int, steps: int) -> dict:
    setup = build_run(replace(RunConfig(), model=model, batch_size=batch))
    idx = setup.train_idx[:batch * steps]
    idx = idx[:len(idx) // batch * batch]  # a small dataset may have fewer rows than asked for
    chunk = {"x": setup.x[idx], "y": setup.y[idx]}
    parts = split_chunk(chunk, batch)
    weights = {**setup.weights, **setup.consts}
    return {
        "steps": len(idx) // batch,
        "weights_raw": len(encode_tensor_set(weights)),
        "weights_before": before(encode_tensor_set(weights)),
        "weights_after": after(encode_tensor_set(weights, shuffle=True)),
        "chunk_raw": sum(len(encode_tensor_set(p)) for p in parts),
        "chunk_before": sum(before(encode_tensor_set(p)) for p in parts),
        "chunk_after": sum(after(encode_tensor_set(p, shuffle=True)) for p in parts),
        "upload": len(encode_tensor_set(setup.weights)),  # devices upload raw, unshuffled
    }


if __name__ == "__main__":
    model, batch, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    m = measure(model, batch, steps)
    mb = lambda n: f"{n / 1e6:8.3f} MB"  # noqa: E731
    print(f"{model}, batch {batch}, one job of {m['steps']} steps")
    for what in ("weights", "chunk"):
        print(f"  {what:<8} raw {mb(m[what + '_raw'])}   before {mb(m[what + '_before'])}   after {mb(m[what + '_after'])}"
              f"   ({m[what + '_after'] / m[what + '_before']:.1%} of before)")
    print(f"  upload   {mb(m['upload'])} (unchanged)")
    old = m["weights_before"] + m["chunk_before"] + m["upload"]
    new = m["weights_after"] + m["chunk_after"] + m["upload"]
    hit = m["chunk_after"] + m["upload"]
    print(f"  per job: before {mb(old)}   after {mb(new)} ({new / old:.1%})   after, weights cached {mb(hit)} ({hit / old:.1%})")
