"""Bytes one job moves over the network, before and after the lossless measures of the network design
(docs/superpowers/specs/2026-11-10-network-design.md): byte-shuffled float tensors and zstd.

python -m scripts.measure_network <model> <batch> <steps> [--weights float16] [--config <toml>]
e.g. nanogpt-baby 12 200

--weights float16: weights down as float16 (start_weights, encode_tensor_set(half=True)), results up as
encode_change of a real trained - start (M3 runs the job's chunk from start), as 2 byte planes as devices send it
(protocol 5). The raw size is what a run without `compress_uploads` sends; gzip (level 6, zlib's default, which the
browser's CompressionStream uses) is what a run with it sends.
--config: take the optimizer and lr (and data windows) from a run config, so the change is a real one; without it the
default RunConfig (SGD, lr 0.1) trains the chunk.
It also prints the host's time to encode a round's weights (once per round, shared by every device; with float16,
start_weights included) and, with float16, to decode one uploaded change.
"""
import gzip
import json
import struct
import sys
import time
from dataclasses import replace
from pathlib import Path

from host.coordinator.engine import build_run
from host.coordinator.netdevice import split_chunk
from host.coordinator.store import compress_if_smaller, gzip_if_smaller
from host.encoding import decode_tensor_set, encode_change, encode_tensor_set
from host.experiments.config import RunConfig, load_config
from host.interp import run_chunk
from host.transfer import start_weights


def before(data: bytes) -> int:
    """Wire bytes as served until protocol 2: the gzip copy if it saves 10%."""
    return len(gzip_if_smaller(data) or data)


def after(data: bytes) -> int:
    """Wire bytes for a client that accepts zstd: the zstd copy if kept, else gzip if kept, else raw."""
    gz, zst = compress_if_smaller(data)
    return len(zst or gz or data)


def payload(data: bytes) -> int:
    """A tensor set's tensor bytes (the header's nbytes summed): without its header and 256-byte padding, which are most
    of a tiny model's set (spec/encoding.md)."""
    hlen = struct.unpack_from("<I", data, 8)[0]
    return sum(e["nbytes"] for e in json.loads(data[12:12 + hlen])["tensors"])


def _timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def measure(model: str, batch: int, steps: int, weights: str = "float32", config: str | None = None) -> dict:
    if weights not in ("float32", "float16"):
        raise ValueError(f"weights must be float32 or float16, not {weights!r}")
    cfg = replace(load_config(Path(config)) if config else RunConfig(), model=model, batch_size=batch)
    setup = build_run(cfg)
    idx = setup.train_idx[:batch * steps]
    idx = idx[:len(idx) // batch * batch]  # a small dataset may have fewer rows than asked for
    chunk = {"x": setup.x[idx], "y": setup.y[idx]}
    parts = split_chunk(chunk, batch)
    if weights == "float16":
        # the host's work per round (async: per version), shared by every device: round, then encode the weights
        start, t_start = _timed(lambda: start_weights(setup.weights))  # what a device downloads and trains from
        down = {**start, **setup.consts}
        _, t_encode = _timed(lambda: encode_tensor_set(down, shuffle=True, half=True))
        trained, _ = run_chunk(setup.ir, down, chunk, {"lr": cfg.lr})  # the job's chunk with M3, from start
        up = encode_change({k: trained[k] - start[k] for k in start}, shuffle=True)
        _, t_decode = _timed(lambda: decode_tensor_set(up))  # per result: the host decodes the uploaded change
        return {
            "steps": len(idx) // batch,
            "start_seconds": t_start,
            "encode_seconds": t_start + t_encode,
            "decode_seconds": t_decode,
            "weights_raw": len(encode_tensor_set(down, half=True)),
            "weights_before": before(encode_tensor_set(down, half=True)),
            "weights_after": after(encode_tensor_set(down, shuffle=True, half=True)),
            "chunk_raw": sum(len(encode_tensor_set(p)) for p in parts),
            "chunk_before": sum(before(encode_tensor_set(p)) for p in parts),
            "chunk_after": sum(after(encode_tensor_set(p, shuffle=True)) for p in parts),
            "upload": len(up),  # raw: a run without compress_uploads
            "upload_payload": payload(up),
            "upload_zstd": after(up),  # for comparison: browsers cannot send zstd
            "upload_gzip": len(gzip.compress(up, 6, mtime=0)),  # a run with compress_uploads
            "upload_bytes": up,
        }
    weights = {**setup.weights, **setup.consts}
    _, t_encode = _timed(lambda: encode_tensor_set(weights, shuffle=True))
    return {
        "steps": len(idx) // batch,
        "encode_seconds": t_encode,
        "weights_raw": len(encode_tensor_set(weights)),
        "weights_before": before(encode_tensor_set(weights)),
        "weights_after": after(encode_tensor_set(weights, shuffle=True)),
        "chunk_raw": sum(len(encode_tensor_set(p)) for p in parts),
        "chunk_before": sum(before(encode_tensor_set(p)) for p in parts),
        "chunk_after": sum(after(encode_tensor_set(p, shuffle=True)) for p in parts),
        "upload": len(encode_tensor_set(setup.weights)),  # devices upload raw, unshuffled
        "upload_payload": payload(encode_tensor_set(setup.weights)),
    }


if __name__ == "__main__":
    args = sys.argv[1:]
    opts = {}
    for flag in ("--weights", "--config"):
        if flag in args:
            k = args.index(flag)
            opts[flag[2:]] = args[k + 1]
            del args[k:k + 2]
    model, batch, steps = args[0], int(args[1]), int(args[2])
    half = opts.get("weights", "float32") == "float16"
    m = measure(model, batch, steps, **opts)
    mb = lambda n: f"{n / 1e6:8.3f} MB"  # noqa: E731
    print(f"{model}, batch {batch}, one job of {m['steps']} steps" + (", weights float16" if half else ""))
    for what in ("weights", "chunk"):
        print(f"  {what:<8} raw {mb(m[what + '_raw'])}   before {mb(m[what + '_before'])}   after {mb(m[what + '_after'])}"
              f"   ({m[what + '_after'] / m[what + '_before']:.1%} of before)")
    if half:
        print(f"  host     encode {m['encode_seconds']:.3f} s per round (start_weights {m['start_seconds']:.3f} s), "
              f"once for every device; decode {m['decode_seconds']:.3f} s per uploaded change")
    else:
        print(f"  host     encode {m['encode_seconds']:.3f} s per round, once for every device")
    if half:
        print(f"  upload   {mb(m['upload'])} raw   gzip {mb(m['upload_gzip'])} ({m['upload_gzip'] / m['upload']:.1%}, "
              f"compress_uploads)   zstd {mb(m['upload_zstd'])}")
    else:
        print(f"  upload   {mb(m['upload'])} (unchanged)")
    old = m["weights_before"] + m["chunk_before"] + m["upload"]
    new = m["weights_after"] + m["chunk_after"] + m["upload"]
    hit = m["chunk_after"] + m["upload"]
    print(f"  per job: before {mb(old)}   after {mb(new)} ({new / old:.1%})   after, weights cached {mb(hit)} ({hit / old:.1%})")
    if half:
        gz = m["weights_after"] + m["chunk_after"] + m["upload_gzip"]
        print(f"  per job with compress_uploads: {mb(gz)} ({gz / old:.1%})")
