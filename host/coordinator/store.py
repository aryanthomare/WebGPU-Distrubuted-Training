"""Bulk objects served at GET /obj/<sha256> (spec/protocol.md): content-addressed and immutable.
Round-tagged objects are kept for the current and previous round only; untagged ones (the graph) for the whole run.
Each object may also have a gzip and a zstd copy, served to clients that accept them (protocol 2: gzip; 3: zstd)."""
import asyncio
import compression.zstd
import gzip
import zlib

from host.encoding import content_id


def gzip_if_smaller(data: bytes) -> bytes | None:
    """gzip level 1, kept only if it saves at least 10% (random-looking data such as weights is sent raw)."""
    gz = gzip.compress(data, compresslevel=1, mtime=0)
    return gz if len(gz) <= 0.9 * len(data) else None


def compress_if_smaller(data: bytes) -> tuple[bytes | None, bytes | None]:
    """(gzip level 1, zstd level 3), each kept only if it saves at least 10%."""
    zst = compression.zstd.compress(data, 3)
    return gzip_if_smaller(data), zst if len(zst) <= 0.9 * len(data) else None


class UploadTooLarge(Exception):
    """A gzip upload that inflates past its limit (spec/protocol.md, upload: 413)."""


def gunzip_capped(data: bytes, limit: int) -> bytes:
    """Inflate one complete gzip member (a protocol 5 change upload) to at most `limit` bytes, never holding more than
    `limit + 1` inflated bytes: UploadTooLarge past it, ValueError for anything but exactly one complete member."""
    d, out, rest = zlib.decompressobj(wbits=31), bytearray(), data
    try:
        while not d.eof:
            want = limit + 1 - len(out)
            chunk = d.decompress(rest, want)
            out += chunk
            if len(out) > limit:
                raise UploadTooLarge(f"inflates past {limit} bytes")
            rest = d.unconsumed_tail
            if not rest and len(chunk) < want:  # all input read and nothing held back: the member is cut short
                break
    except zlib.error as e:
        raise ValueError(str(e)) from None
    if not d.eof or d.unused_data:
        raise ValueError("not one complete gzip member")
    return bytes(out)


class ObjectStore:
    def __init__(self):
        self._data: dict[str, bytes] = {}
        self._gzip: dict[str, bytes] = {}
        self._zstd: dict[str, bytes] = {}
        self._compressing: dict[str, asyncio.Future] = {}  # concurrent puts of the same bytes share one gzip
        self._round: dict[str, int | None] = {}  # None = keep for the whole run
        self._pruned_at: int | None = None  # the round the last prune ran for: once per round, not on every put
        # the oldest tag still needed, given the newest: the previous round in sync mode; the coordinator replaces it
        # (async mode tags by job number, and an unfinished older job still downloads its parts)
        self.keep_from = lambda rnd: rnd - 1

    def put(self, data: bytes, rnd: int | None = None, gz: bytes | None = None, cid: str | None = None,
            zst: bytes | None = None) -> str:
        cid = cid or content_id(data)
        if gz is not None:
            self._gzip[cid] = gz
        if zst is not None:
            self._zstd[cid] = zst
        old = self._round.get(cid, rnd) if cid in self._data else rnd
        self._data[cid] = data
        self._round[cid] = None if old is None or rnd is None else max(old, rnd)
        if rnd is not None and (self._pruned_at is None or rnd > self._pruned_at):
            self._pruned_at = rnd
            floor = self.keep_from(rnd)
            for k in [k for k, r in self._round.items() if r is not None and r < floor]:
                del self._data[k], self._round[k]
                self._gzip.pop(k, None)
                self._zstd.pop(k, None)
        return cid

    async def put_async(self, data: bytes, rnd: int | None = None) -> str:
        """put, with the hashing and gzip on a worker thread (25 MB costs ~50 ms); identical bytes are compressed once."""
        # shortcut: each caller still hashes its own copy (~1 ms per MB); encode shared objects once if that shows up
        cid = await asyncio.to_thread(content_id, data)
        if cid in self._data:
            return self.put(data, rnd, cid=cid)
        job = self._compressing.get(cid)
        if job is None:
            job = self._compressing[cid] = asyncio.ensure_future(asyncio.to_thread(compress_if_smaller, data))
            job.add_done_callback(lambda _: self._compressing.pop(cid, None))
        gz, zst = await job
        return self.put(data, rnd, gz, cid, zst)

    def get_gzip(self, cid: str) -> bytes | None:
        return self._gzip.get(cid)

    def get_zstd(self, cid: str) -> bytes | None:
        return self._zstd.get(cid)

    def wire_size(self, cid: str, zstd: bool = False) -> int:
        """Bytes a client downloads for this object: the zstd copy if it accepts zstd, else the gzip copy."""
        if zstd and cid in self._zstd:
            return len(self._zstd[cid])
        return len(self._gzip[cid]) if cid in self._gzip else len(self._data[cid])

    def get(self, cid: str) -> bytes | None:
        return self._data.get(cid)
