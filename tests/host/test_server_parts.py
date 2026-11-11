import hashlib
import ssl

from cryptography import x509

from host.coordinator.cert import ensure_cert
from host.coordinator.store import ObjectStore


def test_cert_reused_then_regenerated_for_new_ip(tmp_path):     # Review Focus 5
    c1, k1 = ensure_cert(tmp_path, ["localhost"], ["127.0.0.1", "192.168.1.5"])
    first = c1.read_bytes()
    ensure_cert(tmp_path, ["localhost"], ["127.0.0.1", "192.168.1.5"])
    assert c1.read_bytes() == first
    c2, _ = ensure_cert(tmp_path, ["localhost"], ["127.0.0.1", "10.0.0.7"])
    cert = x509.load_pem_x509_certificate(c2.read_bytes())
    san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert "10.0.0.7" in [str(i) for i in san.get_values_for_type(x509.IPAddress)]
    assert "localhost" in san.get_values_for_type(x509.DNSName)
    assert c2.read_bytes() != first
    ssl.create_default_context().load_cert_chain(c2, k1)    # the key file matches the new cert


def test_store_content_ids_and_retention():
    s = ObjectStore()
    g = s.put(b"graph")
    a = s.put(b"w1", rnd=1)
    b = s.put(b"w2", rnd=2)
    assert a == hashlib.sha256(b"w1").hexdigest() and s.get(a) == b"w1"
    s.put(b"w3", rnd=3)
    assert s.get(a) is None and s.get(b) == b"w2" and s.get(g) == b"graph"
    assert s.get("0" * 64) is None


def test_store_put_cost_does_not_grow_with_what_it_holds():   # scaling simulation 2026-11-08: pruned on every put, O(N^2)
    import time
    s = ObjectStore()
    old = [s.put(i.to_bytes(4, "little") + b"a", rnd=1) for i in range(6000)]
    start = time.perf_counter()
    new = [s.put(i.to_bytes(4, "little") + b"b", rnd=2) for i in range(6000)]
    assert time.perf_counter() - start < 0.25           # scanning 6000+ entries on each put took about 1 s
    s.put(b"next", rnd=3)
    assert all(s.get(c) is None for c in old) and all(s.get(c) is not None for c in new)   # same retention as before


# compression on bulk downloads (protocol 2)
def test_gzip_kept_only_when_it_helps():
    import gzip
    import os
    from host.coordinator.store import gzip_if_smaller
    gz = gzip_if_smaller(bytes(100_000))
    assert gzip.decompress(gz) == bytes(100_000) and len(gz) < 10_000
    assert gzip_if_smaller(os.urandom(100_000)) is None


def test_put_async_stores_gzip_and_wire_size():
    import asyncio
    import gzip
    import os
    from host.encoding import content_id
    store = ObjectStore()
    cid = asyncio.run(store.put_async(bytes(50_000), 1))
    assert cid == content_id(bytes(50_000)) and store.get(cid) == bytes(50_000)
    assert gzip.decompress(store.get_gzip(cid)) == bytes(50_000) and store.wire_size(cid) == len(store.get_gzip(cid))
    noise = os.urandom(1000)
    nid = asyncio.run(store.put_async(noise, 1))
    assert store.get_gzip(nid) is None and store.wire_size(nid) == 1000


def test_put_async_compresses_identical_bytes_once(monkeypatch):   # one round's weights go to every device
    import asyncio
    import host.coordinator.store as store_mod
    calls = []
    real = store_mod.gzip_if_smaller
    monkeypatch.setattr(store_mod, "gzip_if_smaller", lambda d: calls.append(1) or real(d))
    store = ObjectStore()

    async def main():
        await store.put_async(bytes(5000), 1)
        await store.put_async(bytes(5000), 1)
        await asyncio.gather(*(store.put_async(bytes(7000), 2) for _ in range(8)))   # probes run concurrently
    asyncio.run(main())
    assert len(calls) == 2


def test_split_chunk_whole_batches_in_order():               # chunks in parts (protocol 2)
    import torch
    from host.coordinator.netdevice import split_chunk
    chunk = {"x": torch.arange(80).float().view(40, 2), "y": torch.arange(40)}   # 8 + 8 = 16 bytes per row
    parts = split_chunk(chunk, 8, max_bytes=16 * 16)
    assert [len(p["y"]) for p in parts] == [16, 16, 8]
    assert all(torch.equal(torch.cat([p[k] for p in parts]), chunk[k]) for k in chunk)
    assert [len(p["y"]) for p in split_chunk(chunk, 8, max_bytes=1)] == [8] * 5    # one batch over the limit
    assert len(split_chunk(chunk, 8, max_bytes=10**9)) == 1


# ---- zstd copies (network design, section 2) ----
def test_store_keeps_zstd_only_when_it_saves_10_percent():
    import asyncio
    import compression.zstd as zstd
    import os
    store = ObjectStore()
    text = b"the quick brown fox " * 5000
    cid = asyncio.run(store.put_async(text, 1))
    assert zstd.decompress(store.get_zstd(cid)) == text and store.get_gzip(cid) is not None
    nid = asyncio.run(store.put_async(os.urandom(50_000), 1))
    assert store.get_zstd(nid) is None and store.get_gzip(nid) is None


def test_wire_size_by_accepted_encoding():
    import asyncio
    import os
    store = ObjectStore()
    text = b"the quick brown fox " * 5000
    cid = asyncio.run(store.put_async(text, 1))
    assert store.wire_size(cid, zstd=True) == len(store.get_zstd(cid)) < store.wire_size(cid) == len(store.get_gzip(cid))
    nid = asyncio.run(store.put_async(os.urandom(1000), 1))
    assert store.wire_size(nid, zstd=True) == store.wire_size(nid) == 1000


def test_sent_wire_bytes_follow_the_device():
    import asyncio
    from host.coordinator.netdevice import NetDevice

    class Log:
        events = []

        def event(self, kind, **f):
            self.events.append(f)

    store, log = ObjectStore(), Log()
    cid = asyncio.run(store.put_async(b"abcabcabd" * 20_000, 1))
    for zstd in (True, False):
        dev = NetDevice("d", "d", {}, None, store, "g", log)
        dev.accepts_zstd = zstd
        dev._sent(1, "job", {"chunk": 180_000}, [cid])
    with_zstd, without = log.events
    assert with_zstd["bytes"] == without["bytes"] == 180_000
    assert with_zstd["wire_bytes"] == len(store.get_zstd(cid)) < without["wire_bytes"] == len(store.get_gzip(cid))
