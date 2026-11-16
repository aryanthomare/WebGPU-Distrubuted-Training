import asyncio
from dataclasses import replace

import aiohttp
import pytest
import torch
from aiohttp.test_utils import TestServer

from host.coordinator.async_engine import make_coordinator
from host.coordinator.engine import Coordinator
from host.coordinator.server import Server
from host.experiments.replay import replay
from netclient import NetClient
from test_engine import BASE, events

NET = replace(BASE, max_rounds=3, timing_override=True, deadline_factor=50)


async def start(cfg, tmp_path, **server_options):
    c = make_coordinator(cfg, [], tmp_path, wait_for_devices=True)
    srv = Server(c, **server_options)
    server = TestServer(srv.app)
    server.wgdt = srv  # the Server object, for tests that set or inspect it
    await server.start_server()
    return c, server, str(server.make_url("/"))


def test_two_net_devices_train_and_replay_exactly(tmp_path):
    async def main():
        c, server, base = await start(NET, tmp_path)
        clients = [asyncio.create_task(NetClient(base, d).run()) for d in ("dev-a", "dev-b")]
        s = await c.run_async()
        await asyncio.wait_for(asyncio.gather(*clients), 10)
        await server.close()
        return c, s

    c, s = asyncio.run(main())
    assert s.rounds == 3 and s.stopped_by == "max_rounds"
    ev = events(s)
    assert {e["device"] for e in ev if e["event"] == "joined"} == {"dev-a", "dev-b"}
    assert sum(e["event"] == "result" for e in ev) == 6
    assert not any(e["event"] == "dropped" for e in ev)
    sent = [e for e in ev if e["event"] == "sent"]
    assert sent and all(isinstance(e["wire_bytes"], int) and e["wire_bytes"] <= e["bytes"] for e in sent)
    replayed = replay(s.run_dir)                     # both sides run M3: exact
    assert all(torch.equal(replayed[k], c.weights[k]) for k in c.weights)


def test_serves_page_modules_and_objects(tmp_path):
    async def main():
        c, server, base = await start(NET, tmp_path)
        async with aiohttp.ClientSession() as http:
            async with http.get(base) as r:
                page = (r.status, r.content_type)
            async with http.get(base + "device/runtime.js") as r:
                js = (r.status, r.content_type)
            async with http.get(base + "obj/" + "0" * 64) as r:
                missing = r.status
        c.stop()
        await c.run_async()
        await server.close()
        return page, js, missing

    page, js, missing = asyncio.run(main())
    assert page == (200, "text/html")
    assert js == (200, "text/javascript")
    assert missing == 404


def test_pages_and_modules_are_never_served_stale(tmp_path):   # an iPhone kept running a cached device page
    async def main():
        c, server, base = await start(NET, tmp_path)
        got = {}
        async with aiohttp.ClientSession() as http:
            for path in ("", "device/agent/page.js", "device/agent/awake.js", "dashboard", "dashboard/app.js"):
                async with http.get(base + path) as r:
                    got[path] = (r.status, r.headers.get("Cache-Control"))
            async with http.get(base + "obj/" + server.wgdt.graph_id) as r:
                got["obj"] = (r.status, r.headers.get("Cache-Control"))
        c.stop()
        await c.run_async()
        await server.close()
        return got

    got = asyncio.run(main())
    assert {k: v for k, v in got.items() if k != "obj"} == {k: (200, "no-cache") for k in got if k != "obj"}
    assert got["obj"] == (200, "public, max-age=31536000, immutable")   # content-addressed: cached for good


def test_obj_is_gzipped_only_for_clients_that_accept_it(tmp_path):
    import gzip
    from host.coordinator.store import gzip_if_smaller
    data = bytes(100_000)

    async def main():
        c, server, base = await start(NET, tmp_path)
        cid = server.wgdt.store.put(data, gz=gzip_if_smaller(data))
        got = {}
        async with aiohttp.ClientSession(auto_decompress=False) as http:
            for enc in ("gzip, deflate", "identity"):
                async with http.get(base + "obj/" + cid, headers={"Accept-Encoding": enc}) as r:
                    got[enc] = (r.headers.get("Content-Encoding"), r.headers.get("Cache-Control"), await r.read())
        c.stop()
        await c.run_async()
        await server.close()
        return got

    got = asyncio.run(main())
    enc, cache, body = got["gzip, deflate"]
    assert enc == "gzip" and gzip.decompress(body) == data and cache == "public, max-age=31536000, immutable"
    enc, cache, body = got["identity"]
    assert enc is None and body == data and cache == "public, max-age=31536000, immutable"


def test_chunk_parts_train_and_replay_exactly(tmp_path, monkeypatch):
    import host.coordinator.netdevice as netdevice
    monkeypatch.setattr(netdevice, "PART_BYTES", 200)        # spiral rows are 16 bytes: parts of 8 rows

    async def main():
        c, server, base = await start(NET, tmp_path)
        clients = [asyncio.create_task(NetClient(base, d).run()) for d in ("dev-a", "dev-b")]
        s = await c.run_async()
        await asyncio.wait_for(asyncio.gather(*clients), 10)
        await server.close()
        return c, s

    c, s = asyncio.run(main())
    ev = events(s)
    assert s.rounds == 3 and not any(e["event"] == "dropped" for e in ev)
    assert max(e.get("chunk_parts", 0) for e in ev if e["event"] == "sent") > 1
    replayed = replay(s.run_dir)
    assert all(torch.equal(replayed[k], c.weights[k]) for k in c.weights)


# ---- zstd and shuffled downloads (network design, sections 2-3) ----
def test_obj_serves_zstd_gzip_or_raw(tmp_path):
    import compression.zstd as zstd
    import gzip
    import os
    from host.coordinator.store import compress_if_smaller
    text, noise = b"the quick brown fox " * 5000, os.urandom(20_000)

    async def main():
        c, server, base = await start(NET, tmp_path)
        store = server.wgdt.store
        gz, zst = compress_if_smaller(text)
        ids = {"text": store.put(text, gz=gz, zst=zst), "noise": store.put(noise)}
        got = {}
        async with aiohttp.ClientSession(auto_decompress=False) as http:
            for what, cid in ids.items():
                for enc in ("gzip, deflate, br, zstd", "gzip, deflate", "identity"):
                    async with http.get(base + "obj/" + cid, headers={"Accept-Encoding": enc}) as r:
                        got[what, enc] = (r.headers.get("Content-Encoding"), await r.read())
                        assert r.headers.get("Vary") == "Accept-Encoding"  # final review I2: two encodings, one URL
        c.stop()
        await c.run_async()
        await server.close()
        return got

    got = asyncio.run(main())
    enc, body = got["text", "gzip, deflate, br, zstd"]
    assert enc == "zstd" and zstd.decompress(body) == text
    enc, body = got["text", "gzip, deflate"]
    assert enc == "gzip" and gzip.decompress(body) == text
    assert got["text", "identity"] == (None, text)
    assert all(got["noise", e] == (None, noise) for e in ("gzip, deflate, br, zstd", "gzip, deflate", "identity"))


class RawKeeper(NetClient):
    async def on_probe(self, msg):
        self.raw = getattr(self, "raw", []) + [await self.get(msg["weights_id"])]
        await super().on_probe(msg)


def test_served_weights_are_shuffled_and_decode_identically(tmp_path):
    import json
    import struct
    from host.coordinator.engine import build_run
    from host.encoding import decode_tensor_set
    from host.experiments.replay import compare

    async def main():
        c, server, base = await start(NET, tmp_path)
        clients = [RawKeeper(base, "dev-a", encodings="zstd"), RawKeeper(base, "dev-b", encodings="identity")]
        tasks = [asyncio.create_task(cl.run()) for cl in clients]
        s = await c.run_async()
        await asyncio.wait_for(asyncio.gather(*tasks), 10)
        await server.close()
        return s, clients

    s, clients = asyncio.run(main())
    start_weights = build_run(NET).weights
    for cl in clients:
        raw = cl.raw[0]  # round 1: the run's initial weights
        hlen = struct.unpack_from("<I", raw, 8)[0]
        assert all(e.get("shuffle") == 4 for e in json.loads(raw[12:12 + hlen])["tensors"])
        got = decode_tensor_set(raw)
        assert all(torch.equal(got[k], start_weights[k]) for k in start_weights)
    assert compare(s.run_dir)["max_rel_err"] == 0.0  # training through shuffled, compressed downloads is exact


def _probe_weight_bytes(ev):
    return [e["parts"]["weights"] for e in ev if e["event"] == "sent" and e["what"] == "probe"
            and "weights" in e["parts"]]


def test_float16_run_over_the_network(tmp_path):   # docs/superpowers/specs/2026-11-13-float16-transfer-design.md
    async def one(cfg, path):
        c, server, base = await start(cfg, path)
        clients = [asyncio.create_task(NetClient(base, d).run()) for d in ("dev-a", "dev-b")]
        s = await c.run_async()
        await asyncio.wait_for(asyncio.gather(*clients), 10)
        await server.close()
        return c, s

    c, s = asyncio.run(one(replace(NET, weights="float16"), tmp_path / "f16"))
    assert s.rounds == 3 and s.stopped_by == "max_rounds"
    ev = events(s)
    assert not any(e["event"] == "dropped" for e in ev)
    assert sum(e["event"] == "result" for e in ev) == 6
    assert all(v["ok"] for v in (e for e in ev if e["event"] == "verify"))
    replayed = replay(s.run_dir)
    assert all(torch.equal(replayed[k], c.weights[k]) for k in c.weights)
    _, s32 = asyncio.run(one(NET, tmp_path / "f32"))
    f16, f32 = _probe_weight_bytes(ev), _probe_weight_bytes(events(s32))
    assert f16 and f32 and sum(f16) < sum(f32)


def _count_weight_encodes(monkeypatch):
    """Every encode of a probe's weights (the calls that pass `half`), as (id of the start dict, bytes' content id)."""
    import host.coordinator.netdevice as nd
    from host.encoding import content_id
    calls, real = [], nd.encode_tensor_set

    def counting(tensors, *a, **kw):
        out = real(tensors, *a, **kw)
        if "half" in kw:
            calls.append((id(tensors), content_id(out)))
        return out

    monkeypatch.setattr(nd, "encode_tensor_set", counting)
    return calls


@pytest.mark.parametrize("weights", ["float16", "float32"])
def test_a_round_encodes_its_weights_once_for_every_device(tmp_path, monkeypatch, weights):  # final review, Imp. 1
    calls = _count_weight_encodes(monkeypatch)

    async def main():
        c, server, base = await start(replace(NET, weights=weights, min_devices=3), tmp_path)
        clients = [asyncio.create_task(NetClient(base, d).run()) for d in ("dev-a", "dev-b", "dev-c")]
        s = await c.run_async()
        await asyncio.wait_for(asyncio.gather(*clients), 10)
        await server.close()
        return c, s

    c, s = asyncio.run(main())
    ev = events(s)
    assert s.rounds == 3 and not any(e["event"] == "dropped" for e in ev)
    assert sum(e["event"] == "probe" for e in ev) == 9
    assert len(calls) == 3  # one encode per round, not one per device
    assert len({cid for _, cid in calls}) == 3  # each round's weights differ: no bytes reused across rounds
    replayed = replay(s.run_dir)
    assert all(torch.equal(replayed[k], c.weights[k]) for k in c.weights)


def test_an_async_version_is_encoded_once_and_never_reused_for_another(tmp_path, monkeypatch):  # final review, Imp. 1
    calls = _count_weight_encodes(monkeypatch)
    cfg = replace(NET, weights="float16", mode="async", buffer=2, max_rounds=4, min_devices=2)

    async def main():
        c, server, base = await start(cfg, tmp_path)
        clients = [NetClient(base, d) for d in ("dev-a", "dev-b")]
        tasks = [asyncio.create_task(cl.run()) for cl in clients]
        s = await c.run_async()
        await asyncio.wait_for(asyncio.gather(*tasks), 10)
        await server.close()
        return s, clients

    s, clients = asyncio.run(main())
    ev = events(s)
    versions = {e["job"]: e["round"] for e in ev if e["event"] == "job_start"}
    probes = [m for cl in clients for m in cl.received if m.get("type") == "probe"]
    assert len(calls) == len(set(versions.values())) < len(probes)  # once per version, shared by its jobs
    by_version = {}
    for m in probes:
        by_version.setdefault(versions[m["round"]], set()).add(m["weights_id"])
    assert all(len(ids) == 1 for ids in by_version.values())  # a version's jobs all get the same bytes
    assert len(set().union(*by_version.values())) == len(by_version)  # different versions, different bytes


def test_async_float16_run_with_gzip_uploads(tmp_path):  # lossless float16 plan, Review Focus 5
    cfg = replace(NET, weights="float16", compress_uploads=True, mode="async", buffer=2, max_rounds=4, min_devices=2)

    async def main():
        c, server, base = await start(cfg, tmp_path)
        clients = [NetClient(base, d) for d in ("dev-a", "dev-b")]
        tasks = [asyncio.create_task(cl.run()) for cl in clients]
        s = await c.run_async()
        await asyncio.wait_for(asyncio.gather(*tasks), 10)
        await server.close()
        return s, clients

    s, clients = asyncio.run(main())
    ev = events(s)
    jobs = [m for cl in clients for m in cl.received if m.get("type") == "job"]
    assert jobs and all(m.get("upload_encoding") == "gzip" for m in jobs)
    assert not any(e["event"] in ("dropped", "upload_rejected") for e in ev)
    assert all(v["ok"] for v in (e for e in ev if e["event"] == "verify"))
    assert any(e["event"] == "uploaded" and e["wire_bytes"] < e["bytes"] for e in ev)
