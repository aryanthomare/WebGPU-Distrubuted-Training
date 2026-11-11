"""Benchmark jobs for an open device/bench/agent.html: queued from this PC, taken once each, results written."""
import asyncio
import json

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from host.coordinator.bench_queue import BenchQueue, is_local

IPHONE = "Mozilla/5.0 (iPhone; CPU iPhone OS 26_5 like Mac OS X) CriOS/157.0"
MAC = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Chrome/157.0"


async def client_for(tmp_path):
    app = web.Application()
    BenchQueue(tmp_path / "bench").add_routes(app)
    client = TestClient(TestServer(app))
    await client.start_server()
    return client


def test_a_queued_job_is_handed_out_once_to_a_matching_device_and_its_result_written(tmp_path):
    async def main():
        cl = await client_for(tmp_path)
        try:
            r = await cl.post("/bench/queue", json=[{"graph": "nanogpt-baby_b12.json", "steps": 200, "device": "iphone"},
                                                    {"graph": "lenet5_b32.json"}])
            assert r.status == 200 and (await r.json())["queued"] == [1, 2]
            mac = await cl.get("/bench/next", headers={"User-Agent": MAC})  # the iPhone's job is skipped, not taken
            assert (await mac.json())["graph"] == "lenet5_b32.json"
            assert (await cl.get("/bench/next", headers={"User-Agent": MAC})).status == 204
            job = await (await cl.get("/bench/next", headers={"User-Agent": IPHONE})).json()
            assert job == {"id": 1, "graph": "nanogpt-baby_b12.json", "steps": 200, "device": "iphone", "remaining": 0}
            assert (await cl.get("/bench/next", headers={"User-Agent": IPHONE})).status == 204
            r = await cl.post("/bench/result", json={"job": job, "stepMs": 39.5}, headers={"User-Agent": IPHONE})
            assert r.status == 200
        finally:
            await cl.close()

    asyncio.run(main())
    [path] = (tmp_path / "bench").glob("*.jsonl")
    [line] = path.read_text(encoding="utf-8").splitlines()
    rec = json.loads(line)
    assert rec["job"]["id"] == 1 and rec["stepMs"] == 39.5 and rec["user_agent"] == IPHONE and "t" in rec


def test_jobs_without_a_graph_are_refused(tmp_path):
    async def main():
        cl = await client_for(tmp_path)
        try:
            assert (await cl.post("/bench/queue", json=[{"steps": 4}])).status == 400
            assert (await cl.post("/bench/queue", json="x")).status == 400
            assert (await cl.get("/bench/next")).status == 204  # nothing was queued
        finally:
            await cl.close()

    asyncio.run(main())


def test_only_this_pc_may_queue():
    assert is_local("127.0.0.1") and is_local("::1")
    assert not is_local("192.168.2.237") and not is_local(None)


def test_the_host_server_serves_the_bench_routes(tmp_path):
    from test_net import NET, start

    async def main():
        c, server, base = await start(NET, tmp_path, bench_dir=tmp_path / "bench")
        try:
            async with aiohttp.ClientSession() as s, s.get(base + "bench/next") as r:
                return r.status
        finally:
            await server.close()

    assert asyncio.run(main()) == 204


def test_each_job_says_how_many_more_are_queued_for_that_device(tmp_path):
    async def main():
        cl = await client_for(tmp_path)
        try:
            await cl.post("/bench/queue", json=[{"graph": "a.json", "device": "iphone"}, {"graph": "m.json", "device": "macintosh"},
                                                {"graph": "b.json", "device": "iphone"}, {"graph": "c.json"}])
            got = []
            for _ in range(3):
                job = await (await cl.get("/bench/next", headers={"User-Agent": IPHONE})).json()
                got.append((job["graph"], job["remaining"]))
            return got
        finally:
            await cl.close()

    assert asyncio.run(main()) == [("a.json", 2), ("b.json", 1), ("c.json", 0)]  # the Mac's job isn't counted
