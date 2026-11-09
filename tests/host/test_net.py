import asyncio
from dataclasses import replace

import aiohttp
import torch
from aiohttp.test_utils import TestServer

from host.coordinator.engine import Coordinator
from host.coordinator.server import Server
from host.experiments.replay import replay
from netclient import NetClient
from test_engine import BASE, events

NET = replace(BASE, max_rounds=3, timing_override=True, deadline_factor=50)


async def start(cfg, tmp_path, **server_options):
    c = Coordinator(cfg, [], tmp_path, wait_for_devices=True)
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
