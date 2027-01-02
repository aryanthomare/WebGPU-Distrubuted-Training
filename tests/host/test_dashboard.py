"""Build step 5a: event enrichments and the dashboard WebSocket role."""
import asyncio
import json
from dataclasses import replace

import aiohttp
import yarl

from netclient import NetClient
from test_engine import events
from test_net import NET, start
from test_server import until


async def run_two_net_devices(tmp_path, **changes):
    c, server, base = await start(replace(NET, **changes), tmp_path)
    clients = [asyncio.create_task(NetClient(base, d).run()) for d in ("dev-a", "dev-b")]
    s = await c.run_async()
    await asyncio.wait_for(asyncio.gather(*clients), 10)
    await server.close()
    return c, s


def test_events_have_time_gpu_ms_and_uploads(tmp_path):
    c, s = asyncio.run(run_two_net_devices(tmp_path, max_rounds=2))
    ev = events(s)
    assert all(isinstance(e["t"], float) for e in ev)
    assert all(e["gpu_ms"] == 0.0 for e in ev if e["event"] in ("probe", "result"))
    assert sum(e["event"] == "uploaded" for e in ev) == 4


class Dash:
    """A dashboard client: hello -> welcome -> snapshot, then collects messages until run_state done."""
    def __init__(self, base):
        self.base, self.msgs = base, []

    async def open(self):
        self.http = aiohttp.ClientSession()
        self.ws = await self.http.ws_connect(self.base + "ws")
        await self.ws.send_json({"type": "hello", "role": "dashboard", "protocol": 6})
        self.welcome = await self.ws.receive_json()
        self.snapshot = await self.ws.receive_json()
        return self

    async def collect(self):
        async for m in self.ws:
            if m.type != aiohttp.WSMsgType.TEXT:
                break
            msg = json.loads(m.data)
            self.msgs.append(msg)
            if msg.get("type") == "run_state" and msg.get("state") == "done":
                break

    def live(self):
        return [m["event"] for m in self.msgs if m["type"] == "event"]

    async def close(self):
        await self.ws.close()
        await self.http.close()


def stripped(e):
    e = dict(e)
    if "samples" in e:
        e["n_samples"] = len(e.pop("samples"))
    if "losses" in e:
        losses = e.pop("losses")
        e["n_losses"], e["last_loss"] = len(losses), (losses[-1] if losses else None)
    return e


def test_dashboard_gets_snapshot_then_live_events(tmp_path):
    async def main():
        c, server, base = await start(NET, tmp_path)
        dash = await Dash(base).open()
        collector = asyncio.create_task(dash.collect())
        clients = [asyncio.create_task(NetClient(base, d).run()) for d in ("dev-a", "dev-b")]
        s = await c.run_async()
        await asyncio.wait_for(collector, 10)
        await asyncio.gather(*clients)
        await dash.close()
        await server.close()
        return dash, s

    dash, s = asyncio.run(main())
    assert dash.welcome["accepted"] is True and "session_token" not in dash.welcome
    run = dash.snapshot["run"]
    assert dash.snapshot["type"] == "snapshot"
    assert (run["name"], run["state"], run["batch_size"], run["view"]) == (NET.name, "waiting", 8, "boundary")
    assert dash.snapshot["history"] + dash.live() == [stripped(e) for e in events(s)]
    assert not any("samples" in e or "losses" in e for e in dash.live())
    states = [m["state"] for m in dash.msgs if m["type"] == "run_state"]
    assert "running" in states and states[-1] == "done"


def test_dashboard_opened_mid_run_gets_full_history(tmp_path):   # Review Focus 1
    async def main():
        c, server, base = await start(replace(NET, max_rounds=4), tmp_path)
        clients = [asyncio.create_task(NetClient(base, d).run()) for d in ("dev-a", "dev-b")]
        run = asyncio.create_task(c.run_async())
        await until(lambda: c.round >= 3)  # round 1's evaluation is logged before round 3 starts, not before round 2
        dash = await Dash(base).open()
        logged = [stripped(json.loads(line)) for line in (c.log.dir / "events.jsonl").read_text().splitlines()]
        await run
        await asyncio.gather(*clients)
        await dash.close()
        await server.close()
        return dash.snapshot["history"], logged

    history, logged = asyncio.run(main())
    assert any(e["event"] == "eval" and e["round"] == 1 for e in history)
    assert history == logged[:len(history)]


def test_snapshot_stays_small(tmp_path):                         # Review Focus 2
    async def main():
        c, server, base = await start(replace(NET, target_seconds=2.0), tmp_path)
        clients = [asyncio.create_task(NetClient(base, d).run()) for d in ("dev-a", "dev-b")]
        await c.run_async()
        await asyncio.gather(*clients)
        dash = await Dash(base).open()
        size = len(json.dumps(dash.snapshot))
        logged = sum((c.log.dir / f).stat().st_size for f in ("events.jsonl", "samples.bin", "losses.bin"))  # 5e
        await dash.close()
        await server.close()
        return size, logged

    size, logged = asyncio.run(main())
    assert logged > 50_000 and size < 20_000, (size, logged)


def test_dashboard_disconnect_does_not_affect_run(tmp_path):     # Review Focus 5
    async def main():
        c, server, base = await start(replace(NET, max_rounds=4), tmp_path)
        dash = await Dash(base).open()
        clients = [asyncio.create_task(NetClient(base, d).run()) for d in ("dev-a", "dev-b")]
        run = asyncio.create_task(c.run_async())
        await until(lambda: c.round >= 2)
        await dash.close()
        s = await run
        await asyncio.gather(*clients)
        await server.close()
        return s

    s = asyncio.run(main())
    assert s.rounds == 4 and sum(e["event"] == "result" for e in events(s)) == 8


def test_dashboard_stop_is_graceful_and_idempotent(tmp_path):    # Review Focus 3
    async def main():
        c, server, base = await start(replace(NET, max_rounds=50), tmp_path)
        clients = [asyncio.create_task(NetClient(base, d).run()) for d in ("dev-a", "dev-b")]
        run = asyncio.create_task(c.run_async())
        await until(lambda: c.round >= 1)
        dashes = [await Dash(base).open() for _ in range(2)]
        for d in dashes:
            await d.ws.send_json({"type": "stop", "force": False})
        s = await asyncio.wait_for(run, 30)
        await asyncio.gather(*clients)
        for d in dashes:
            await d.close()
        await server.close()
        return s

    s = asyncio.run(main())
    assert s.stopped_by == "stop" and s.rounds <= 3
    stops = [e for e in events(s) if e["event"] == "stop_requested"]
    assert [(e["source"], e["force"]) for e in stops] == [("dashboard", False)] * 2
    assert (s.run_dir / "checkpoints" / f"round-{s.rounds:05d}.wgts").exists()


def test_dashboard_force_stop_calls_hook(tmp_path):
    calls = []

    async def main():
        c, server, base = await start(NET, tmp_path, on_force_stop=lambda: calls.append(1))
        d = await Dash(base).open()
        await d.ws.send_json({"type": "stop", "force": True})
        await until(lambda: calls)
        await d.close()
        c2, server2, base2 = await start(NET, tmp_path / "nohook")
        d2 = await Dash(base2).open()
        await d2.ws.send_json({"type": "stop", "force": True})
        await until(lambda: c2.state == "stopping")
        await d2.close()
        for coord in (c, c2):
            coord.stop()
            await coord.run_async()
        await server.close()
        await server2.close()

    asyncio.run(main())
    assert calls == [1]


def test_join_qr_and_dashboard_page(tmp_path):
    async def main():
        c, server, base = await start(NET, tmp_path)
        out = []
        async with aiohttp.ClientSession() as http:
            async with http.get(base + "join-qr.svg") as r:
                out.append(r.status)
            server.wgdt.join_url = "https://192.168.1.5:8443/"
            async with http.get(base + "join-qr.svg") as r:
                out += [r.status, r.content_type, 'xmlns="http://www.w3.org/2000/svg"' in await r.text()]  # standalone image
            async with http.get(base + "dashboard") as r:
                out += [r.status, r.content_type]
        c.stop()
        await c.run_async()
        await server.close()
        return out

    assert asyncio.run(main()) == [404, 200, "image/svg+xml", True, 200, "text/html"]


def test_m3_fixtures_are_served_for_phone_checks(tmp_path):  # bench jobs that run tests/cases.js on a device
    async def main():
        c, server, base = await start(NET, tmp_path)
        out = []
        async with aiohttp.ClientSession() as http:
            async with http.get(base + "fixtures/ir/spiral_mlp/graph.json") as r:
                out += [r.status, "nodes" in await r.json(content_type=None)]
            async with http.get(base + "fixtures/kernels/spiral_probe/env.wgts") as r:
                out.append(r.status)
            # encoded, so the client does not clean up the ".." itself and the request reaches the static route
            async with http.get(yarl.URL(base + "fixtures/ir/%2e%2e/%2e%2e/host/serve.py", encoded=True)) as r:
                out.append(r.status == 200)
        c.stop()
        await c.run_async()
        await server.close()
        return out

    assert asyncio.run(main()) == [200, True, 200, False]


def test_transfer_fixtures_are_served_for_phone_checks(tmp_path):  # float16 transfer checks in tests/cases.js fetch these
    async def main():
        c, server, base = await start(NET, tmp_path)
        out = []
        async with aiohttp.ClientSession() as http:
            async with http.get(base + "fixtures/transfer/f16_vectors.json") as r:
                out += [r.status, r.status == 200 and "cases" in await r.json(content_type=None)]
            for name in ("sizes.json", "spiral_start.wgts", "spiral_change.wgts"):
                async with http.get(base + "fixtures/transfer/" + name) as r:
                    out.append(r.status)
        c.stop()
        await c.run_async()
        await server.close()
        return out

    assert asyncio.run(main()) == [200, True, 200, 200, 200]


def test_spiral_boundary_shape_and_agreement():
    import torch
    from host.coordinator.views import spiral_boundary
    from host.models import MODELS
    model_fn, _, data_fn = MODELS["spiral"]
    model = model_fn(0)
    weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    x, y = data_fn()
    v = spiral_boundary(model, weights, x[:100], y[:100], n=48)
    assert v["kind"] == "boundary" and v["n"] == 48 and v["extent"] == [-1.1, 1.1]
    assert len(v["grid"]) == 48 * 48 and set(v["grid"]) <= {0, 1, 2}
    assert len(v["points"]) == 100 and all(len(p) == 3 for p in v["points"])
    pred = torch.func.functional_call(model, weights, (x[:100],)).argmax(1)
    step = 2.2 / 48
    agree = 0
    for (px, py, _), want in zip(v["points"], pred.tolist()):
        col = min(47, int((px + 1.1) / step))
        row = min(47, int((1.1 - py) / step))           # row 0 is the top (y = +1.1)
        agree += v["grid"][row * 48 + col] == want
    assert agree >= 90, agree


def test_view_endpoint(tmp_path):
    async def main():
        c, server, base = await start(NET, tmp_path)
        async with aiohttp.ClientSession() as http:
            async with http.get(base + "dashboard/view.json") as r:
                status, view = r.status, await r.json()
        dash = await Dash(base).open()
        await dash.close()
        c.stop()
        await c.run_async()
        await server.close()
        return status, view, dash.snapshot["run"]["view"]

    status, view, run_view = asyncio.run(main())
    assert (status, view["kind"], run_view) == (200, "boundary", "boundary")


# final-review fixes
def test_devices_get_done_without_a_dashboard(tmp_path):         # review Important 1
    async def main():
        c, server, base = await start(replace(NET, max_rounds=1), tmp_path)
        clients = [NetClient(base, d) for d in ("dev-a", "dev-b")]
        tasks = [asyncio.create_task(cl.run()) for cl in clients]
        await c.run_async()
        await server.wgdt.shutdown()                              # what serve() does right after the run
        await asyncio.wait_for(asyncio.gather(*tasks), 10)
        await server.close()
        return clients

    clients = asyncio.run(main())
    for cl in clients:
        assert any(m.get("type") == "run_state" and m.get("state") == "done" for m in cl.received), cl.device_id


def test_history_preload_reads_the_log_line_by_line(tmp_path):    # review Important 3
    import tracemalloc
    from host.coordinator.engine import Coordinator
    from host.coordinator.server import Server
    c = Coordinator(NET, [], tmp_path, wait_for_devices=True)
    big = json.dumps({"event": "job", "t": 1.0, "device": "x", "samples": list(range(40_000)), "steps": 5000})
    with open(c.log.dir / "events.jsonl", "a", encoding="utf-8") as f:
        for _ in range(80):                                       # ~20 MB, like a long run's log
            f.write(big + "\n")
    tracemalloc.start()
    srv = Server(c)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    c.log.close()
    assert len(srv.history) >= 80 and srv.history[-1]["n_samples"] == 40_000
    assert peak < 12_000_000, peak


def test_bench_page_and_graphs_are_served(tmp_path):              # benchmarking devices that can't run npm (iPhone)
    from host.coordinator.server import BENCH_DIR
    probe = BENCH_DIR / "_served_test.json"
    probe.write_text('{"ok": 1}')

    async def main():
        c, server, base = await start(NET, tmp_path)
        out = []
        async with aiohttp.ClientSession() as http:
            async with http.get(base + "fixtures/bench/_served_test.json") as r:
                out += [r.status, await r.text()]
            async with http.get(base + "device/bench/index.html") as r:
                out += [r.status, "bench" in await r.text()]
        c.stop()
        await c.run_async()
        await server.close()
        return out

    try:
        assert asyncio.run(main()) == [200, '{"ok": 1}', 200, True]
    finally:
        probe.unlink()
