import asyncio
import json
import ssl
import subprocess
import sys
from dataclasses import replace

import aiohttp

from host.coordinator.engine import Coordinator
from host.experiments.config import load_config
from host.serve import serve
from netclient import NetClient
from test_engine import BASE, devices
from test_server import until


def test_serve_over_tls(tmp_path):
    cfg = replace(BASE, max_rounds=2, timing_override=True, deadline_factor=50)

    async def main():
        url = asyncio.get_running_loop().create_future()
        run = asyncio.create_task(serve(cfg, tmp_path / "runs", port=0, cert_dir=tmp_path / "certs",
                                        ready=url.set_result, once=True))
        base = await asyncio.wait_for(url, 30)
        ctx = ssl.create_default_context(cafile=tmp_path / "certs" / "host.pem")
        async with aiohttp.ClientSession() as http:
            async with http.get(base + "join-qr.svg", ssl=ctx) as r:
                qr = r.status
        await asyncio.wait_for(asyncio.gather(*(NetClient(base, d, ssl=ctx).run() for d in ("dev-a", "dev-b"))), 30)
        return base, qr, await run

    base, qr, s = asyncio.run(main())
    assert qr == 200

    assert base.startswith("https://localhost:")
    assert s.rounds == 2 and s.stopped_by == "max_rounds"


async def _serve_with_clients(cfg, tmp_path, coords):
    """serve() with two staying clients over TLS; returns (serve task, quit event, clients, client tasks)."""
    url = asyncio.get_running_loop().create_future()
    quit = asyncio.Event()
    run = asyncio.create_task(serve(cfg, tmp_path / "runs", port=0, cert_dir=tmp_path / "certs", quit=quit,
                                    ready=url.set_result, on_coordinator=coords.append))
    base = await asyncio.wait_for(url, 30)
    ctx = ssl.create_default_context(cafile=tmp_path / "certs" / "host.pem")
    clients = [NetClient(base, d, ssl=ctx, stay=True) for d in ("dev-a", "dev-b")]
    return run, quit, clients, [asyncio.create_task(c.run()) for c in clients]


def test_serve_stays_up_until_quit(tmp_path):
    cfg = replace(BASE, max_rounds=2, timing_override=True, deadline_factor=50)

    async def main():
        coords = []
        run, quit, clients, tasks = await _serve_with_clients(cfg, tmp_path, coords)
        await until(lambda: coords and coords[0].state == "done", 30)
        await asyncio.sleep(0.3)
        still_up = not run.done()
        quit.set()
        s = await asyncio.wait_for(run, 5)
        await asyncio.wait_for(asyncio.gather(*tasks), 5)
        return still_up, s, clients

    still_up, s, clients = asyncio.run(main())
    assert still_up and s.rounds == 2 and s.stopped_by == "max_rounds"
    assert all(c.close_code is not None for c in clients)


def test_quit_mid_run_finishes_round_then_exits(tmp_path):
    cfg = replace(BASE, max_rounds=50, timing_override=True, deadline_factor=50)

    async def main():
        coords = []
        run, quit, clients, tasks = await _serve_with_clients(cfg, tmp_path, coords)
        await until(lambda: coords and coords[0].round >= 1, 30)
        quit.set()
        s = await asyncio.wait_for(run, 10)
        await asyncio.wait_for(asyncio.gather(*tasks), 5)
        return s

    s = asyncio.run(main())
    assert s.stopped_by == "stop" and s.rounds < 50


def test_port_from_config_and_resume_allows_port_change(tmp_path):
    toml = tmp_path / "c.toml"
    toml.write_text('name = "p"\n[server]\nport = 9000\n')
    assert load_config(toml).port == 9000
    s = Coordinator(replace(BASE, max_rounds=2), devices(), tmp_path).run()
    Coordinator(replace(BASE, max_rounds=3, port=9001), devices(), tmp_path, resume_from=s.run_dir).run()


def test_replay_cli_reports_zero_error_for_sim_run(tmp_path):
    s = Coordinator(BASE, devices(), tmp_path).run()
    out = subprocess.run([sys.executable, "-m", "host.experiments.replay", str(s.run_dir)],
                         capture_output=True, text=True, check=True)
    rep = json.loads(out.stdout)
    assert rep["max_rel_err"] == 0.0 and rep["round"] == 3
    assert rep["per_round"] == {"3": 0.0}       # BASE checkpoints rounds 2 and 3: round 3 can be checked alone
