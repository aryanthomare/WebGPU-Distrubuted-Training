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


class CrossUploader(NetClient):
    statuses: list = []

    async def on_job(self, msg):
        if not self.statuses:  # its first job: try the job numbers next to its own (never its own job)
            for other in (msg["round"] - 1, msg["round"] + 1):
                self.statuses.append((await self.post_upload(other, b"x"))[0])
        await super().on_job(msg)


def test_serve_runs_async_config(tmp_path):  # async design, section 4: job numbers in round, per-device uploads
    cfg = replace(BASE, mode="async", buffer=2, max_rounds=3, timing_override=True, deadline_factor=50)
    CrossUploader.statuses = []

    async def main():
        coords, url = [], asyncio.get_running_loop().create_future()
        quit = asyncio.Event()
        run = asyncio.create_task(serve(cfg, tmp_path / "runs", port=0, cert_dir=tmp_path / "certs", quit=quit,
                                        ready=url.set_result, on_coordinator=coords.append))
        base = await asyncio.wait_for(url, 30)
        ctx = ssl.create_default_context(cafile=tmp_path / "certs" / "host.pem")
        clients = [NetClient(base, "dev-a", ssl=ctx, stay=True), CrossUploader(base, "dev-b", ssl=ctx, stay=True)]
        tasks = [asyncio.create_task(c.run()) for c in clients]
        await until(lambda: coords and coords[0].state == "done", 60)
        quit.set()
        s = await asyncio.wait_for(run, 10)
        await asyncio.wait_for(asyncio.gather(*tasks), 10)
        return coords[0], s

    c, s = asyncio.run(main())
    assert type(c).__name__ == "AsyncCoordinator" and s.rounds == 3 and s.stopped_by == "max_rounds"
    assert CrossUploader.statuses == [409, 409]
    ev = [json.loads(line) for line in (s.run_dir / "events.jsonl").read_text().splitlines()]
    assert len([e for e in ev if e["event"] == "apply"]) == 3
    assert [e["status"] for e in ev if e["event"] == "upload_rejected"] == [409, 409]
    assert all(e["ok"] for e in ev if e["event"] == "verify")


class SlowDownload(NetClient):
    errors: list = []

    async def on_job(self, msg):
        await asyncio.sleep(1.0)  # a slower device: its chunk download starts later, while others start new jobs
        try:
            await super().on_job(msg)
        except Exception as e:
            self.errors.append((msg["round"], repr(e)[:80]))
            raise


def test_async_keeps_downloads_of_unfinished_jobs(tmp_path):  # final review Critical 1: the store pruned by job number
    cfg = replace(BASE, mode="async", buffer=2, max_rounds=6, timing_override=True, deadline_factor=50)
    SlowDownload.errors = []

    async def main():
        coords, url = [], asyncio.get_running_loop().create_future()
        quit = asyncio.Event()
        run = asyncio.create_task(serve(cfg, tmp_path / "runs", port=0, cert_dir=tmp_path / "certs", quit=quit,
                                        ready=url.set_result, on_coordinator=coords.append))
        base = await asyncio.wait_for(url, 30)
        ctx = ssl.create_default_context(cafile=tmp_path / "certs" / "host.pem")
        clients = [NetClient(base, "dev-a", ssl=ctx, stay=True), NetClient(base, "dev-b", ssl=ctx, stay=True),
                   SlowDownload(base, "dev-c", ssl=ctx, stay=True)]
        tasks = [asyncio.create_task(c.run()) for c in clients]
        await until(lambda: coords and coords[0].state == "done", 120)
        quit.set()
        s = await asyncio.wait_for(run, 10)
        for t in tasks:
            t.cancel()
        return s

    s = asyncio.run(main())
    ev = [json.loads(line) for line in (s.run_dir / "events.jsonl").read_text().splitlines()]
    assert SlowDownload.errors == []
    assert [e for e in ev if e["event"] == "dropped"] == []
    assert any(e["event"] == "result" and e["device"] == "dev-c" for e in ev)  # its job completed
