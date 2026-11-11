"""Benchmark jobs for devices that keep device/bench/agent.html open (a phone), so nobody has to open links by hand.

This PC queues jobs (POST /bench/queue, from localhost only). The page takes the next one meant for it (GET
/bench/next): `device`, if set, is a case-insensitive piece of its user agent (an iPhone's says "like Mac OS X", so
use "macintosh" for a Mac), and `remaining` says how many more are queued for it. It runs the job and posts the result
(POST /bench/result), appended to <out_dir>/<date>.jsonl. Development tooling: not part of the training protocol.
"""
import datetime
import json
import time
from pathlib import Path

from aiohttp import web


def is_local(remote: str | None) -> bool:
    return remote in ("127.0.0.1", "::1")


class BenchQueue:
    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self.jobs: list[dict] = []
        self._next_id = 1

    def add_routes(self, app: web.Application) -> None:
        app.router.add_post("/bench/queue", self._queue)
        app.router.add_get("/bench/next", self._next)
        app.router.add_post("/bench/result", self._result)

    async def _queue(self, request: web.Request) -> web.Response:
        if not is_local(request.remote):
            return web.json_response({"error": "jobs are queued from the host only"}, status=403)
        try:
            body = await request.json()
        except json.JSONDecodeError:
            body = None
        jobs = body if isinstance(body, list) else [body]
        if not all(isinstance(j, dict) and isinstance(j.get("graph"), str) for j in jobs):
            return web.json_response({"error": "each job needs a graph"}, status=400)
        ids = []
        for j in jobs:
            self.jobs.append({"id": self._next_id, **j})
            ids.append(self._next_id)
            self._next_id += 1
        return web.json_response({"queued": ids})

    async def _next(self, request: web.Request) -> web.Response:
        agent = request.headers.get("User-Agent", "").lower()
        mine = [k for k, job in enumerate(self.jobs) if job.get("device", "").lower() in agent]
        if not mine:
            return web.Response(status=204)
        return web.json_response({**self.jobs.pop(mine[0]), "remaining": len(mine) - 1})

    async def _result(self, request: web.Request) -> web.Response:
        result = await request.json()
        record = {"t": time.time(), "user_agent": request.headers.get("User-Agent", ""), **result}
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"{datetime.date.today():%Y%m%d}.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        job = result.get("job", {})
        step = f"{result['stepMs']:.2f} ms/step" if isinstance(result.get("stepMs"), (int, float)) else "done"
        print(f"bench result: job {job.get('id')} {job.get('graph')}: {step}"
              f"{' (' + result['error'] + ')' if result.get('error') else ''}", flush=True)
        return web.json_response({"ok": True})
