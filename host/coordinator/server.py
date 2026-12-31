"""M7 server (spec/protocol.md): the device page, bulk objects, uploads and one control WebSocket per device,
all in one aiohttp app. TLS is added by host/serve.py."""
import asyncio
import io
import json
import mimetypes
import re
from pathlib import Path

import torch
import segno
from aiohttp import WSMsgType, web

from host.coordinator.bench_queue import BenchQueue
from host.coordinator.netdevice import NetDevice
from host.coordinator.runs import NextRun
from host.coordinator.store import ObjectStore, UploadTooLarge, gunzip_capped, gzip_if_smaller
from host.coordinator.views import VIEWS
from host.encoding import EncodingError, all_float16, content_id, decode_tensor_set, encode_tensor_set

mimetypes.add_type("text/javascript", ".js")  # Windows can map .js to text/plain; Chrome refuses such module scripts

DEVICE_DIR = Path(__file__).resolve().parents[2] / "device"
DASHBOARD_DIR = Path(__file__).resolve().parents[2] / "dashboard"
IOS_SHADERS_DIR = Path(__file__).resolve().parents[2] / "ios" / "shaders"  # the iPhone app compiles these (M12)
# benchmark graphs (python -m scripts.make_bench), for device/bench/index.html on devices that can't run npm
BENCH_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "bench"
DEVICE_ID = re.compile(r"^[A-Za-z0-9-]{1,64}$")
REFUSALS = {"no_webgpu", "fallback_adapter"}
MATMUL_INPUTS = {"bfloat16", "float32"}  # hello.matmul_inputs (protocol.md, "Joining"); absent: float32
PROTOCOL = 6  # 2: job.chunk_ids (chunks in parts), gzip on /obj; 3: shuffled sets, zstd, weights cache, prefetch;
#               4: float16 weights down, change sets up (job.result_kind), error code non_finite;
#               5: float16 byte planes, job.upload_encoding, gzip uploads (Content-Type: application/gzip);
#               6: streaming mode (job.stream and job.group, merge, merged, error code no_weights)


def strip(event: dict) -> dict:
    """What dashboards get: an events.jsonl line with its long per-sample/per-step lists replaced by summaries
    (samples -> n_samples; losses -> n_losses + last_loss). They grow with chunk size: MBs per round."""
    if "samples" not in event and "losses" not in event:
        return event
    e = dict(event)
    if "samples" in e:
        e["n_samples"] = len(e.pop("samples"))
    if "losses" in e:
        losses = e.pop("losses")
        e["n_losses"], e["last_loss"] = len(losses), (losses[-1] if losses else None)
    return e


@web.middleware
async def _no_stale_pages(request: web.Request, handler):
    """Pages and modules change between versions: browsers must check for a newer one (a quick 304 when unchanged).
    Responses that set their own caching (content-addressed /obj downloads) keep it."""
    response = await handler(request)
    response.headers.setdefault("Cache-Control", "no-cache")
    return response


class Server:
    def __init__(self, coordinator, on_force_stop=None, bench_dir=Path("runs") / "bench"):
        """on_force_stop(): what a dashboard's stop(force=true) does; by default it cancels the current run's task
        (run_task, set by the run loop), abandoning the run while the host stays up. bench_dir: where benchmark
        results from device/bench/agent.html go (bench_queue.py)."""
        self.on_force_stop = on_force_stop
        self.by_id: dict[str, NetDevice] = {}
        self.by_token: dict[str, NetDevice] = {}
        self.join_url: str | None = None  # set by serve once listening
        self.dashboards: dict[web.WebSocketResponse, asyncio.Queue] = {}  # one ordered outbox per dashboard
        self._tasks: set[asyncio.Task] = set()
        self._writers: dict[web.WebSocketResponse, asyncio.Task] = {}
        self.config_max_rounds = coordinator.cfg.max_rounds  # a continued run's max_rounds is checkpoint + N
        self.run_task: asyncio.Task | None = None
        self._next: NextRun | None = None  # the run a dashboard asked for, started once the current one ends
        self.min_devices: int | None = None  # devices needed, set from a dashboard: kept for the runs after this one
        self._quit = False
        self._wake = asyncio.Event()  # set by new_run / continue / quit
        self.c = None
        self.attach(coordinator)
        app = web.Application(client_max_size=64 * 2**20, middlewares=[_no_stale_pages])  # cap: per upload
        app.router.add_get("/", self._page)
        app.router.add_get("/obj/{id}", self._obj)
        app.router.add_post("/upload/{round}", self._upload)
        app.router.add_get("/ws", self._ws)
        app.router.add_get("/dashboard", self._dashboard_page)
        app.router.add_get("/join-qr.svg", self._join_qr)
        app.router.add_get("/dashboard/view.json", self._view)  # before the /dashboard/ static route
        app.router.add_static("/device/", DEVICE_DIR)
        app.router.add_static("/dashboard/", DASHBOARD_DIR)
        app.router.add_static("/ios/shaders/", IOS_SHADERS_DIR)
        BENCH_DIR.mkdir(parents=True, exist_ok=True)  # git-ignored; aiohttp needs the folder to exist
        app.router.add_static("/fixtures/bench/", BENCH_DIR)
        for sub in ("ir", "kernels", "transfer"):  # M3 fixtures and the float16 transfer ones, for the checks a bench job runs on a phone (job-worker.js)
            app.router.add_static(f"/fixtures/{sub}/", BENCH_DIR.parent / sub)
        self.bench = BenchQueue(bench_dir)
        self.bench.add_routes(app)
        self.app = app

    def attach(self, coordinator) -> None:
        """Serve this run from now on: its events and state reach the dashboards, connected devices join it, and
        every dashboard gets a fresh snapshot. A new object store, so a finished run's weights aren't kept."""
        if self.c is not None and self._on_event in self.c.log.listeners:
            self.c.log.listeners.remove(self._on_event)
        self.c = coordinator
        self.store = ObjectStore()
        self.store.keep_from = coordinator.keep_from
        graph = json.dumps(coordinator.ir, sort_keys=True, separators=(",", ":")).encode()
        self.graph_id = self.store.put(graph, gz=gzip_if_smaller(graph))
        log_path = coordinator.log.dir / "events.jsonl"  # a resumed run's past events, then the live ones
        coordinator.log.flush()  # events still queued for the writer thread would be in neither the file nor the stream
        self.history: list[dict] = []
        if log_path.exists():
            with open(log_path, encoding="utf-8") as f:  # line by line: a long run's log is hundreds of MB
                self.history = [strip(json.loads(line)) for line in f if line.strip()]
        coordinator.log.listeners.append(self._on_event)
        coordinator.on_state = self._on_state
        for dev in list(self.by_id.values()):
            dev.log, dev.store, dev.graph_id = coordinator.log, self.store, self.graph_id
            dev._pre = None  # job numbers restart: the last run's prefetch is for no job of this one
            if dev.alive:
                coordinator.join(dev)
        snapshot = self._snapshot()
        for q in self.dashboards.values():
            q.put_nowait(snapshot)

    async def wait_next_run(self) -> NextRun | None:
        """The next run a dashboard asks for (at once if one is pending); None once quit() is called."""
        while True:
            if self._quit:
                return None
            if self._next is not None:
                nxt, self._next = self._next, None
                return nxt
            self._wake.clear()
            await self._wake.wait()

    def quit(self) -> None:
        """The host is quitting: finish the current round (if a run is going), then the run loop returns."""
        self._quit = True
        self._wake.set()
        if self.c.state != "done":
            self.c.stop()

    def _event(self, kind: str, **fields) -> None:
        self.c.log.event(kind, **fields)

    def _on_event(self, event: dict) -> None:
        e = strip(event)
        self.history.append(e)
        self._to_dashboards({"type": "event", "event": e})

    def _to_dashboards(self, msg: dict) -> None:
        for q in self.dashboards.values():
            q.put_nowait(msg)

    def _on_state(self, state: str, rnd: int) -> None:
        msg = {"type": "run_state", "state": state, "round": rnd}
        self._to_dashboards(msg)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        for dev in list(self.by_id.values()):
            if dev.connected:
                task = loop.create_task(self._send(dev.ws, msg))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)

    def _run_info(self) -> dict:
        c = self.c
        return {"name": c.cfg.name, "state": c.state or "waiting", "round": c.round, "join_url": self.join_url,
                "batch_size": c.cfg.batch_size, "min_devices": c.cfg.min_devices, "max_rounds": c.cfg.max_rounds,
                "target_seconds": c.cfg.target_seconds, "checkpoint": c.checkpoint_round,
                "config_max_rounds": self.config_max_rounds,
                "view": VIEWS[c.cfg.model][0] if c.cfg.model in VIEWS else None}

    def _snapshot(self) -> dict:
        return {"type": "snapshot", "run": self._run_info(), "history": list(self.history),
                "devices": [{"device_id": d.device_id, "name": d.name, "gpu": d.gpu, "platform": d.platform,
                             "matmul_inputs": d.matmul_inputs}
                            for d in self.by_id.values() if d.connected]}

    async def _dashboard(self, ws: web.WebSocketResponse) -> None:
        """Serve one dashboard: welcome and snapshot, then live events/run states, in order, from its outbox."""
        q: asyncio.Queue = asyncio.Queue()
        q.put_nowait({"type": "welcome", "protocol": PROTOCOL, "accepted": True, "run": self._run_info()})
        q.put_nowait(self._snapshot())
        self.dashboards[ws] = q

        async def writer():
            while (msg := await q.get()) is not None:
                try:
                    await ws.send_json(msg)
                except (ConnectionError, RuntimeError):
                    return

        task = asyncio.get_running_loop().create_task(writer())
        self._writers[ws] = task
        try:
            async for m in ws:
                if m.type != WSMsgType.TEXT:
                    continue
                try:
                    msg = json.loads(m.data)
                    if not isinstance(msg, dict):
                        raise ValueError("not an object")
                except ValueError:
                    msg = {}
                self._dashboard_message(msg)
        finally:
            self.dashboards.pop(ws, None)
            q.put_nowait(None)
            await task
            self._writers.pop(ws, None)

    async def shutdown(self) -> None:
        """End of the run: let each dashboard receive what is queued (e.g. run_state done), then close every socket,
        so the host exits promptly instead of waiting for heartbeats to fail."""
        await asyncio.gather(*list(self._tasks), return_exceptions=True)  # devices' final run_state ("done")
        for q in self.dashboards.values():
            q.put_nowait(None)
        await asyncio.gather(*self._writers.values(), return_exceptions=True)
        for ws in list(self.dashboards):  # copies: each close lets its handler remove the entry
            await ws.close()
        for d in list(self.by_id.values()):  # 4000 tells a device the host quit: don't reconnect (any other close does)
            await d.ws.close(code=4000, message=b"host quit")

    def _dashboard_message(self, msg: dict) -> None:
        kind, running = msg.get("type"), self.c.state != "done"
        if kind in ("new_run", "continue") and self.c.state is None:
            return  # the next run is being set up (e.g. a double click): it starts anyway
        if kind == "stop":
            if not running:
                return
            force = msg.get("force") is True
            self._event("stop_requested", source="dashboard", force=force)
            if force and self.on_force_stop is not None:
                self.on_force_stop()
            elif force and self.run_task is not None:
                self.run_task.cancel()  # abandon the run; the coordinator still reports done
            else:
                self.c.stop()  # graceful: finish this round, then stop; repeating it changes nothing
        elif kind == "new_run":
            if running and self._next != NextRun("new"):  # stop this run once; the new one starts when it ends
                self._event("stop_requested", source="dashboard", force=False, then="new_run")
                self.c.stop()
            self._next = NextRun("new")
            self._wake.set()
        elif kind == "continue":
            rounds = msg.get("rounds")
            if (running or self.c.checkpoint_round is None or not isinstance(rounds, int) or isinstance(rounds, bool)
                    or not 1 <= rounds <= 100_000):
                self._event("bad_message", device=None, type="continue", role="dashboard")  # dropped once done
                return
            self._next = NextRun("continue", rounds)
            self._wake.set()
        elif kind == "min_devices":
            n = msg.get("value")
            if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= 1000:
                self._event("bad_message", device=None, type="min_devices", role="dashboard")
                return
            self.min_devices = n
            if running:  # a finished run's log is closed: the value applies from the next run
                self.c.set_min_devices(n)
        else:
            self._event("bad_message", device=None, type=str(kind)[:64], role="dashboard")

    @staticmethod
    async def _send(ws, msg: dict) -> None:
        try:
            await ws.send_json(msg)
        except (ConnectionError, RuntimeError):
            pass  # the socket is closing; its handler cleans up

    async def _page(self, request: web.Request) -> web.StreamResponse:
        return web.FileResponse(DEVICE_DIR / "agent" / "index.html")

    async def _dashboard_page(self, request: web.Request) -> web.StreamResponse:
        return web.FileResponse(DASHBOARD_DIR / "index.html")

    async def _join_qr(self, request: web.Request) -> web.Response:
        if not self.join_url:
            raise web.HTTPNotFound()
        buf = io.BytesIO()
        segno.make(self.join_url, error="m").save(buf, kind="svg", scale=4, border=2)  # standalone file (xmlns)
        return web.Response(body=buf.getvalue(), content_type="image/svg+xml")

    async def _view(self, request: web.Request) -> web.Response:
        if self.c.cfg.model not in VIEWS:
            raise web.HTTPNotFound()
        c, view = self.c, VIEWS[self.c.cfg.model][1]
        return web.json_response(view(c.model, c.weights, c.test_x, c.test_y))

    async def _obj(self, request: web.Request) -> web.Response:
        cid = request.match_info["id"]
        data = self.store.get(cid)
        if data is None:
            raise web.HTTPNotFound()
        headers = {"Cache-Control": "public, max-age=31536000, immutable", "Vary": "Accept-Encoding"}
        accepts = request.headers.get("Accept-Encoding", "")
        gz, zst = self.store.get_gzip(cid), self.store.get_zstd(cid)
        if zst is not None and "zstd" in accepts:
            data, headers["Content-Encoding"] = zst, "zstd"
        elif gz is not None and "gzip" in accepts:
            data, headers["Content-Encoding"] = gz, "gzip"
        return web.Response(body=data, content_type="application/octet-stream", headers=headers)

    async def _upload(self, request: web.Request) -> web.Response:
        dev = self.by_token.get(request.headers.get("X-Session-Token", ""))
        raw = request.match_info["round"]
        rnd = int(raw) if raw.isdigit() else None

        def reject(status: int, why: str) -> web.Response:
            self._event("upload_rejected", device=dev.device_id if dev else None, round=rnd, status=status, reason=why)
            return web.json_response({"error": why}, status=status)

        if dev is None:
            return reject(401, "unknown session token")
        if rnd is None or not dev.expects_upload(rnd):
            return reject(409, "not the current round, or this device is not in it")
        wire = await request.read()
        ref = self.c.weights
        # + 4 KiB: a change set's header (scale_exp, shuffle) can push a tiny model's data one alignment step further
        limit = int(1.1 * len(encode_tensor_set(ref))) + 4096
        body = wire
        if request.content_type == "application/gzip":  # protocol 5: inflated here, under the same limit
            try:
                body = gunzip_capped(wire, limit)
            except UploadTooLarge:
                return reject(413, "inflates past the expected weights size + 10% + 4 KiB")
            except ValueError as e:
                return reject(422, f"not valid gzip: {e}")
        if len(body) > limit:
            return reject(413, "bigger than the expected weights size + 10% + 4 KiB")
        try:
            weights = decode_tensor_set(body)
        except EncodingError as e:
            return reject(422, f"not a valid tensor set: {e}")
        keys = dev.upload_keys  # streaming: only the job's group, in any order (protocol 6)
        names_ok = list(weights) == list(ref) if keys is None else set(weights) == set(keys)
        if not dev.wants_change and (not names_ok or any(
                weights[k].dtype != ref[k].dtype or weights[k].shape != ref[k].shape for k in weights)):
            return reject(422, "tensors do not match the graph's params")  # a change is checked by NetDevice.train
        if any(w.is_floating_point() and not torch.isfinite(w).all() for w in weights.values()):
            return reject(422, "weights contain NaN or infinity")
        wid = content_id(body)
        dev.accept_upload(rnd, weights, wid, all_float16(body))
        self._event("uploaded", device=dev.device_id, round=rnd, bytes=len(body), wire_bytes=len(wire))
        return web.json_response({"id": wid})

    async def _hello(self, ws: web.WebSocketResponse, msg: dict, accepts: str = "") -> NetDevice | None:
        did = msg.get("device_id")
        reason = None
        if msg.get("role") != "device" or not isinstance(did, str) or not DEVICE_ID.match(did):
            reason = "bad_hello"
        elif msg.get("protocol") != PROTOCOL:
            reason = "protocol_version"
        elif msg.get("refusal") is not None:
            reason = msg["refusal"] if msg["refusal"] in REFUSALS else "bad_hello"
        elif not isinstance(msg.get("matmul_inputs", "float32"), str) or msg.get("matmul_inputs", "float32") not in MATMUL_INPUTS:
            reason = "matmul_inputs"  # M3 couldn't check what such a device computes
        if reason:
            self._event("refused", device=did[:64] if isinstance(did, str) else None, reason=reason)
            await ws.send_json({"type": "welcome", "protocol": PROTOCOL, "accepted": False, "reason": reason})
            await ws.close()
            return None
        name = str(msg.get("name") or did)[:100]
        dev = NetDevice(did, name, msg, ws, self.store, self.graph_id, self.c.log)
        dev.accepts_zstd = "zstd" in accepts  # the browser's downloads send the same Accept-Encoding
        await ws.send_json({"type": "welcome", "protocol": PROTOCOL, "accepted": True, "session_token": dev.token,
                            "run": {"name": self.c.cfg.name, "state": self.c.state or "waiting"}})
        await ws.send_json({"type": "run_state", "state": self.c.state or "waiting", "round": self.c.round})
        old = self.by_id.get(did)
        self.by_id[did], self.by_token[dev.token] = dev, dev
        self.c.join(dev)  # after welcome, so the token arrives before any probe
        if old is not None:  # same device reconnected: the old connection's pending phase fails
            self.by_token.pop(old.token, None)
            old.close()
            await old.ws.close(code=4001, message=b"replaced")  # 4001 tells a browser tab not to reconnect
        return dev

    async def _ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=5.0)
        await ws.prepare(request)
        dev = None
        try:
            async for m in ws:
                if m.type != WSMsgType.TEXT:
                    continue
                try:
                    msg = json.loads(m.data)
                    if not isinstance(msg, dict):
                        raise ValueError("not an object")
                except ValueError:
                    self._event("bad_message", device=dev.device_id if dev else None, type=None)
                    continue
                if dev is not None:
                    dev.on_message(msg)
                elif msg.get("type") == "hello" and msg.get("role") == "dashboard" and msg.get("protocol") == PROTOCOL:
                    await self._dashboard(ws)
                    break
                elif msg.get("type") == "hello":  # devices; anything else gets a refusal with its reason
                    dev = await self._hello(ws, msg, request.headers.get("Accept-Encoding", ""))
                    if dev is None:
                        break
                else:
                    self._event("bad_message", device=None, type=str(msg.get("type"))[:64])
        finally:
            if dev is not None:
                dev.close()
                self.c.leave(dev)
                if self.by_id.get(dev.device_id) is dev:
                    del self.by_id[dev.device_id]
                    self.by_token.pop(dev.token, None)
        return ws
