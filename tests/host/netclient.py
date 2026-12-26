"""A test device that speaks spec/protocol.md over a real WebSocket and HTTP, and trains with M3.
Tests subclass it and override on_probe/on_job to misbehave."""
import compression.zstd
import gzip
import hashlib
import json

import aiohttp

from host.encoding import decode_tensor_set, encode_change, encode_tensor_set
from host.interp import run_chunk


class NetClient:
    def __init__(self, base_url: str, device_id: str, ssl=True, name: str | None = None, stay: bool = False,
                 encodings: str = "gzip", cache_bytes: int = 0, matmul: dict | None = None, diverge: int | None = None):
        """stay: keep the connection after run_state done (the host may start another run).
        encodings: the Accept-Encoding this device sends (on the WebSocket handshake and on downloads)."""
        self.encodings = encodings
        self.diverge = diverge  # the round in which it reports non_finite instead of a result (protocol 4)
        self.start = None  # the params its latest probe started from (a change upload is trained - start)
        self.matmul = matmul  # sent in probe_result when set (spec/protocol.md)
        self.cache_bytes = cache_bytes  # the weights-cache budget it reports (spec/protocol.md, "Weights cache")
        self._cached = (None, None)  # (weights_id, weights)
        self._held: dict[str, tuple[int, bytes]] = {}  # prefetched objects: id -> (job number, bytes)
        self._probed: int | None = None
        self.fetched: list[str] = []  # every /obj id downloaded, in order
        self.wire = 0  # bytes downloaded as sent (compressed)
        self.base = base_url.rstrip("/")
        self.device_id, self.name, self.ssl = device_id, name or f"python {device_id}", ssl
        self.token = self.welcome = None
        self.graph_id = self.ir = self.weights = None
        self.probe_rows = 0
        self.received: list[dict] = []
        self.close_code = None
        self.stay = stay
        self.state: dict = {}  # optimizer state, kept from the probe through every streaming job
        self.merges: list[tuple[int, float, dict]] = []  # streaming: (round, alpha, tensors) not applied yet
        self.hold = False  # streaming: the first job after a probe applies no merge
        self.applied: list[tuple[int, int]] = []  # (merge round, step) of every merge applied

    def hello(self) -> dict:
        return {"type": "hello", "role": "device", "protocol": 6, "device_id": self.device_id, "name": self.name,
                "gpu": {"vendor": "python", "architecture": "m3", "description": "reference interpreter",
                        "is_fallback": False},
                "limits": {"max_buffer_size": 2**31, "max_storage_buffer_binding_size": 2**31},
                "machine": {"platform": "python", "cores": 1, "memory_gb": 1, "user_agent": "netclient"},
                "cache_bytes": self.cache_bytes, "refusal": None}

    async def run(self) -> None:
        async with aiohttp.ClientSession(auto_decompress=False) as self.http:
            async with self.http.ws_connect(f"{self.base}/ws", ssl=self.ssl,
                                            headers={"Accept-Encoding": self.encodings}) as self.ws:
                await self.ws.send_json(self.hello())
                async for m in self.ws:
                    if m.type != aiohttp.WSMsgType.TEXT:
                        break
                    msg = json.loads(m.data)
                    self.received.append(msg)
                    kind = msg.get("type")
                    if kind == "welcome":
                        self.welcome, self.token = msg, msg.get("session_token")
                        self._cached = (None, None)
                        self._held = {}
                        self.merges = []
                        if not msg.get("accepted"):
                            break
                    elif kind == "prefetch":
                        await self.on_prefetch(msg)
                    elif kind == "merge":
                        await self.on_merge(msg)
                    elif kind == "probe":
                        self.merges = []  # sent before this download: on top of weights it replaces
                        await self.on_probe(msg)
                    elif kind == "job":
                        await self.on_job(msg)
                    elif kind == "run_state" and msg.get("state") == "done" and not self.stay:
                        break
            self.close_code = self.ws.close_code

    async def get(self, oid: str) -> bytes:
        self.fetched.append(oid)
        async with self.http.get(f"{self.base}/obj/{oid}", ssl=self.ssl,
                                 headers={"Accept-Encoding": self.encodings}) as r:
            r.raise_for_status()
            data = await r.read()
            self.wire += len(data)
            enc = r.headers.get("Content-Encoding")
            data = gzip.decompress(data) if enc == "gzip" else compression.zstd.decompress(data) if enc == "zstd" else data
        assert hashlib.sha256(data).hexdigest() == oid
        return data

    async def take(self, oid: str) -> bytes:
        """A prefetched object if held, else a download."""
        held = self._held.pop(oid, None)
        return held[1] if held else await self.get(oid)

    async def on_prefetch(self, msg: dict) -> None:
        self._held = {k: v for k, v in self._held.items() if v[0] == self._probed}  # keep the running job's
        for oid in (msg["batch_id"], msg["chunk_ids"][0]):
            try:
                self._held[oid] = (msg["round"], await self.get(oid))
            except aiohttp.ClientResponseError:  # the run ended and the host dropped it: not an error, as in agent.js
                pass

    async def post_upload(self, rnd, body: bytes, token: str | None = None,
                          content_type: str = "application/octet-stream") -> tuple[int, dict]:
        headers = {"X-Session-Token": self.token if token is None else token, "Content-Type": content_type}
        async with self.http.post(f"{self.base}/upload/{rnd}", data=body, headers=headers, ssl=self.ssl) as r:
            return r.status, (await r.json() if r.content_type == "application/json" else {})

    async def on_probe(self, msg: dict) -> None:
        if msg["graph_id"] != self.graph_id:
            self.ir, self.graph_id = json.loads(await self.get(msg["graph_id"])), msg["graph_id"]
        if msg["weights_id"] == self._cached[0]:
            weights = self._cached[1]
        else:
            raw = await self.get(msg["weights_id"])
            weights = decode_tensor_set(raw)
            self._cached = (msg["weights_id"], weights) if len(raw) <= self.cache_bytes else (None, None)
        batch = decode_tensor_set(await self.take(msg["batch_id"]))
        self._probed = msg["round"]
        self.start = {k: v for k, v in weights.items() if any(
            i["role"] == "param" and i["state_dict"] == k for i in self.ir["inputs"])}
        self.state = {}
        self.weights, losses = run_chunk(self.ir, weights, batch, msg["hyper"], state=self.state)
        self.consts = {k: v for k, v in weights.items() if k not in self.start}
        self.hold = True
        self.probe_rows = next(iter(batch.values())).shape[0]
        await self.ws.send_json({"type": "probe_result", "round": msg["round"], "gpu_ms": 0.0, "loss": losses[0],
                                 **({"matmul": self.matmul} if self.matmul is not None else {})})

    async def on_merge(self, msg: dict) -> None:
        """Downloaded when it arrives; applied before a later part of a streaming job (this client reads messages
        one at a time, so never during the job it is training)."""
        self.merges.append((msg["round"], msg["alpha"], decode_tensor_set(await self.get(msg["weights_id"]))))

    def upload_names(self, msg: dict) -> list[str]:
        """The params a streaming job uploads (tests override it to misbehave)."""
        return msg["group"]

    async def on_stream(self, msg: dict) -> None:
        """A streaming job (protocol 6): from the kept weights and optimizer state, merges applied before each part
        (none in the first job after a probe), then only the group's params, as weights or as their change since
        the reference."""
        if self.weights is None:
            await self.ws.send_json({"type": "error", "code": "no_weights", "round": msg["round"], "message": "no probe"})
            return
        hold, self.hold = self.hold, False
        losses, rows = [], 0
        for cid in msg["chunk_ids"]:
            if not hold:
                for rnd, alpha, tensors in self.merges:
                    for k, g in tensors.items():
                        self.weights[k] = alpha * self.weights[k] + (1 - alpha) * g
                        self.start[k] = g
                    self.applied.append((rnd, len(losses)))
                    await self.ws.send_json({"type": "merged", "round": rnd, "step": len(losses)})
                self.merges = []
            part = decode_tensor_set(await self.take(cid))
            self.weights, part_losses = run_chunk(self.ir, {**self.weights, **self.consts}, part, msg["hyper"],
                                                  state=self.state)
            losses += part_losses
            rows += next(iter(part.values())).shape[0]
        names = self.upload_names(msg)
        upload = encode_change({k: self.weights[k] - self.start[k] for k in names}, shuffle=True) \
            if msg.get("result_kind") == "change" else encode_tensor_set({k: self.weights[k] for k in names})
        gz = msg.get("upload_encoding") == "gzip"
        status, body = await self.post_upload(msg["round"], gzip.compress(upload, mtime=0) if gz else upload,
                                              content_type="application/gzip" if gz else "application/octet-stream")
        if status != 200:
            return
        await self.ws.send_json({"type": "result", "round": msg["round"], "weights_id": body["id"],
                                 "samples": rows, "losses": losses, "gpu_ms": 0.0})

    async def on_job(self, msg: dict) -> None:
        if msg.get("stream"):
            return await self.on_stream(msg)
        losses, rows = [], 0
        for cid in msg["chunk_ids"]:                         # the chunk's parts, in order (protocol 2)
            part = decode_tensor_set(await self.take(cid))
            self.weights, part_losses = run_chunk(self.ir, self.weights, part, msg["hyper"])
            losses += part_losses
            rows += next(iter(part.values())).shape[0]
        if msg["round"] == self.diverge:  # training blew up: say so instead of uploading (protocol.md, `non_finite`)
            await self.ws.send_json({"type": "error", "code": "non_finite", "round": msg["round"],
                                     "message": "the weights or their change are not finite"})
            return
        # a change goes up as 2 byte planes, gzipped when the job asks (protocol 5), as agent.js does
        upload = encode_change({k: self.weights[k] - self.start[k] for k in self.start}, shuffle=True) \
            if msg.get("result_kind") == "change" else encode_tensor_set(self.weights)
        gz = msg.get("upload_encoding") == "gzip"
        status, body = await self.post_upload(msg["round"], gzip.compress(upload, mtime=0) if gz else upload,
                                              content_type="application/gzip" if gz else "application/octet-stream")
        if status != 200:  # refused (a force stop or a missed deadline): the host no longer wants it, as agent.js
            return
        await self.ws.send_json({"type": "result", "round": msg["round"], "weights_id": body["id"],
                                 "samples": self.probe_rows + rows, "losses": losses, "gpu_ms": 0.0})
