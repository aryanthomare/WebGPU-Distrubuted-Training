"""A browser connected over the network, behind the same probe()/train() interface as SimDevice (and its
streaming calls, stream() and merge()). Speaks spec/protocol.md: probe -> probe_result, job -> (upload) -> result;
streaming mode adds merge and merged (protocol 6). Times are host wall time."""
import asyncio
import math
import secrets
import time

from host.coordinator.sim import DeviceDropped, ProbeResult, TrainResult
from host.coordinator.simclock import offload
from host.encoding import encode_tensor_set


def _number(v) -> bool:
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:  # a JSON integer too big for a float (a client can send one): not a usable number
        return False


def _gpu_ms(reply: dict) -> float | None:
    v = reply.get("gpu_ms")
    return float(v) if _number(v) and v >= 0 else None


def _matmul(reply: dict) -> dict | None:
    """probe_result.matmul if it has exactly the spec's keys (reg8x4_ms optional) and types (spec/protocol.md), else
    None: it's only recorded, so a malformed one is dropped and the probe still counts."""
    m = reply.get("matmul")
    base = {"kernel", "tiled_ms", "reg8_ms", "remembered"}
    if not isinstance(m, dict) or set(m) not in (base, base | {"reg8x4_ms"}):
        return None
    times = [k for k in ("tiled_ms", "reg8_ms", "reg8x4_ms") if k in m]
    ms_ok = all(m[k] is None or (_number(m[k]) and m[k] >= 0) for k in times)
    if m["kernel"] not in ("tiled", "reg8", "reg8x4") or not ms_ok or not isinstance(m["remembered"], bool):
        return None
    return {"kernel": m["kernel"], **{k: m[k] for k in times}, "remembered": m["remembered"]}


def _rows(tensors: dict) -> int:
    return next(iter(tensors.values())).shape[0]


class StartSet(dict):
    """The weights every device of one round (async: one version) starts from. Network devices keep the set's
    encoding on it, so a round encodes its weights once, off the event loop, and every device gets the same bytes
    (the same content id). A new round or version makes a new StartSet: bytes never outlive the weights they encode."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.encoded: dict[bool, asyncio.Future] = {}  # half -> the encode (shared by every device's probe)


async def encoded_weights(weights: dict, half: bool) -> bytes:
    """weights as a probe sends them (byte-shuffled; float16 where exact if half): once per StartSet, else inline."""
    if not isinstance(weights, StartSet):
        return encode_tensor_set(weights, shuffle=True, half=half)
    job = weights.encoded.get(half)
    if job is None:
        job = weights.encoded[half] = asyncio.ensure_future(
            offload(None, lambda: encode_tensor_set(weights, shuffle=True, half=half)))
    return await asyncio.shield(job)  # a device's probe cancelled mid-encode leaves the encode to the others


PART_BYTES = 2 * 2**20  # a chunk travels in parts of at most this many uncompressed bytes (protocol 2)


def split_chunk(chunk: dict, batch: int, max_bytes: int | None = None) -> list[dict]:
    """The chunk as parts of whole batches, in sample order, each at most max_bytes (at least one batch)."""
    max_bytes = PART_BYTES if max_bytes is None else max_bytes
    row_bytes = sum(t[0].numel() * t.element_size() for t in chunk.values())
    step = max(batch, max_bytes // row_bytes // batch * batch)
    n = _rows(chunk)
    return [{k: t[i:i + step] for k, t in chunk.items()} for i in range(0, n, step)]


class NetDevice:
    def __init__(self, device_id: str, name: str, hello: dict, ws, store, graph_id: str, log):
        self.device_id, self.name, self.hello = device_id, name, hello
        gpu = hello.get("gpu")  # device-supplied: kept as short strings so logging it can never fail
        self.gpu = {str(k)[:32]: str(v)[:200] for k, v in list(gpu.items())[:8]} if isinstance(gpu, dict) else None
        self.matmul_inputs = hello.get("matmul_inputs", "float32")  # checked by server.py before a NetDevice is made
        machine = hello.get("machine")
        self.platform = str(machine.get("platform"))[:32] if isinstance(machine, dict) and machine.get("platform") is not None else None
        self.ws, self.store, self.graph_id, self.log = ws, store, graph_id, log
        self.token = secrets.token_hex(16)
        self.connected = True
        self.excluded = False  # sent unsupported_ops: out for the rest of the run
        self._round: int | None = None
        self._expect: str | None = None  # the reply the pending phase waits for
        self._fut: asyncio.Future | None = None
        self._uploads: dict[str, tuple[dict, bool]] = {}  # weights_id -> (tensors uploaded this round, all float16)
        self._start: dict | None = None  # what this device was sent at probe time (params and consts)
        self._params: list[str] = []  # the graph's param names (weights keys the device trains)
        self.wants_change = False  # the pending job asks for a change upload (protocol 4, job.result_kind)
        self._probe_rows = 0
        budget = hello.get("cache_bytes")  # what the device will keep between jobs (protocol.md, "Weights cache")
        self.cache_bytes = budget if type(budget) is int and budget >= 0 else 0
        self._pre: dict | None = None  # the job this connection was sent a prefetch for: its encoded ids and sizes
        self._probed: int | None = None  # the job whose probe went out last
        self._cached_wid: str | None = None  # the weights this connection's device holds, by the shared rule
        self.accepts_zstd = False  # from the WebSocket handshake's Accept-Encoding (server.py)
        self._graph_sent = False  # the device keeps its compiled graph across runs: its size counts once per connection
        self._half = False  # the latest probe sent float16 weights: merges are encoded the same way
        self.upload_keys: list[str] | None = None  # streaming: the group a pending job uploads (server.py checks it)
        self._streams = 0  # streaming jobs since the latest probe
        self._merges: list[dict] = []  # merged replies since the last result or probe: {round, step, t}
        self._merge_send: asyncio.Task | None = None  # the latest merge send: the next one waits for it

    @property
    def alive(self) -> bool:
        return self.connected and not self.excluded

    async def _exchange(self, expect: str, rnd: int, msg: dict) -> tuple[dict, float]:
        if not self.alive:
            raise DeviceDropped(f"{self.device_id} is not available")
        self._round, self._expect = rnd, expect
        self._fut = asyncio.get_running_loop().create_future()
        t0 = time.monotonic()
        try:
            try:
                await self.ws.send_json(msg)
            except (ConnectionError, RuntimeError) as e:
                raise DeviceDropped(f"{self.device_id}: send failed ({e})") from None
            return await self._fut, time.monotonic() - t0
        finally:
            self._fut = self._expect = None

    async def probe(self, rnd: int, ir: dict, weights: dict, batch: dict, hyper: dict,
                    half: bool = False) -> ProbeResult:
        self._uploads.clear()
        self._probed = rnd  # a prefetch for this job that lands from now on is not sent
        self._start, self._half, self._streams = weights, half, 0
        self._params = [i["state_dict"] for i in ir.get("inputs", []) if i["role"] == "param"]
        w = await encoded_weights(weights, half)
        wid = await self.store.put_async(w, rnd)
        pre = self._pre if self._pre and self._pre["round"] == rnd else None  # the device fetched it already
        if pre:
            bid, blen = pre["batch"]
        else:
            b = encode_tensor_set(batch, shuffle=True)
            bid, blen = await self.store.put_async(b, rnd), len(b)
        self._probe_rows = _rows(batch)
        cached = wid == self._cached_wid  # the device already holds these weights: it won't download them
        self._cached_wid = wid if len(w) <= self.cache_bytes else None
        parts, ids = ({}, []) if cached else ({"weights": len(w)}, [wid])
        if not pre:
            parts["batch"] = blen
            ids.append(bid)
        if not self._graph_sent:
            parts["graph"] = len(self.store.get(self.graph_id))
            ids.append(self.graph_id)
            self._graph_sent = True
        self._sent(rnd, "probe", parts, ids, **({"cached": True} if cached else {}),
                   **({"prefetched": True} if pre else {}))
        reply, seconds = await self._exchange("probe_result", rnd, {
            "type": "probe", "round": rnd, "graph_id": self.graph_id, "weights_id": wid, "batch_id": bid,
            "hyper": hyper})
        self._merges = []  # of an earlier job, onto weights this download replaced
        if not _number(reply.get("loss")):
            raise DeviceDropped(f"{self.device_id}: probe_result has no valid loss")
        return ProbeResult(loss=float(reply["loss"]), seconds=seconds, gpu_ms=_gpu_ms(reply), matmul=_matmul(reply))

    async def train(self, rnd: int, chunk: dict, hyper: dict, change: bool = False, compress: bool = False) -> TrainResult:
        pre = self._pre if self._pre and self._pre["round"] == rnd else None
        if pre:  # encoded when it was prefetched; the device already has the first part
            cids, sizes = pre["parts"]
            self._pre = None
        else:
            encoded = [encode_tensor_set(p, shuffle=True) for p in split_chunk(chunk, self._probe_rows)]
            cids, sizes = [await self.store.put_async(p, rnd) for p in encoded], list(map(len, encoded))
        rows = _rows(chunk)
        skip = 1 if pre else 0
        self._sent(rnd, "job", {"chunk": sum(sizes[skip:])}, cids[skip:], chunk_parts=len(cids),
                   **({"prefetched": True} if pre else {}))
        steps = rows // self._probe_rows
        self.wants_change = change
        reply, seconds = await self._exchange("result", rnd, {
            "type": "job", "round": rnd, "chunk_ids": cids, "steps": steps, "hyper": hyper,
            **({"result_kind": "change"} if change else {}),
            **({"upload_encoding": "gzip"} if change and compress else {})})
        wid = reply.get("weights_id")
        upload = self._uploads.pop(wid, None) if isinstance(wid, str) else None
        if upload is None:
            raise DeviceDropped(f"{self.device_id}: result names no upload of this device in round {rnd}")
        weights, delta = upload[0], None
        if change:
            delta = self._checked_change(*upload)
            start = self._start
            weights = {**{k: start[k] + delta[k] for k in self._params}, **{k: v for k, v in start.items()
                                                                           if k not in delta}}
        losses = reply.get("losses")
        if not isinstance(losses, list) or len(losses) != steps or not all(_number(v) for v in losses):
            raise DeviceDropped(f"{self.device_id}: result needs {steps} finite losses")
        # samples counted by the host, not taken from the device's report
        return TrainResult(weights=weights, losses=[float(v) for v in losses], samples=self._probe_rows + rows,
                           seconds=seconds, gpu_ms=_gpu_ms(reply), change=delta)

    def _checked_change(self, upload: dict, all_f16: bool, keys: list[str] | None = None) -> dict:
        """The uploaded change set if it is float16 and has exactly the params asked for (all of the graph's, or a
        streaming job's group), each of its shape; else DeviceDropped (the device is out of the round, the run goes
        on)."""
        start, keys = self._start, self._params if keys is None else keys
        if not all_f16:
            raise DeviceDropped(f"{self.device_id}: a change upload must be float16")
        if set(upload) != set(keys) or any(upload[k].shape != start[k].shape for k in keys):
            raise DeviceDropped(f"{self.device_id}: change upload does not match the params asked for")
        return {k: upload[k] for k in keys}

    # ---- streaming mode (spec/protocol.md, "Streaming mode (protocol 6)") ----
    async def stream(self, rnd: int, chunk: dict, hyper: dict, group: list[str], change: bool = False,
                     compress: bool = False) -> TrainResult:
        """One streaming job: the device trains from its own weights and optimizer state and uploads only the
        group (weights, or with `change` their change since its reference). merges: the merged replies since the
        last result (a cut-off job's too), each stamped with the host's clock."""
        encoded = [encode_tensor_set(p, shuffle=True) for p in split_chunk(chunk, self._probe_rows)]
        cids, sizes = [await self.store.put_async(p, rnd) for p in encoded], list(map(len, encoded))
        rows, steps = _rows(chunk), _rows(chunk) // self._probe_rows
        self._sent(rnd, "job", {"chunk": sum(sizes)}, cids, chunk_parts=len(cids))
        self.wants_change, self.upload_keys = change, list(group)
        try:
            reply, seconds = await self._exchange("result", rnd, {
                "type": "job", "round": rnd, "chunk_ids": cids, "steps": steps, "hyper": hyper, "stream": True,
                "group": list(group), **({"result_kind": "change"} if change else {}),
                **({"upload_encoding": "gzip"} if change and compress else {})})
        finally:
            self.upload_keys = None
        wid = reply.get("weights_id")
        upload = self._uploads.pop(wid, None) if isinstance(wid, str) else None
        if upload is None:
            raise DeviceDropped(f"{self.device_id}: result names no upload of this device in round {rnd}")
        delta = self._checked_change(*upload, keys=list(group)) if change else None
        losses = reply.get("losses")
        if not isinstance(losses, list) or len(losses) != steps or not all(_number(v) for v in losses):
            raise DeviceDropped(f"{self.device_id}: result needs {steps} finite losses")
        first, self._streams = self._streams == 0, self._streams + 1
        merges, self._merges = self._merges, []
        return TrainResult(weights={} if change else {k: upload[0][k] for k in group}, losses=[float(v) for v in losses],
                           samples=rows + (self._probe_rows if first else 0), seconds=seconds,
                           gpu_ms=_gpu_ms(reply), change=delta, merges=merges)

    def merge(self, rnd: int, tensors: dict, alpha: float) -> asyncio.Task | None:
        """Send round rnd's averaged group (not awaited: a slow delivery holds up nothing). Sends go out in order.
        None if the device is gone; else the send's task, which the engine cancels when the run ends."""
        if not self.alive:
            return None
        prev = self._merge_send
        self._merge_send = asyncio.ensure_future(self._send_merge(prev, rnd, tensors, alpha))
        return self._merge_send

    async def _send_merge(self, prev: asyncio.Task | None, rnd: int, tensors: dict, alpha: float) -> None:
        if prev is not None:
            await asyncio.gather(prev, return_exceptions=True)
        w = await encoded_weights(tensors, self._half)
        wid = await self.store.put_async(w, rnd)
        self._sent(rnd, "merge", {"weights": len(w)}, [wid])
        try:
            await self.ws.send_json({"type": "merge", "round": rnd, "weights_id": wid, "alpha": alpha})
        except (ConnectionError, RuntimeError):
            pass  # gone: its next job fails

    async def prefetch(self, rnd: int, batch: dict, chunk: dict) -> None:
        """Tell the device its next job's data (protocol.md, `prefetch`): it downloads the probe batch and the
        first chunk part while it trains the current job. No reply."""
        b = encode_tensor_set(batch, shuffle=True)
        encoded = [encode_tensor_set(p, shuffle=True) for p in split_chunk(chunk, _rows(batch))]
        bid = await self.store.put_async(b, rnd)
        cids = [await self.store.put_async(p, rnd) for p in encoded]
        if not self.alive or self._probed == rnd:  # gone, or the job started first: it fetched its own data
            return
        self._pre = {"round": rnd, "batch": (bid, len(b)), "parts": (cids, list(map(len, encoded)))}
        self._sent(rnd, "prefetch", {"batch": len(b), "chunk": len(encoded[0])}, [bid, cids[0]])
        await self.ws.send_json({"type": "prefetch", "round": rnd, "batch_id": bid, "chunk_ids": cids})

    def _sent(self, rnd: int, what: str, parts: dict, ids: list[str], **extra) -> None:
        """What the device is about to download, logged as the message goes out (for the dashboard's live map).
        bytes: uncompressed; wire_bytes: over the network (the zstd or gzip copy this device's browser accepts)."""
        self.log.event("sent", round=rnd, device=self.device_id, what=what, bytes=sum(parts.values()),
                       wire_bytes=sum(self.store.wire_size(i, self.accepts_zstd) for i in ids), parts=parts, **extra)

    def expects_upload(self, rnd: int) -> bool:
        return self.alive and self._expect == "result" and self._round == rnd

    def accept_upload(self, rnd: int, weights: dict, wid: str, all_f16: bool = False) -> None:
        self._uploads[wid] = (weights, all_f16)

    def _fail(self, why: str) -> None:
        if self._fut is not None and not self._fut.done():
            self._fut.set_exception(DeviceDropped(why))

    def on_message(self, msg: dict) -> None:
        kind, rnd = msg.get("type"), msg.get("round")
        if kind == "error":
            code = msg.get("code")
            if code == "unsupported_ops":
                self.excluded = True
            self.log.event("device_error", device=self.device_id, round=rnd if _number(rnd) else None,
                           code=str(code)[:64], message=str(msg.get("message"))[:500])
            if rnd is None or rnd == self._round:
                self._fail(f"{self.device_id}: error {code}")
        elif kind == "merged":
            step = msg.get("step")
            if type(rnd) is int and type(step) is int and rnd >= 0 and step >= 0:
                self._merges.append({"round": rnd, "step": step, "t": asyncio.get_running_loop().time()})
            else:
                self.log.event("bad_message", device=self.device_id, type="merged")
        elif kind in ("probe_result", "result"):
            if self._fut is not None and not self._fut.done() and kind == self._expect and rnd == self._round:
                self._fut.set_result(msg)
            else:
                self.log.event("late_message", device=self.device_id, type=kind, round=rnd if _number(rnd) else None)
        else:
            self.log.event("bad_message", device=self.device_id, type=str(kind)[:64])

    def close(self) -> None:
        self.connected = False
        self._fail(f"{self.device_id} disconnected")
