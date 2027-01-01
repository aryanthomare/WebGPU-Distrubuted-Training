"""Protocol failure paths (spec/protocol.md "Tests"): refusal, disconnect, reconnect, bad uploads, error codes, garbage."""
import asyncio
import gzip
import math
import os
import tracemalloc
import zlib
from dataclasses import replace

import aiohttp
import pytest
import torch

from host.coordinator.engine import Coordinator
from host.coordinator.store import UploadTooLarge, gunzip_capped
from host.encoding import encode_change, encode_tensor_set
from host.experiments.runlog import load_samples
from netclient import NetClient
from test_engine import _round_of, events
from test_net import NET, start

CFG = replace(NET, min_devices=1)


async def until(cond, timeout=5.0):
    for _ in range(int(timeout / 0.01)):
        if cond():
            return
        await asyncio.sleep(0.01)
    raise TimeoutError("condition not reached")


async def run_with(cfg, tmp_path, clients, extra=None):
    """Connect every client, wait until all joined, then run; extra(c, base) runs alongside."""
    c, server, base = await start(cfg, tmp_path)
    for cl in clients:
        cl.base = base.rstrip("/")
    tasks = [asyncio.create_task(cl.run()) for cl in clients]
    await until(lambda: len(c.active) == len(clients))
    side = asyncio.create_task(extra(c, base)) if extra else None
    s = await c.run_async()
    if side:
        await asyncio.wait_for(side, 10)
    await asyncio.wait_for(asyncio.gather(*tasks), 10)
    await server.close()
    return c, s


def by_round(ev, kind, r):
    return [e for i, e in enumerate(ev) if e["event"] == kind and _round_of(ev, i) == r]


def round_devices(ev, r):
    return next(e["devices"] for e in ev if e["event"] == "round_start" and e["round"] == r)


def test_refusals(tmp_path):
    async def main():
        c, server, base = await start(CFG, tmp_path)
        replies = []
        async with aiohttp.ClientSession() as http:
            for change in ({"refusal": "fallback_adapter"}, {"protocol": 4}):
                async with http.ws_connect(base + "ws") as ws:
                    await ws.send_json(NetClient(base, "dev-x").hello() | change)
                    replies.append(await ws.receive_json())
                    replies.append((await ws.receive()).type)
        c.stop()
        s = await c.run_async()
        await server.close()
        return replies, s

    replies, s = asyncio.run(main())
    assert (replies[0]["accepted"], replies[0]["reason"]) == (False, "fallback_adapter")
    assert (replies[2]["accepted"], replies[2]["reason"]) == (False, "protocol_version")
    assert replies[1] == replies[3] == aiohttp.WSMsgType.CLOSE
    assert [e["reason"] for e in events(s) if e["event"] == "refused"] == ["fallback_adapter", "protocol_version"]


def test_hello_matmul_inputs(tmp_path):
    """hello.matmul_inputs (protocol.md, "Joining"): bfloat16 or float32 (absent: float32) is recorded and logged;
    anything else is refused with reason matmul_inputs."""
    async def main():
        c, server, base = await start(CFG, tmp_path)
        replies = []
        async with aiohttp.ClientSession() as http:
            for did, change in (("dev-b", {"matmul_inputs": "bfloat16", "machine": {"platform": "iOS"}}), ("dev-f", {}),
                                ("dev-x", {"matmul_inputs": "float16"}), ("dev-y", {"matmul_inputs": 7})):
                ws = await http.ws_connect(base + "ws")
                await ws.send_json(NetClient(base, did).hello() | change)
                replies.append(await ws.receive_json())
                if not replies[-1]["accepted"]:
                    replies.append((await ws.receive()).type)
        await until(lambda: {"dev-b", "dev-f"} <= set(c.devices))
        kept = {d: c.devices[d].matmul_inputs for d in ("dev-b", "dev-f")}
        c.stop()
        s = await c.run_async()
        await server.close()
        return replies, kept, s

    replies, kept, s = asyncio.run(main())
    assert replies[0]["accepted"] and replies[1]["accepted"]
    assert (replies[2]["accepted"], replies[2]["reason"]) == (False, "matmul_inputs")
    assert (replies[4]["accepted"], replies[4]["reason"]) == (False, "matmul_inputs")
    assert replies[3] == replies[5] == aiohttp.WSMsgType.CLOSE
    assert kept == {"dev-b": "bfloat16", "dev-f": "float32"}
    joined = {e["device"]: e for e in events(s) if e["event"] == "joined"}
    assert (joined["dev-b"]["matmul_inputs"], joined["dev-b"]["platform"]) == ("bfloat16", "iOS")
    assert joined["dev-f"]["matmul_inputs"] == "float32"
    assert [e["reason"] for e in events(s) if e["event"] == "refused"] == ["matmul_inputs", "matmul_inputs"]


class CloseOnJob(NetClient):
    async def on_job(self, msg):
        if msg["round"] == 2:
            await self.ws.close()
            return
        await super().on_job(msg)


def test_disconnect_mid_job(tmp_path):
    c, s = asyncio.run(run_with(CFG, tmp_path, [NetClient("", "dev-a"), CloseOnJob("", "dev-b")]))
    ev = events(s)
    assert [(e["device"], e["phase"]) for e in by_round(ev, "dropped", 2)] == [("dev-b", "train")]
    smp = lambda e: load_samples(s.run_dir, e)
    returned = smp(next(e for e in by_round(ev, "probe", 2) if e["device"] == "dev-b")) + \
        smp(next(e for e in by_round(ev, "job", 2) if e["device"] == "dev-b"))
    served = smp(by_round(ev, "probe", 3)[0]) + smp(by_round(ev, "job", 3)[0])
    assert served[:len(returned)] == returned
    assert s.rounds == 3 and round_devices(ev, 3) == ["dev-a"]


class StallOnProbe(NetClient):
    stalled = None

    async def on_probe(self, msg):
        if msg["round"] == 2:
            self.stalled.set()          # never replies; the same device reconnects meanwhile
            return
        await super().on_probe(msg)


def test_reconnect_same_id(tmp_path):                     # Review Focus 1
    old = StallOnProbe("", "dev-b")
    old.stalled = asyncio.Event()
    fresh = []

    async def reconnect(c, base):
        await old.stalled.wait()
        fresh.append(NetClient(base, "dev-b"))
        await fresh[0].run()

    c, s = asyncio.run(run_with(replace(CFG, max_rounds=4), tmp_path, [NetClient("", "dev-a"), old], reconnect))
    ev = events(s)
    assert [(e["device"], e["reason"]) for e in by_round(ev, "dropped", 2)] == [("dev-b", "dropped")]
    assert round_devices(ev, 3) == round_devices(ev, 4) == ["dev-a", "dev-b"]
    assert sum(e["event"] == "result" and e["device"] == "dev-b" for e in ev) == 3   # rounds 1, 3, 4
    assert old.close_code == 4001                         # "replaced": tells a browser tab not to reconnect


class BadUploader(NetClient):
    statuses = []

    async def on_job(self, msg):
        if msg["round"] == 1:
            r = msg["round"]
            self.statuses.append((await self.post_upload(r, b"x", token="bogus"))[0])
            self.statuses.append((await self.post_upload(r + 1, b"x"))[0])
            self.statuses.append((await self.post_upload(r, b"\0" * 100_000))[0])
            self.statuses.append((await self.post_upload(r, b"not a tensor set"))[0])
        await super().on_job(msg)


def test_bad_uploads(tmp_path):
    BadUploader.statuses = []
    c, s = asyncio.run(run_with(CFG, tmp_path, [NetClient("", "dev-a"), BadUploader("", "dev-b")]))
    assert BadUploader.statuses == [401, 409, 413, 422]
    ev = events(s)
    assert [e["status"] for e in ev if e["event"] == "upload_rejected"] == [401, 409, 413, 422]
    assert s.rounds == 3 and sum(e["event"] == "result" for e in ev) == 6


class ErrorOnProbe(NetClient):
    code, in_round = None, None

    async def on_probe(self, msg):
        if msg["round"] == self.in_round:
            await self.ws.send_json({"type": "error", "code": self.code, "round": msg["round"], "message": "test",
                                     "detail": {"ops": ["aten.foo.default"]}})
            return
        await super().on_probe(msg)


def test_error_codes(tmp_path):
    b = ErrorOnProbe("", "dev-b")
    b.code, b.in_round = "hash_mismatch", 2
    cdev = ErrorOnProbe("", "dev-c")
    cdev.code, cdev.in_round = "unsupported_ops", 1
    c, s = asyncio.run(run_with(CFG, tmp_path, [NetClient("", "dev-a"), b, cdev]))
    ev = events(s)
    assert [e["device"] for e in by_round(ev, "dropped", 1)] == ["dev-c"]
    assert [e["device"] for e in by_round(ev, "dropped", 2)] == ["dev-b"]
    assert round_devices(ev, 2) == ["dev-a", "dev-b"]
    assert round_devices(ev, 3) == ["dev-a", "dev-b"]
    assert {e["code"] for e in ev if e["event"] == "device_error"} == {"hash_mismatch", "unsupported_ops"}


class Garbage(NetClient):
    async def on_probe(self, msg):
        if msg["round"] == 1:
            await self.ws.send_str("not json")
            await self.ws.send_json({"type": "nope"})
            await self.ws.send_json({"type": "result", "round": 0, "weights_id": "x", "losses": []})
        await super().on_probe(msg)

    async def on_job(self, msg):
        if msg["round"] == 1:          # a result naming a weights ID it never uploaded
            await self.ws.send_json({"type": "result", "round": 1, "weights_id": "0" * 64, "samples": 1,
                                     "losses": [0.0] * msg["steps"], "gpu_ms": 0})
            return
        await super().on_job(msg)


def test_garbage_messages(tmp_path):                      # Review Focus 4
    c, s = asyncio.run(run_with(CFG, tmp_path, [NetClient("", "dev-a"), Garbage("", "dev-b")]))
    ev = events(s)
    assert sum(e["event"] == "bad_message" for e in ev) == 2
    assert [(e["type"], e["round"]) for e in ev if e["event"] == "late_message"] == [("result", 0)]
    assert [(e["device"], e["phase"]) for e in by_round(ev, "dropped", 1)] == [("dev-b", "train")]
    assert s.rounds == 3 and round_devices(ev, 2) == ["dev-a", "dev-b"]


# final-review fixes
class UnhashableWeightsId(NetClient):
    async def on_job(self, msg):
        if msg["round"] != 1:
            return await super().on_job(msg)
        self.weights = None
        await self.post_upload(1, encode_tensor_set(self._fresh()))   # a valid upload first
        await self.ws.send_json({"type": "result", "round": 1, "weights_id": ["x"], "samples": 1,
                                 "losses": [0.0] * msg["steps"], "gpu_ms": 0})

    def _fresh(self):
        from host.interp import run_chunk  # noqa: F401  (weights shape only matters)
        return {k: torch.zeros_like(v) for k, v in self.last_weights.items()}

    async def on_probe(self, msg):
        await super().on_probe(msg)
        self.last_weights = self.weights


def test_unhashable_weights_id_does_not_crash(tmp_path):     # review Critical 1
    c, s = asyncio.run(run_with(CFG, tmp_path, [NetClient("", "dev-a"), UnhashableWeightsId("", "dev-b")]))
    ev = events(s)
    assert [(e["device"], e["phase"]) for e in by_round(ev, "dropped", 1)] == [("dev-b", "train")]
    assert s.rounds == 3 and s.stopped_by == "max_rounds"


class NanUploader(NetClient):
    status = None

    async def on_probe(self, msg):
        await super().on_probe(msg)
        self.last_weights = self.weights

    async def on_job(self, msg):
        if msg["round"] != 2:
            return await super().on_job(msg)
        bad = {k: torch.full_like(v, math.nan) for k, v in self.last_weights.items()}
        NanUploader.status, body = await self.post_upload(2, encode_tensor_set(bad))
        await self.ws.send_json({"type": "result", "round": 2, "weights_id": body.get("id", "none"), "samples": 1,
                                 "losses": [0.0] * msg["steps"], "gpu_ms": 0})


def test_non_finite_upload_rejected(tmp_path):              # review Critical 2
    NanUploader.status = None
    c, s = asyncio.run(run_with(CFG, tmp_path, [NetClient("", "dev-a"), NanUploader("", "dev-b")]))
    ev = events(s)
    assert NanUploader.status == 422
    assert [e["status"] for e in ev if e["event"] == "upload_rejected"] == [422]
    assert s.rounds == 3 and all(math.isfinite(e["loss"]) for e in ev if e["event"] == "eval")


class OddHello(NetClient):
    def hello(self):
        h = super().hello()
        h["gpu"] = {"vendor": ["not", "a", "string"], "description": math.nan, "extra": {"deep": 1}}
        return h


def test_odd_hello_fields_join_normally(tmp_path):          # review Important 3
    c, s = asyncio.run(run_with(replace(CFG, min_devices=2), tmp_path, [NetClient("", "dev-a"), OddHello("", "dev-b")]))
    ev = events(s)
    assert {e["device"] for e in ev if e["event"] == "result"} == {"dev-a", "dev-b"}
    joined = next(e for e in ev if e["event"] == "joined" and e["device"] == "dev-b")
    assert all(isinstance(v, str) for v in joined["gpu"].values())


# ---- protocol 3: the weights cache (spec/protocol.md, "Weights cache") ----
def test_protocol_2_is_refused(tmp_path):
    async def main():
        c, server, base = await start(CFG, tmp_path)
        async with aiohttp.ClientSession() as http:
            async with http.ws_connect(base + "ws") as ws:
                await ws.send_json(NetClient(base, "dev-x").hello() | {"protocol": 2})
                reply = await ws.receive_json()
        c.stop()
        await c.run_async()
        await server.close()
        return reply

    reply = asyncio.run(main())
    assert (reply["accepted"], reply["reason"], reply["protocol"]) == (False, "protocol_version", 6)


@pytest.mark.parametrize("old", [3, 5])  # 3: a page cached from before float16 transfers; 5: before streaming
def test_old_pages_are_refused(tmp_path, old):
    async def main():
        c, server, base = await start(CFG, tmp_path)
        async with aiohttp.ClientSession() as http:
            async with http.ws_connect(base + "ws") as ws:
                await ws.send_json(NetClient(base, "dev-x").hello() | {"protocol": old})
                reply = await ws.receive_json()
        c.stop()
        await c.run_async()
        await server.close()
        return reply

    reply = asyncio.run(main())
    assert (reply["accepted"], reply["reason"], reply["protocol"]) == (False, "protocol_version", 6)


ASYNC = replace(NET, mode="async", buffer=2, max_rounds=6, min_devices=2, checkpoint_every=1)


def _probe_sends(ev, device):
    return [e for e in ev if e["event"] == "sent" and e["what"] == "probe" and e["device"] == device]


def test_cached_weights_are_not_sent_twice(tmp_path):
    from host.experiments.replay import compare
    clients = [NetClient("", d, cache_bytes=10**9) for d in ("dev-a", "dev-b")]
    c, s = asyncio.run(run_with(ASYNC, tmp_path, clients))
    ev = events(s)
    cached = [e for e in ev if e["event"] == "sent" and e.get("cached")]
    assert cached and all(e["what"] == "probe" and "weights" not in e["parts"] for e in cached)
    for cl in clients:
        assert len(set(cl.fetched)) == len(cl.fetched)  # nothing is downloaded twice
        counted = sum(e["wire_bytes"] for e in ev if e["event"] == "sent" and e["device"] == cl.device_id)
        assert cl.wire == counted, (cl.device_id, cl.wire, counted)  # skipped downloads aren't counted
    assert compare(s.run_dir)["max_rel_err"] == 0.0


def test_no_cache_without_budget(tmp_path):
    c, s = asyncio.run(run_with(ASYNC, tmp_path, [NetClient("", "dev-a"), NetClient("", "dev-b")]))
    assert not [e for e in events(s) if e["event"] == "sent" and e.get("cached")]


def test_prefetched_data_is_not_fetched_twice(tmp_path):  # network design, section 4
    from host.experiments.replay import compare
    clients = [NetClient("", d, cache_bytes=10**9) for d in ("dev-a", "dev-b")]
    c, s = asyncio.run(run_with(ASYNC, tmp_path, clients))
    ev = events(s)
    pre = [e for e in ev if e["event"] == "sent" and e["what"] == "prefetch"]
    assert pre and all(set(e["parts"]) == {"batch", "chunk"} for e in pre)
    for cl in clients:
        assert len(set(cl.fetched)) == len(cl.fetched), "an object was downloaded twice"
        counted = sum(e["wire_bytes"] for e in ev if e["event"] == "sent" and e["device"] == cl.device_id)
        assert cl.wire == counted, (cl.device_id, cl.wire, counted)  # the host's byte count is what was downloaded
    assert [e for e in ev if e["event"] == "sent" and e.get("prefetched")]
    assert compare(s.run_dir)["max_rel_err"] == 0.0


def test_a_new_run_starts_with_no_prefetch_left_over(tmp_path):  # final review C1
    """Job numbers restart at 1 in the next run: a prefetch the last run left behind must not stand in for a job's
    data (the device would train on the old run's samples, or fail to download them)."""
    from host.coordinator.async_engine import make_coordinator

    async def main():
        c, server, base = await start(ASYNC, tmp_path)
        clients = [NetClient(base.rstrip("/"), d, cache_bytes=10**9, stay=True) for d in ("dev-a", "dev-b")]
        tasks = [asyncio.create_task(cl.run()) for cl in clients]
        await until(lambda: len(c.active) == 2)
        await c.run_async()
        devs = list(server.wgdt.by_id.values())
        before = [d._pre for d in devs]
        server.wgdt.attach(make_coordinator(ASYNC, [], tmp_path, wait_for_devices=True))
        after = [d._pre for d in devs]
        server.wgdt.c.log.close()
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await server.close()
        return before, after

    before, after = asyncio.run(main())
    assert any(before), "the first run left no prefetch behind: the test doesn't exercise the bug"
    assert after == [None] * len(after)


def test_a_prefetch_for_a_job_already_probed_is_not_sent(tmp_path):  # final review I1
    from host.coordinator.netdevice import NetDevice
    from host.coordinator.store import ObjectStore

    class Ws:
        def __init__(self):
            self.sent = []

        async def send_json(self, m):
            self.sent.append(m)

    class Log:
        def __init__(self):
            self.ev = []

        def event(self, kind, **kw):
            self.ev.append({"event": kind, **kw})

    async def main():
        ws, log = Ws(), Log()
        d = NetDevice("dev-a", "a", {}, ws, ObjectStore(), "g", log)
        d._graph_sent = True
        batch = {"x": torch.ones(2, 3), "y": torch.zeros(2, dtype=torch.int32)}
        probe = asyncio.create_task(d.probe(5, {}, {"w": torch.ones(4)}, batch, {"lr": 0.1}))
        await until(lambda: ws.sent)  # the probe for job 5 is out
        await d.prefetch(5, batch, batch)  # and its prefetch lands only now (the previous job ended early)
        probe.cancel()
        return ws.sent, log.ev

    sent, ev = asyncio.run(main())
    assert [m["type"] for m in sent] == ["probe"]
    assert [e["what"] for e in ev if e["event"] == "sent"] == ["probe"]  # the batch is counted once


def test_probe_result_matmul_is_recorded_and_bad_ones_dropped(tmp_path):    # Review Focus 1
    good = {"kernel": "reg8", "tiled_ms": 44.0, "reg8_ms": 34.0, "remembered": False}
    c, s = asyncio.run(run_with(CFG, tmp_path, [NetClient("", "dev-a", matmul=good),
                                                NetClient("", "dev-b", matmul={"kernel": "fast", "tiled_ms": "x"})]))
    probes = [e for e in events(s) if e["event"] == "probe"]
    assert probes and all(e["matmul"] == good for e in probes if e["device"] == "dev-a")
    assert all("matmul" not in e for e in probes if e["device"] == "dev-b")
    assert not any(e["event"] == "dropped" for e in events(s))


def test_matmul_field_checks():                         # the host's trust boundary for probe_result.matmul
    from host.coordinator.netdevice import _matmul
    ok = {"kernel": "tiled", "tiled_ms": 6.2, "reg8_ms": None, "remembered": False}
    assert _matmul({"matmul": ok}) == ok
    for bad in ([], "reg8", {**ok, "kernel": ["tiled"]}, {**ok, "kernel": "fast"}, {**ok, "tiled_ms": True},
                {**ok, "tiled_ms": float("nan")}, {**ok, "reg8_ms": -1}, {**ok, "remembered": 1},
                {**ok, "tiled_ms": 10 ** 400}, {**ok, "extra": 1}):
        assert _matmul({"matmul": bad}) is None, bad
    assert _matmul({}) is None


def test_probe_matmul_may_carry_a_third_kernel():      # spec/protocol.md, probe_result (2027-01-01)
    from host.coordinator.netdevice import _matmul
    good = {"kernel": "reg8", "tiled_ms": 44.0, "reg8_ms": 34.0, "remembered": False}
    third = {**good, "kernel": "reg8x4", "reg8x4_ms": 30.0}
    assert _matmul({"matmul": third}) == third
    assert _matmul({"matmul": {**good, "reg8x4_ms": None}}) == {**good, "reg8x4_ms": None}
    assert _matmul({"matmul": good}) == good  # a device that times two kernels (the iPhone app)
    for bad in ({**third, "reg8x4_ms": -1}, {**third, "reg8x4_ms": float("nan")}, {**third, "kernel": "wide"},
                {**third, "extra": 1}):
        assert _matmul({"matmul": bad}) is None, bad


# ---- protocol 4: float16 downloads, change uploads, non_finite (spec/protocol.md) ----
F16 = replace(CFG, weights="float16")


def test_diverged_device_is_dropped_and_the_run_continues(tmp_path):    # Review Focus 3
    c, s = asyncio.run(run_with(F16, tmp_path, [NetClient("", "dev-a"), NetClient("", "dev-b", diverge=2)]))
    ev = events(s)
    errs = [e for e in ev if e["event"] == "device_error"]
    assert [(e["device"], e["code"], e["round"]) for e in errs] == [("dev-b", "non_finite", 2)]
    assert [(e["device"], e["phase"]) for e in by_round(ev, "dropped", 2)] == [("dev-b", "train")]
    smp = lambda e: load_samples(s.run_dir, e)
    returned = smp(next(e for e in by_round(ev, "probe", 2) if e["device"] == "dev-b")) + \
        smp(next(e for e in by_round(ev, "job", 2) if e["device"] == "dev-b"))
    served = [i for kind in ("probe", "job") for e in by_round(ev, kind, 3) for i in smp(e)]
    assert set(returned) <= set(served)              # back in the pool: round 3 hands them out again
    assert s.rounds == 3 and s.stopped_by == "max_rounds"


class _Upload(NetClient):
    """A float16 run's device that uploads something other than a change for the job in round 2."""
    kind = None

    async def on_job(self, msg):
        if msg["round"] != 2:
            return await super().on_job(msg)
        assert msg["result_kind"] == "change"
        own = {k: torch.zeros_like(v) for k, v in self.weights.items()}
        if self.kind == "full":
            body = encode_tensor_set(self.weights)               # float32: a full weights set, not a change
        elif self.kind == "extra":
            body = encode_change({**own, "bogus": torch.zeros(2)})
        elif self.kind == "missing":
            body = encode_change({k: v for k, v in list(own.items())[1:]})
        else:                                                    # "shape"
            k = next(iter(own))
            body = encode_change({**own, k: torch.zeros(own[k].numel() + 1)})
        status, resp = await self.post_upload(2, body)
        if status == 200:
            await self.ws.send_json({"type": "result", "round": 2, "weights_id": resp["id"], "samples": 1,
                                     "losses": [0.0] * msg["steps"], "gpu_ms": 0})


@pytest.mark.parametrize("kind", ["full", "extra", "missing", "shape"])
def test_a_bad_change_upload_drops_the_device_not_the_run(tmp_path, kind):
    bad = _Upload("", "dev-b")
    bad.kind = kind
    c, s = asyncio.run(run_with(F16, tmp_path, [NetClient("", "dev-a"), bad]))
    ev = events(s)
    assert [e["device"] for e in by_round(ev, "dropped", 2)] == ["dev-b"]
    assert s.rounds == 3 and s.stopped_by == "max_rounds"


def test_float32_run_sends_no_result_kind(tmp_path):
    seen = []

    class Watch(NetClient):
        async def on_job(self, msg):
            seen.append(msg.get("result_kind"))
            await super().on_job(msg)

    asyncio.run(run_with(CFG, tmp_path, [Watch("", "dev-a")]))
    assert seen and set(seen) == {None}


def test_float32_job_has_no_upload_encoding(tmp_path):  # Review Focus 1
    jobs = []

    class Watch(NetClient):
        async def on_job(self, msg):
            jobs.append(msg)
            await super().on_job(msg)

    asyncio.run(run_with(CFG, tmp_path, [Watch("", "dev-a")]))
    assert jobs and not any("upload_encoding" in m or "result_kind" in m for m in jobs)


# ---- protocol 5: gzip change uploads (docs/superpowers/specs/2026-11-16-lossless-float16-design.md) ----
F16Z = replace(F16, compress_uploads=True)


def test_gunzip_capped_boundary():  # Review Focus 3
    data = os.urandom(1000)
    assert gunzip_capped(gzip.compress(data), 1000) == data
    with pytest.raises(UploadTooLarge):
        gunzip_capped(gzip.compress(data + b"x"), 1000)


def test_gunzip_capped_bomb_stays_small():
    bomb = zlib.compressobj(9, zlib.DEFLATED, 31)
    body = b"".join(bomb.compress(b"\0" * 2**20) for _ in range(256)) + bomb.flush()  # 256 MiB of zeros
    tracemalloc.start()
    try:
        with pytest.raises(UploadTooLarge):
            gunzip_capped(body, 10 * 2**20)
        assert tracemalloc.get_traced_memory()[1] < 40 * 2**20
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("body", [b"not gzip", gzip.compress(b"x" * 100)[:-8], gzip.compress(b"x") + b"junk",
                                  gzip.compress(b"a") + gzip.compress(b"b"), b""],
                         ids=["garbage", "truncated", "trailing", "two members", "empty"])
def test_gunzip_capped_refuses_bad_gzip(body):
    with pytest.raises(ValueError):
        gunzip_capped(body, 10**6)


def test_gzip_uploads_give_the_same_run(tmp_path):
    jobs = []

    class Watch(NetClient):
        async def on_job(self, msg):
            jobs.append(msg)
            await super().on_job(msg)

    cz, sz = asyncio.run(run_with(F16Z, tmp_path / "gz", [Watch("", "dev-a"), NetClient("", "dev-b")]))
    c, s = asyncio.run(run_with(F16, tmp_path / "plain", [NetClient("", "dev-a"), NetClient("", "dev-b")]))
    assert jobs and all(m["upload_encoding"] == "gzip" and m["result_kind"] == "change" for m in jobs)
    ev = events(sz)
    assert sz.rounds == 3 and not any(e["event"] in ("dropped", "upload_rejected") for e in ev)
    assert all(v["ok"] for v in (e for e in ev if e["event"] == "verify"))
    ups = [e for e in ev if e["event"] == "uploaded"]
    assert ups and all(e["wire_bytes"] < e["bytes"] for e in ups)
    assert all(torch.equal(cz.weights[k], c.weights[k]) for k in c.weights)  # lossless: the same training


class GzipUploader(NetClient):
    """Round 1: posts bad gzip bodies and a gzipped plain (unshuffled) change set before its real upload."""
    replies = []

    async def on_job(self, msg):
        if msg["round"] == 1:
            plain = gzip.compress(encode_change({k: torch.zeros_like(v) for k, v in self.weights.items()}))
            full = gzip.compress(encode_change({k: torch.zeros_like(v) for k, v in self.weights.items()}, shuffle=True))
            for body in (gzip.compress(b"\0" * 10**7), b"not gzip", full[:-8], plain):
                self.replies.append(await self.post_upload(1, body, content_type="application/gzip"))
            self.replies.append(await self.post_upload(1, encode_change(  # an uncompressed upload in the same run
                {k: torch.zeros_like(v) for k, v in self.weights.items()}, shuffle=True)))
        await super().on_job(msg)


def test_bad_gzip_uploads_are_refused(tmp_path):  # Review Focus 4: a plain change set is accepted
    GzipUploader.replies = []
    c, s = asyncio.run(run_with(F16Z, tmp_path, [NetClient("", "dev-a"), GzipUploader("", "dev-b")]))
    statuses = [st for st, _ in GzipUploader.replies]
    assert statuses == [413, 422, 422, 200, 200]
    assert "inflates" in GzipUploader.replies[0][1]["error"]
    assert all("gzip" in GzipUploader.replies[i][1]["error"] for i in (1, 2))
    ev = events(s)
    assert [e["status"] for e in ev if e["event"] == "upload_rejected"] == [413, 422, 422]
    assert s.rounds == 3 and sum(e["event"] == "result" for e in ev) == 6


def test_ios_shaders_are_served(tmp_path):
    """The iPhone app compiles its tensor-op matmuls from the host's copy (spec: M12), so a change needs no reinstall."""
    async def main():
        c, server, base = await start(CFG, tmp_path)
        async with aiohttp.ClientSession() as http:
            async with http.get(base + "ios/shaders/matmul.metal") as r:
                got = r.status, await r.text()
        await server.close()
        return got

    status, text = asyncio.run(main())
    assert status == 200 and "matmul2d" in text
