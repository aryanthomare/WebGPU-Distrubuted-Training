"""Streaming DiLoCo, stage 2 (docs/superpowers/plans/2026-12-25-streaming-diloco-stage2.md): the engine with
network devices over the real server (spec/protocol.md, "Streaming mode (protocol 6)")."""
import asyncio
from dataclasses import replace
from pathlib import Path

import torch

from host.coordinator.groups import groups
from host.coordinator.streaming_engine import StreamingCoordinator
from host.encoding import decode_tensor_set
from netclient import NetClient
from test_engine import events
from test_net import start
from test_server import until
from test_streaming import S, of

NS = replace(S, max_rounds=6, checkpoint_every=1, fragments=2, deadline_factor=10)


async def _run(cfg, tmp_path, clients, before=None):
    c, server, base = await start(cfg, tmp_path)
    for cl in clients:
        cl.base = base.rstrip("/")
    tasks = [asyncio.create_task(cl.run()) for cl in clients]
    await until(lambda: len(c.active) == len(clients))
    s = await c.run_async()
    await asyncio.wait_for(asyncio.gather(*tasks), 10)
    await server.close()
    return c, s


def run(cfg, tmp_path, clients):
    c, s = asyncio.run(_run(cfg, tmp_path, clients))
    return c, s, events(s)


def checkpoint(run_dir, r):
    return decode_tensor_set((Path(run_dir) / "checkpoints" / f"round-{r:05d}.wgts").read_bytes())


def test_two_net_devices_stream(tmp_path):
    clients = [NetClient("", d) for d in ("dev-a", "dev-b")]
    c, s, ev = run(NS, tmp_path, clients)
    assert (s.stopped_by, s.rounds) == ("max_rounds", 6)
    assert all(e["group"] == e["round"] % 2 for e in of(ev, "result"))
    g = groups(c.weights, 2)
    moved = 0
    for r in range(2, 7):  # a round changes only its group (a round no job reached changes nothing)
        before, after = checkpoint(s.run_dir, r - 1), checkpoint(s.run_dir, r)
        changed = {k for k in after if not torch.equal(before[k], after[k])}
        assert changed <= set(g[r % 2]), (r, changed)
        moved += bool(changed)
    assert moved >= 2
    merges = of(ev, "merge")
    assert merges and all(e["delay_s"] >= 0 for e in merges)
    assert {e["device"] for e in merges} == {"dev-a", "dev-b"}
    assert sum(len(cl.applied) for cl in clients) == len(merges)
    assert not of(ev, "dropped") and not of(ev, "upload_rejected")
    v = of(ev, "verify")
    assert sorted(e["device"] for e in v) == ["dev-a", "dev-b"] and all(e["ok"] for e in v)


def test_float16_stream(tmp_path):
    cfg = replace(NS, weights="float16", compress_uploads=True)
    c, s, ev = run(cfg, tmp_path, [NetClient("", d) for d in ("dev-a", "dev-b")])
    assert s.stopped_by == "max_rounds"
    assert not of(ev, "dropped") and not of(ev, "upload_rejected") and of(ev, "merge")
    sent = [e for e in of(ev, "sent") if e["what"] == "merge"]
    assert sent and all(list(e["parts"]) == ["weights"] for e in sent)
    assert all(e["ok"] for e in of(ev, "verify"))


class AllParams(NetClient):
    def upload_names(self, msg):
        return list(self.start)


class OtherGroup(NetClient):
    def upload_names(self, msg):
        others = [k for k in self.start if k not in msg["group"]]
        return others or msg["group"]


def test_a_float32_upload_of_every_param_is_refused(tmp_path):  # Review Focus 4
    c, s, ev = run(NS, tmp_path, [AllParams("", "dev-a"), NetClient("", "dev-b")])
    assert s.stopped_by == "max_rounds"
    rej = of(ev, "upload_rejected")
    assert rej and all(e["status"] == 422 and e["device"] == "dev-a" for e in rej)


def test_a_float16_change_of_the_wrong_group_drops_the_device(tmp_path):  # Review Focus 4
    cfg = replace(NS, weights="float16")
    c, s, ev = run(cfg, tmp_path, [OtherGroup("", "dev-a"), NetClient("", "dev-b")])
    assert s.stopped_by == "max_rounds"
    assert {e["device"] for e in of(ev, "dropped")} == {"dev-a"}


class FailsOnce(NetClient):
    """Answers its second streaming job with gpu_error, then behaves."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.streams, self.error_at = 0, None

    async def on_job(self, msg):
        if msg.get("stream"):
            self.streams += 1
            if self.streams == 2:
                await self.ws.send_json({"type": "error", "code": "gpu_error", "round": msg["round"], "message": "x"})
                self.error_at = len(self.received)  # what came next is read once the run is over
                return
        await super().on_job(msg)


def test_a_dropped_device_downloads_again(tmp_path):
    a = FailsOnce("", "dev-a")
    c, s, ev = run(NS, tmp_path, [a, NetClient("", "dev-b")])
    assert s.stopped_by == "max_rounds"
    nxt = [m["type"] for m in a.received[a.error_at:] if m["type"] in ("probe", "job")]
    assert nxt and nxt[0] == "probe", nxt


class SilentOnce(NetClient):
    """Applies the merges of one streaming job and trains it, but sends no result: the host cuts it off."""
    silent = None

    async def on_stream(self, msg):
        if self.silent is None and self.merges and not self.hold:
            self.silent = msg["round"]
        await super().on_stream(msg)

    async def post_upload(self, rnd, *a, **kw):
        return (409, {}) if rnd == self.silent else await super().post_upload(rnd, *a, **kw)


def test_merges_of_a_cut_off_job_are_not_lost(tmp_path, monkeypatch):
    # this client downloads merges only between its jobs (a browser: as they arrive), so on a busy machine the host could
    # have deleted one by then: keep them all
    monkeypatch.setattr(StreamingCoordinator, "keep_from", lambda self, rnd: 0)
    a = SilentOnce("", "dev-a")
    c, s, ev = run(replace(NS, weights="float16", deadline_factor=3, max_rounds=10), tmp_path, [a, NetClient("", "dev-b")])
    assert ("dev-a", a.silent, "deadline") in [(e["device"], e["round"], e["reason"]) for e in of(ev, "dropped")]
    logged = [e["round"] for e in of(ev, "merge") if e["device"] == "dev-a"]
    assert len(logged) > 1 and logged == [r for r, _ in a.applied][:len(logged)]  # the last job may outlive the run


class MadeUpMerge(NetClient):
    """Reports a merge it was never sent."""

    async def on_stream(self, msg):
        await self.ws.send_json({"type": "merged", "round": 999, "step": 0})
        await super().on_stream(msg)


def test_a_made_up_merge_is_ignored(tmp_path):
    c, s, ev = run(NS, tmp_path, [MadeUpMerge("", "dev-a"), NetClient("", "dev-b")])
    assert s.stopped_by == "max_rounds" and not [e for e in of(ev, "merge") if e["round"] == 999]


def test_waits_for_min_devices(tmp_path):
    async def main():
        c, server, base = await start(NS, tmp_path)
        a, b = NetClient(base, "dev-a"), NetClient(base, "dev-b")
        ta = asyncio.create_task(a.run())
        await until(lambda: len(c.active) == 1)
        task = asyncio.create_task(c.run_async())
        await asyncio.sleep(0.8)  # more than two rounds' time
        waiting, started = c.state, bool(c._rounds) or c.round > 0
        tb = asyncio.create_task(b.run())
        s = await task
        await asyncio.wait_for(asyncio.gather(ta, tb), 10)
        await server.close()
        return waiting, started, s

    waiting, started, s = asyncio.run(main())
    assert waiting == "waiting" and not started
    assert s.stopped_by == "max_rounds"


class BlockMerges:
    """A device's socket on which merge messages never finish sending (a dead link); the rest goes through."""

    def __init__(self, ws):
        self.ws = ws

    async def send_json(self, msg):
        if msg.get("type") == "merge":
            await asyncio.Event().wait()
        return await self.ws.send_json(msg)

    def __getattr__(self, k):
        return getattr(self.ws, k)


def test_merge_sends_end_with_the_run(tmp_path):  # Review Focus 5
    async def main():
        c, server, base = await start(NS, tmp_path)
        clients = [NetClient(base, d) for d in ("dev-a", "dev-b")]
        tasks = [asyncio.create_task(cl.run()) for cl in clients]
        await until(lambda: len(c.active) == 2)
        stuck = c.devices["dev-b"]
        stuck.ws = BlockMerges(stuck.ws)
        s = await c.run_async()
        left = [t for t in asyncio.all_tasks() if "_send_merge" in repr(t.get_coro()) and not t.done()]
        await asyncio.wait_for(asyncio.gather(*tasks), 10)
        await server.close()
        return s, left

    s, left = asyncio.run(main())
    assert s.stopped_by == "max_rounds"
    assert not left, left
    ev = events(s)
    assert ev[-1]["event"] == "run_end"


class BadMerged(NetClient):
    async def on_merge(self, msg):
        await super().on_merge(msg)
        for bad in ({}, {"round": -1, "step": 0}, {"round": msg["round"], "step": "x"},
                    {"round": msg["round"], "step": 1.5}):
            await self.ws.send_json({"type": "merged", **bad})


def test_bad_merged_messages(tmp_path):
    c, s, ev = run(NS, tmp_path, [BadMerged("", "dev-a"), NetClient("", "dev-b")])
    assert s.stopped_by == "max_rounds"
    assert [e for e in of(ev, "bad_message") if e["type"] == "merged"]
