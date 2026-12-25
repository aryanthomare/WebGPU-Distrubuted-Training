"""Restart from the dashboard (build step 5c): the host stays up and runs one run after another."""
import asyncio
from dataclasses import replace

import pytest

from host.coordinator.engine import Coordinator
from test_engine import BASE, devices


# ---- Task 1: engine ----
def test_checkpoint_round_tracks_latest(tmp_path):
    c = Coordinator(BASE, devices(), tmp_path)
    assert c.checkpoint_round is None
    s = c.run()
    assert c.checkpoint_round == 3                       # the final checkpoint
    resumed = Coordinator(replace(BASE, max_rounds=5), devices(), tmp_path, resume_from=s.run_dir)
    assert resumed.checkpoint_round == 3
    resumed.log.close()


def test_cancelled_run_reports_done(tmp_path):
    states = []

    async def main():
        c = Coordinator(replace(BASE, max_rounds=10_000), devices(), tmp_path, on_state=lambda st, r: states.append(st))
        task = asyncio.create_task(c.run_async())
        while c.round < 1:
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
    assert states[-1] == "done"


# ---- Task 2: the server switches runs; new_run / continue; the run loop ----
import json

from aiohttp import WSMsgType
from aiohttp.test_utils import TestServer

from host.coordinator.async_engine import make_coordinator
from host.coordinator.runs import run_until_quit
from host.coordinator.server import Server
from host.experiments.config import buffer_size
from netclient import NetClient
from test_dashboard import Dash
from test_engine import events
from test_net import NET
from test_server import until


class Host:
    """Server + run loop on a plain-HTTP TestServer, with clients that stay connected across runs."""

    async def start(self, tmp_path, cfg=NET, ids=("dev-a", "dev-b"), **loop_options):
        self.root = tmp_path / "runs"
        self.ends = []
        self.server = Server(make_coordinator(cfg, [], self.root, wait_for_devices=True))
        self.ts = TestServer(self.server.app)
        await self.ts.start_server()
        self.base = str(self.ts.make_url("/"))
        self.loop = asyncio.create_task(run_until_quit(self.server, cfg, self.root, on_run_end=self.ends.append,
                                                       **loop_options))
        self.clients = [NetClient(self.base, d, stay=True) for d in ids]
        self.tasks = [asyncio.create_task(c.run()) for c in self.clients]
        self.dash = await Dash(self.base).open()
        self.msgs = []
        self._reader = asyncio.create_task(self._read())
        return self

    async def _read(self):
        async for m in self.dash.ws:
            if m.type != WSMsgType.TEXT:
                break
            self.msgs.append(json.loads(m.data))

    async def send(self, msg):
        await self.dash.ws.send_json(msg)

    def folders(self):
        return sorted(p for p in self.root.iterdir() if p.is_dir())

    async def close(self):
        await self.server.shutdown()
        await asyncio.wait_for(asyncio.gather(*self.tasks, return_exceptions=True), 10)
        await self.dash.close()
        await self.ts.close()

    async def quit(self):
        self.server.quit()
        summary = await asyncio.wait_for(self.loop, 30)
        await self.close()
        return summary


def _events_in(run_dir):
    return [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]


def test_new_run_after_done_uses_the_same_devices(tmp_path):
    async def main():
        h = await Host().start(tmp_path)
        await until(lambda: len(h.ends) == 1, 30)
        await h.send({"type": "new_run"})
        await until(lambda: len(h.ends) == 2, 30)
        return h, await h.quit()

    h, last = asyncio.run(main())
    assert last is h.ends[1] and h.ends[0].run_dir != h.ends[1].run_dir
    assert {e["device"] for e in events(h.ends[1]) if e["event"] == "result"} == {"dev-a", "dev-b"}
    snap = next(m for m in h.msgs if m["type"] == "snapshot")       # the second run's snapshot
    assert not [e for e in snap["history"] if e["event"] == "eval"]
    assert snap["run"]["checkpoint"] is None and snap["run"]["config_max_rounds"] == 3


@pytest.mark.parametrize("stopped_by, early_stop", [
    ("target_accuracy", {"target_accuracy": 0.5}),
    ("target_loss", {"target_loss": 100.0}),
    ("patience", {"patience": 1, "val_fraction": 0.1, "lr": 1e-9}),
])
def test_continue_runs_n_more_rounds_in_the_same_folder(tmp_path, stopped_by, early_stop):
    cfg = replace(NET, checkpoint_every=1, max_rounds=10, **early_stop)          # round 1 meets each; read a round late

    async def main():
        h = await Host().start(tmp_path, cfg)
        await until(lambda: len(h.ends) == 1, 30)
        await h.send({"type": "continue", "rounds": 2})
        await until(lambda: len(h.ends) == 2, 30)
        return h, await h.quit()

    h, last = asyncio.run(main())
    first, cont = h.ends
    assert first.stopped_by == stopped_by and first.rounds == 2
    assert cont.run_dir == first.run_dir and cont.rounds == 4 and cont.stopped_by == "max_rounds"
    ev = events(cont)
    assert [e["round"] for e in ev if e["event"] == "run_resumed"] == [2]
    assert ev[-1]["event"] == "run_end" and ev[-1]["round"] == 4


def test_new_run_mid_run_stops_then_starts_once(tmp_path):
    async def main():
        h = await Host().start(tmp_path, replace(NET, max_rounds=50))
        await until(lambda: h.server.c.round >= 2, 30)
        for _ in range(3):
            await h.send({"type": "new_run"})
        await until(lambda: len(h.ends) == 1, 30)
        await until(lambda: len(h.folders()) == 2 and h.server.c.round >= 1, 30)
        await asyncio.sleep(0.3)
        return h, await h.quit()

    h, _ = asyncio.run(main())
    assert h.ends[0].stopped_by == "stop"
    assert [e.get("then") for e in events(h.ends[0]) if e["event"] == "stop_requested"] == ["new_run"]
    assert len(h.folders()) == 2 and len(h.ends) == 2


def test_continue_refused_mid_run_and_without_checkpoint(tmp_path):
    async def main():
        h = await Host().start(tmp_path, replace(NET, max_rounds=50, checkpoint_every=1000))
        await until(lambda: h.server.c.round >= 1, 30)
        await h.send({"type": "continue", "rounds": 2})
        await until(lambda: any(e["event"] == "bad_message" for e in _events_in(h.folders()[0])), 10)
        await h.send({"type": "stop", "force": True})            # abandoned within a round: no checkpoint yet
        await until(lambda: len(h.ends) == 1, 30)
        for rounds in (2, True, 0, 100001):
            await h.send({"type": "continue", "rounds": rounds})
        await asyncio.sleep(0.5)
        started = len(h.folders())
        return h, started, await h.quit()

    h, started, _ = asyncio.run(main())
    bad = [e for e in _events_in(h.folders()[0]) if e["event"] == "bad_message"]
    assert bad and bad[0]["type"] == "continue"
    assert h.ends == [None] and started == 1


def test_force_stop_keeps_host_up(tmp_path):
    async def main():
        h = await Host().start(tmp_path, replace(NET, max_rounds=50))
        await until(lambda: h.server.c.round >= 1, 30)
        await h.send({"type": "stop", "force": True})
        await until(lambda: len(h.ends) == 1, 30)
        await until(lambda: all(any(m.get("type") == "run_state" and m.get("state") == "done" for m in c.received)
                                for c in h.clients), 10)
        connected = not any(t.done() for t in h.tasks)
        await h.send({"type": "new_run"})
        await until(lambda: len(h.ends) == 2, 60)
        return h, connected, await h.quit()

    h, connected, last = asyncio.run(main())
    assert connected and h.ends[0] is None
    assert last.stopped_by == "max_rounds" and last.rounds == 50
    assert {e["device"] for e in events(last) if e["event"] == "result"} == {"dev-a", "dev-b"}


def test_device_joining_between_runs_takes_part(tmp_path):
    async def main():
        h = await Host().start(tmp_path)
        await until(lambda: len(h.ends) == 1, 30)
        late = NetClient(h.base, "dev-c", stay=True)
        h.clients.append(late)
        h.tasks.append(asyncio.create_task(late.run()))
        await until(lambda: late.welcome is not None, 10)
        await h.send({"type": "new_run"})
        await until(lambda: len(h.ends) == 2, 30)
        return h, await h.quit()

    h, last = asyncio.run(main())
    assert {e["device"] for e in events(last) if e["event"] == "result"} == {"dev-a", "dev-b", "dev-c"}


def test_attach_resets_object_store(tmp_path):
    async def main():
        h = await Host().start(tmp_path)
        await until(lambda: len(h.ends) == 1, 30)
        graph_id, old = h.server.graph_id, h.server.store
        h.server.attach(Coordinator(NET, [], h.root, wait_for_devices=True))
        sizes = (len(old._data), len(h.server.store._data))
        same = h.server.graph_id == graph_id and h.server.store.get(graph_id) is not None
        h.server.c.log.close()
        h.loop.cancel()
        await asyncio.gather(h.loop, return_exceptions=True)
        await h.close()
        return sizes, same

    (old_n, new_n), same = asyncio.run(main())
    assert old_n > 1 and new_n == 1 and same


def test_host_quit_closes_devices_with_4000(tmp_path):            # final review Important 1
    async def main():
        h = await Host().start(tmp_path)
        await until(lambda: len(h.ends) == 1, 30)
        await h.quit()
        return h

    h = asyncio.run(main())
    assert [c.close_code for c in h.clients] == [4000, 4000]   # the code that tells a device the host quit


def test_second_new_run_while_next_run_starts_is_ignored(tmp_path):   # final review Important 2 (double click)
    async def main():
        h = await Host().start(tmp_path)
        await until(lambda: len(h.ends) == 1, 30)
        nxt = Coordinator(NET, [], h.root, wait_for_devices=True)
        h.server.attach(nxt)                                     # as the run loop does, before the run starts
        h.server._dashboard_message({"type": "new_run"})
        h.server._dashboard_message({"type": "continue", "rounds": 2})
        result = (nxt._stop, h.server._next)
        nxt.log.close()
        h.loop.cancel()
        await asyncio.gather(h.loop, return_exceptions=True)
        await h.close()
        return result

    stopped, pending = asyncio.run(main())
    assert stopped is False and pending is None


def test_once_returns_after_first_run(tmp_path):
    async def main():
        h = await Host().start(tmp_path, once=True)
        s = await asyncio.wait_for(h.loop, 30)
        await h.close()
        return s

    s = asyncio.run(main())
    assert s.rounds == 3 and s.stopped_by == "max_rounds"


# ---- devices needed, set from the dashboard ----
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_dashboard_lowers_devices_needed_and_the_run_starts(tmp_path, mode):
    cfg = replace(NET, mode=mode)  # min_devices 2, and only one device connects

    async def main():
        h = await Host().start(tmp_path, cfg, ids=("dev-a",))
        await until(lambda: h.clients[0].welcome is not None and h.server.c.state == "waiting", 10)
        await h.send({"type": "min_devices", "value": 1})
        await until(lambda: len(h.ends) == 1, 30)
        await h.send({"type": "new_run"})  # the next run keeps the dashboard's value
        await until(lambda: len(h.ends) == 2, 30)
        return h, await h.quit()

    h, last = asyncio.run(main())
    first, second = h.ends
    assert first.stopped_by == second.stopped_by == "max_rounds"
    changed = [e for e in events(first) if e["event"] == "min_devices"]
    assert [(e["value"], e["was"]) for e in changed] == [(1, 2)]
    snap = next(m for m in h.msgs if m["type"] == "snapshot")  # the second run's snapshot
    assert snap["run"]["min_devices"] == 1
    assert {e["device"] for e in events(second) if e["event"] == "result"} == {"dev-a"}


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_continue_after_devices_needed_changed(tmp_path, mode):
    cfg = replace(NET, mode=mode)  # min_devices 2

    async def main():
        h = await Host().start(tmp_path, cfg)
        await until(lambda: len(h.ends) == 1, 30)
        await h.send({"type": "min_devices", "value": 1})
        await h.send({"type": "continue", "rounds": 2})
        await until(lambda: len(h.ends) == 2 or h.loop.done(), 30)
        return h, await h.quit()

    h, last = asyncio.run(main())
    assert last.run_dir == h.ends[0].run_dir and last.rounds == h.ends[0].rounds + 2
    assert h.server.c.cfg.min_devices == 1
    if mode == "async":
        assert buffer_size(h.server.c.cfg) == 2  # a run keeps the buffer it started with (spec/protocol.md)


def test_dashboard_raising_devices_needed_pauses_the_run(tmp_path):
    cfg = replace(NET, min_devices=1, max_rounds=10_000)

    async def main():
        h = await Host().start(tmp_path, cfg, ids=("dev-a",))
        await until(lambda: h.server.c.round >= 1, 30)
        await h.send({"type": "min_devices", "value": 2})
        await until(lambda: h.server.c.state == "paused", 30)
        await h.send({"type": "stop", "force": False})
        await until(lambda: len(h.ends) == 1, 30)
        return h, await h.quit()

    h, _ = asyncio.run(main())
    ev = events(h.ends[0])
    at = next(i for i, e in enumerate(ev) if e["event"] == "min_devices")
    assert [e for e in ev[at:] if e["event"] == "paused"]
    assert h.ends[0].stopped_by == "stop"


def test_dashboard_devices_needed_refuses_bad_values(tmp_path):
    async def main():
        h = await Host().start(tmp_path, ids=("dev-a",))
        await until(lambda: h.server.c.state == "waiting", 10)
        for v in (0, -1, True, "3", 2.5, None):
            await h.send({"type": "min_devices", "value": v})
        await h.send({"type": "min_devices"})
        await until(lambda: sum(1 for e in _events_in(h.server.c.log.dir) if e["event"] == "bad_message") == 7, 10)
        c = h.server.c
        await h.quit()
        return c

    c = asyncio.run(main())
    assert c.cfg.min_devices == 2
    assert not [e for e in _events_in(c.log.dir) if e["event"] == "min_devices"]
