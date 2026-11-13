"""Live map (build step 5d): the host logs `sent` when a probe or job goes out (spec/protocol.md, Dashboard)."""
import asyncio

from netclient import NetClient
from test_engine import events
from test_net import NET, start


def test_sent_logged_for_every_probe_and_job(tmp_path):
    async def main():
        c, server, base = await start(NET, tmp_path)
        clients = [asyncio.create_task(NetClient(base, d).run()) for d in ("dev-a", "dev-b")]
        s = await c.run_async()
        await asyncio.wait_for(asyncio.gather(*clients), 10)
        await server.close()
        return s

    ev = events(asyncio.run(main()))
    sent = [e for e in ev if e["event"] == "sent"]
    for d in ("dev-a", "dev-b"):
        mine = [e for e in sent if e["device"] == d]
        assert [(e["round"], e["what"]) for e in mine] == [(1, "probe"), (1, "job"), (2, "probe"), (2, "job"),
                                                            (3, "probe"), (3, "job")]
        assert all(e["bytes"] == sum(e["parts"].values()) and e["bytes"] > 0 for e in mine)
        probes = [e for e in mine if e["what"] == "probe"]
        assert "graph" in probes[0]["parts"] and all("graph" not in p["parts"] for p in probes[1:])
        assert all(set(p["parts"]) - {"graph"} == {"weights", "batch"} for p in probes)
        assert all(set(e["parts"]) == {"chunk"} for e in mine if e["what"] == "job")
        up = {e["round"]: e["bytes"] for e in ev if e["event"] == "uploaded" and e["device"] == d}
        assert all(p["parts"]["weights"] == up[p["round"]] for p in probes)  # same tensors, same encoding
    idx = {id(e): i for i, e in enumerate(ev)}
    for d in ("dev-a", "dev-b"):  # sent goes out before the device's reply is logged
        s1 = next(e for e in sent if e["device"] == d and e["round"] == 1 and e["what"] == "probe")
        p1 = next(e for e in ev if e["event"] == "probe" and e["device"] == d)
        assert idx[id(s1)] < idx[id(p1)]


# ---- final review Important 1: replies are logged as they come, so the live map shows the round as it happens ----
from dataclasses import replace

from host.coordinator.engine import Coordinator
from host.coordinator.sim import SimDevice
from test_engine import BASE


class SlowProbe(SimDevice):
    """Answers its probe only once the other device's probe has been logged (or after 2 s)."""
    seen = None

    async def probe(self, rnd, ir, weights, batch, hyper, **kw):
        for _ in range(200):
            if any(e["event"] == "probe" and e["device"] != self.device_id and e["round"] == rnd for e in self.seen):
                break
            await asyncio.sleep(0.01)
        else:
            self.saw_other_first = False
            return await super().probe(rnd, ir, weights, batch, hyper, **kw)
        self.saw_other_first = True
        return await super().probe(rnd, ir, weights, batch, hyper, **kw)


def test_each_probe_is_logged_when_its_device_answers(tmp_path):
    slow = SlowProbe("b", 0.05, 1e-3)
    c = Coordinator(replace(BASE, max_rounds=1, deadline_factor=1000), [SimDevice("a", 0.05, 1e-3), slow], tmp_path)
    seen = slow.seen = []
    c.log.listeners.append(lambda e: seen.append({**e, "round": c.round}))
    c.run()
    assert slow.saw_other_first   # a's probe event was out while b was still probing
