"""Build step 5a: event enrichments and the dashboard WebSocket role."""
import asyncio
from dataclasses import replace

from netclient import NetClient
from test_engine import events
from test_net import NET, start


async def run_two_net_devices(tmp_path, **changes):
    c, server, base = await start(replace(NET, **changes), tmp_path)
    clients = [asyncio.create_task(NetClient(base, d).run()) for d in ("dev-a", "dev-b")]
    s = await c.run_async()
    await asyncio.wait_for(asyncio.gather(*clients), 10)
    await server.close()
    return c, s


def test_events_have_time_gpu_ms_and_uploads(tmp_path):
    c, s = asyncio.run(run_two_net_devices(tmp_path, max_rounds=2))
    ev = events(s)
    assert all(isinstance(e["t"], float) for e in ev)
    assert all(e["gpu_ms"] == 0.0 for e in ev if e["event"] in ("probe", "result"))
    assert sum(e["event"] == "uploaded" for e in ev) == 4
