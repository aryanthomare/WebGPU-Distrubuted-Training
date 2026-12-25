"""The host's run loop (build step 5c): run, wait for a dashboard's next command, start the next run on the same
server and connections. host/serve.py drives it; tests drive it on a plain-HTTP server."""
import asyncio
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from host.coordinator.async_engine import make_coordinator
from host.coordinator.engine import Coordinator
from host.experiments.config import RunConfig


@dataclass(frozen=True)
class NextRun:
    kind: Literal["new", "continue"]
    rounds: int | None = None  # continue: how many more rounds


async def run_until_quit(server, cfg: RunConfig, runs_root: Path, *, once: bool = False, on_coordinator=None,
                         on_run_end=None):
    """Run server.c, then each run a dashboard asks for, until server.quit() (or after one run with once).
    Returns the last run's RunSummary (None if a force stop abandoned it)."""
    c = server.c
    while True:
        if on_coordinator:
            on_coordinator(c)
        server.run_task = asyncio.create_task(c.run_async())
        try:
            summary = await server.run_task
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():  # the host itself is being stopped (second Ctrl+C)
                raise
            summary = None  # a dashboard's force stop abandoned this run; the host stays up
        finally:
            server.run_task = None
        if on_run_end:
            on_run_end(summary)
        if once:
            return summary
        nxt = await server.wait_next_run()
        if nxt is None:
            return summary
        if server.min_devices is not None:  # set from a dashboard during an earlier run
            cfg = replace(cfg, min_devices=server.min_devices)
        if nxt.kind == "new":
            c = make_coordinator(cfg, [], runs_root, wait_for_devices=True)
        else:  # resume the finished run for exactly nxt.rounds more rounds, without the early stops
            more = replace(cfg, max_rounds=server.c.checkpoint_round + nxt.rounds, target_accuracy=0.0,
                           target_loss=0.0, patience=0)
            c = make_coordinator(more, [], runs_root, resume_from=server.c.log.dir, wait_for_devices=True)
        server.attach(c)
