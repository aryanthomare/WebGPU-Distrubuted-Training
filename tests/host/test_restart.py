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
