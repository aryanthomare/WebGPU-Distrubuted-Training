"""Virtual time for simulated runs: a waiting simulated device advances the clock instead of sleeping, so devices
finish in the order real ones would and a run's simulated duration is its time to target (async design, section 5).
Host work runs inline under virtual time (`offload`), so simulated runs are deterministic."""
import asyncio


class VirtualClockLoop(asyncio.SelectorEventLoop):
    """An event loop whose clock starts at 0 and jumps to the next timer instead of waiting for it. With nothing
    scheduled (only I/O or another thread to wait for) it blocks for real."""

    def __init__(self):
        super().__init__()
        self._now = 0.0
        real = self._selector.select

        def select(timeout=None):
            if timeout is not None and timeout > 0:
                self._now += timeout
                return real(0)
            return real(timeout)

        self._selector.select = select

    def time(self) -> float:
        return self._now


def run_virtual(coro):
    """Run `coro` on a new virtual-clock loop. Returns (its result, virtual seconds it took)."""
    loop = VirtualClockLoop()
    try:
        start = loop.time()
        result = loop.run_until_complete(coro)
        return result, loop.time() - start
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()


async def offload(executor, fn, *args):
    """fn(*args) off the event loop (on `executor`, None = the default pool), or inline under virtual time."""
    loop = asyncio.get_running_loop()
    if isinstance(loop, VirtualClockLoop):
        return fn(*args)
    return await loop.run_in_executor(executor, fn, *args)
