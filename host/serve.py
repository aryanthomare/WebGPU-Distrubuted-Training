"""python -m host.serve CONFIG: host a training run for browsers on the LAN (HTTPS + WebSocket, spec/protocol.md).
Open the printed join URL in Chrome on each device; the run starts once min_devices have joined.
Ctrl+C stops after the current round (final checkpoint written); a second Ctrl+C forces it."""
import argparse
import asyncio
import signal
import socket
import ssl
import sys
from dataclasses import replace
from pathlib import Path

import segno
from aiohttp import web

from host.coordinator.cert import ensure_cert
from host.coordinator.engine import Coordinator, RunSummary
from host.coordinator.server import Server
from host.experiments.config import RunConfig, load_config


def lan_ip() -> str:
    """This machine's address on the LAN (a UDP 'connect' picks the outgoing interface; no packet is sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


async def serve(cfg: RunConfig, runs_root: Path, *, port: int, cert_dir: Path, resume_from: Path | None = None,
                ready=None, on_coordinator=None, on_force_stop=None) -> RunSummary:
    """ready(url): called once the server listens (url is the localhost one). on_coordinator(c): called before the
    server starts, e.g. to add log listeners or wire Ctrl+C. on_force_stop(): what a dashboard's force stop does."""
    host = socket.gethostname()
    cert, key = ensure_cert(cert_dir, sorted({"localhost", host, f"{host}.local"}), sorted({"127.0.0.1", lan_ip()}))
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.load_cert_chain(cert, key)
    c = Coordinator(cfg, [], runs_root, resume_from=resume_from, wait_for_devices=True)
    server = Server(c, on_force_stop=on_force_stop)
    if on_coordinator:
        on_coordinator(c)
    runner = web.AppRunner(server.app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "0.0.0.0", port, ssl_context=ctx)
        await site.start()
        port = runner.addresses[0][1]
        server.join_url = f"https://{lan_ip()}:{port}/"
        if ready:
            ready(f"https://localhost:{port}/")
        return await c.run_async()
    finally:
        await server.shutdown()
        await runner.cleanup()


def _print_event(c: Coordinator, e: dict) -> None:
    kind = e["event"]
    if kind == "eval":
        print(f"round {e['round']:>4}  acc {e['accuracy']:.3f}  loss {e['loss']:.4f}  devices {len(c.active)}")
    elif kind in ("joined", "left", "refused"):
        print(f"{kind}: {e.get('name') or e.get('device')}" + (f" ({e['reason']})" if "reason" in e else ""))
    elif kind == "dropped":
        print(f"dropped from round: {e['device']} ({e['reason']}, {e['phase']})")
    elif kind == "paused":
        print(f"waiting for devices: {len(e['devices'])} active, need {c.cfg.min_devices}")
    else:
        return
    sys.stdout.flush()


async def _main(cfg: RunConfig, args) -> None:
    loop, task = asyncio.get_running_loop(), asyncio.current_task()
    state = {"hits": 0, "c": None}

    def graceful_stop():
        print("stopping after this round (Ctrl+C again to force)", flush=True)
        state["c"].log.event("stop_requested", source="terminal", force=False)
        state["c"].stop()

    def on_sigint(*_):  # keep it minimal: no printing here (a print can be interrupted mid-print)
        state["hits"] += 1
        if state["hits"] == 1 and state["c"] is not None:
            loop.call_soon_threadsafe(graceful_stop)
        else:
            loop.call_soon_threadsafe(task.cancel)

    def on_coordinator(c: Coordinator) -> None:
        state["c"] = c
        c.log.listeners.append(lambda e: _print_event(c, e))

    def ready(url: str) -> None:
        port = url.rsplit(":", 1)[1].rstrip("/")
        join = f"https://{lan_ip()}:{port}/"
        print(f"join:  {join}", flush=True)
        try:
            segno.make(join).terminal(compact=True)
        except UnicodeEncodeError:  # a console that can't show the block characters; the URL is above
            pass
        print(f"dashboard: {join}dashboard\nlocal: {url}", flush=True)

    def quiet_resets(lp, context):
        # asyncio's Windows transport logs a traceback when a browser resets its connection; the server already
        # handles the disconnect, so this is noise
        if not isinstance(context.get("exception"), ConnectionResetError):
            lp.default_exception_handler(context)

    loop.set_exception_handler(quiet_resets)
    signal.signal(signal.SIGINT, on_sigint)
    try:
        s = await serve(cfg, Path(args.runs), port=cfg.port, cert_dir=Path(args.cert_dir),
                        resume_from=Path(args.resume) if args.resume else None, ready=ready,
                        on_coordinator=on_coordinator, on_force_stop=task.cancel)
    except asyncio.CancelledError:
        print("forced stop (no final checkpoint)", flush=True)
        return
    print(f"done: {s.rounds} rounds, accuracy {s.accuracy:.3f}, loss {s.loss:.4f}, stopped by {s.stopped_by}\n"
          f"run folder: {s.run_dir}", flush=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m host.serve", description=__doc__.splitlines()[0])
    p.add_argument("config", type=Path)
    p.add_argument("--port", type=int, help="override the config's [server] port (0 = any free port)")
    p.add_argument("--max-rounds", type=int, help="override the config's max_rounds")
    p.add_argument("--runs", default="runs", help="folder for run logs (default: runs)")
    p.add_argument("--resume", help="continue this run folder from its latest checkpoint")
    p.add_argument("--cert-dir", default="certs", help="where the self-signed certificate is kept (default: certs)")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    if args.port is not None:
        cfg = replace(cfg, port=args.port)
    if args.max_rounds is not None:
        cfg = replace(cfg, max_rounds=args.max_rounds)
    asyncio.run(_main(cfg, args))


if __name__ == "__main__":
    main()
