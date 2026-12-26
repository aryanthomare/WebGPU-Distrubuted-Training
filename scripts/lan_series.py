"""A series of LAN runs on one host: devices connect once and stay connected from run to run (as with New run).
Each run trains for a fixed time (then stops after its round), so the modes are compared at equal wall-clock time.

python -m scripts.lan_series configs/nanogpt-baby-lan.toml --variants sync async:3 \
    "sync,strategy=fedopt,server_optimizer=nesterov,target_seconds=15" --repeat 2 --seconds 480

A variant is `sync`, `async` (the config's buffer) or `async:K` (buffer K), then optionally `,key=value` overrides of
any config setting (checked like a config file before any run starts). Runs go variant by variant, repeated, so
slow drift (heat, Wi-Fi) is spread over all of them. The loss read is the validation loss when the config has a
validation set, the test loss otherwise. A run that fails is a failed row; the series goes on. Results: a table
printed at the end and written next to the runs.
"""
import argparse
import asyncio
import json
import socket
import ssl
import statistics as st
import time
from collections import Counter
from collections.abc import Awaitable
from dataclasses import replace
from pathlib import Path

from aiohttp import web

from host.coordinator.async_engine import make_coordinator
from host.coordinator.cert import ensure_cert
from host.coordinator.server import Server
from host.experiments.config import SIMULATED_ONLY, RunConfig, load_config, with_overrides
from host.serve import lan_ip

AT = (30, 60, 90, 120, 150, 180)  # seconds of training at which the loss is read (main: every 30 s of the run)
LOSSES = (1.60, 1.50, 1.47, 1.45, 1.44)  # time to reach each
SERIES_FIXED = {"mode", "buffer", "name", "min_devices", "target_loss", "target_accuracy", "patience", "max_rounds",
                "port"}  # port: the server binds the first run's, once


def variants(base: RunConfig, specs: list[str], devices: int) -> list[tuple[str, RunConfig]]:
    """(spec, config) per spec `mode[:buffer][,key=value...]`; every run is fixed-time (no target, no patience)."""
    out = []
    for spec in specs:
        head, *pairs = spec.split(",")
        mode, _, k = head.partition(":")
        keys = [pair.partition("=")[0] for pair in pairs]
        if fixed := [key for key in keys if key in SERIES_FIXED]:
            raise ValueError(f"variant {spec!r}: {', '.join(fixed)} is set by the series, not by a variant")
        name = f"{base.name}-{mode}" + (f"-b{k}" if k else "") + \
            "".join(f"-{key}-{value}" for key, _, value in (pair.partition("=") for pair in pairs))
        cfg = replace(base, name=name, mode=mode, buffer=int(k) if k else base.buffer, min_devices=devices,
                      target_loss=0.0, target_accuracy=0.0, patience=0, max_rounds=100_000)
        cfg = with_overrides(cfg, pairs)  # checked like a config file, before any run starts
        if cfg.mode == "streaming":
            raise ValueError(f"variant {spec!r}: {SIMULATED_ONLY}")
        if cfg.lr_schedule == "cosine":
            raise ValueError(f"variant {spec!r}: lr_schedule cosine decays over max_rounds, which the series sets to "
                             f"{cfg.max_rounds}, so it would stay at the peak lr")
        out.append((spec, cfg))
    return out


def metrics(ev: list[dict], at=AT, losses=LOSSES) -> dict:
    """What a run did, from its events: training time (first round/job to the end), loss (validation if the run has a
    validation set, else test) at fixed times, time to each loss, the best round, samples trained, and the network
    and async counters."""
    of = lambda k: [e for e in ev if e["event"] == k]  # noqa: E731
    start = next(e["t"] for e in ev if e["event"] in ("round_start", "job_start"))
    kind = "validation" if any("val_loss" in e for e in of("eval")) else "test"
    key = "val_loss" if kind == "validation" else "loss"
    evals = [(e["t"] - start, e[key]) for e in of("eval")]
    best = of("best")[-1] if of("best") else None
    sent = of("sent")
    probes = [e for e in sent if e["what"] == "probe"]
    jobs = {e["job"]: e["t"] for e in of("job_start")}
    waits = [e["t"] - jobs[e["job"]] for e in of("probe") if e.get("job") in jobs]
    v = of("verify")
    trained = of("run_end")[-1]["t"] - start
    return {
        "seconds": round(trained, 1),
        "loss_kind": kind,
        "best": {"round": best["round"], "loss": best[key], "test": best["loss"]} if best else None,
        "updates": of("run_end")[-1]["round"],
        "loss_at": {t: next((l for s, l in reversed(evals) if s <= t), None) if t <= trained else None for t in at},
        "time_to": {x: next((round(s, 1) for s, l in evals if l <= x), None) for x in losses},
        "final_loss": of("run_end")[-1].get("loss"),
        "samples": sum(e["samples_trained"] for e in of("result")),
        "probe_wait": round(st.median(waits), 2) if waits else round(st.median(e["seconds"] for e in of("probe")), 2),
        "down_mb": round(sum(e.get("wire_bytes", e["bytes"]) for e in sent) / 1e6, 1),
        "up_mb": round(sum(e.get("wire_bytes", e["bytes"]) for e in of("uploaded")) / 1e6, 1),
        "prefetched": (sum(1 for e in probes if e.get("prefetched")), len(probes)),
        "cached": sum(1 for e in probes if e.get("cached")),
        "staleness": dict(sorted(Counter(j["staleness"] for a in of("apply") for j in a["jobs"]).items())),
        "verify": (sum(e["ok"] for e in v), len(v)),
        "drops": len(of("dropped")),
        "devices": sorted(e["name"] for e in of("joined")),
    }


def table(rows: list[tuple[str, str, dict]], at=AT, losses=LOSSES) -> str:
    """Rows are (variant, run folder, metrics or {"failed": message})."""
    f = lambda x: "-" if x is None else f"{x:.3f}" if isinstance(x, float) else str(x)  # noqa: E731
    kind = next(({"validation": "val", "test": "test"}[m["loss_kind"]] for *_, m in rows if "failed" not in m), "")
    head = ["variant", "run", "s", "updates", *(f"{kind} loss@{t}s".strip() for t in at),
            *(f"t(<={x})" for x in losses), "best", "best loss", "test at best", "final test", "samples",
            "probe wait s", "down MB", "up MB", "prefetched", "cached", "staleness", "verify ok", "drops"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for label, run, m in rows:
        if "failed" in m:
            cells = [label, run, f"failed: {m['failed']}", *["-"] * (len(head) - 3)]
        else:
            b = m["best"] or {}
            cells = [label, run, f(m["seconds"]), f(m["updates"]), *(f(m["loss_at"][t]) for t in at),
                     *(f(m["time_to"][x]) for x in losses), f(b.get("round")), f(b.get("loss")), f(b.get("test")),
                     f(m["final_loss"]), f(m["samples"]), f(m["probe_wait"]), f(m["down_mb"]), f(m["up_mb"]),
                     "{}/{}".format(*m["prefetched"]), f(m["cached"]),
                     json.dumps(m["staleness"]) if m["staleness"] else "-", "{}/{}".format(*m["verify"]), f(m["drops"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


async def run_row(label: str, run_dir: Path, run: Awaitable, at) -> tuple | None:
    """The table row of one run: its metrics, a failed row if it raised, None if the dashboard force-stopped it."""
    try:
        await run
    except asyncio.CancelledError:
        if asyncio.current_task().cancelling():
            raise
        print("  abandoned (force stop from the dashboard)", flush=True)
        return None
    except Exception as e:  # e.g. a diverged loss: the next run still happens
        print(f"  failed: {e}", flush=True)
        return label, run_dir.name, {"failed": str(e)}
    ev = [json.loads(line) for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    m = metrics(ev, at)
    print(f"  done: {m['seconds']} s, {m['updates']} updates, final test loss {m['final_loss']:.4f}", flush=True)
    return label, run_dir.name, m


async def series(runs: list[tuple[str, RunConfig]], seconds: float, runs_root: Path, cert_dir: Path,
                 at=AT) -> list[tuple[str, str, dict]]:
    host = socket.gethostname()
    cert, key = ensure_cert(cert_dir, sorted({"localhost", host, f"{host}.local"}), sorted({"127.0.0.1", lan_ip()}))
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.load_cert_chain(cert, key)
    c = make_coordinator(runs[0][1], [], runs_root, wait_for_devices=True)
    server = Server(c)
    runner = web.AppRunner(server.app)
    await runner.setup()
    rows = []
    try:
        await web.TCPSite(runner, "0.0.0.0", runs[0][1].port, ssl_context=ctx).start()
        server.join_url = f"https://{lan_ip()}:{runs[0][1].port}/"
        print(f"join: {server.join_url}\ndashboard: {server.join_url}dashboard", flush=True)
        for i, (label, cfg) in enumerate(runs):
            if i:
                c = make_coordinator(cfg, [], runs_root, wait_for_devices=True)
                server.attach(c)  # the connected devices join the new run
            print(f"\nrun {i + 1}/{len(runs)}: {label} ({cfg.name}, waiting for {cfg.min_devices} devices)",
                  flush=True)
            started = asyncio.Event()

            def on(e, c=c, started=started):
                if e["event"] in ("round_start", "job_start"):
                    started.set()
                elif e["event"] == "eval":
                    loss = f"val {e['val_loss']:.4f}  test {e['loss']:.4f}" if "val_loss" in e else \
                        f"loss {e['loss']:.4f}"
                    print(f"  {time.strftime('%H:%M:%S')}  {'version' if c.cfg.mode == 'async' else 'round'} "
                          f"{e['round']:>4}  {loss}", flush=True)
                elif e["event"] in ("joined", "left", "dropped"):
                    print(f"  {e['event']}: {e.get('name') or e.get('device')}", flush=True)

            c.log.listeners.append(on)

            async def stop_later(c=c, started=started):
                await started.wait()
                await asyncio.sleep(seconds)
                c.stop()  # finishes the round (async: jobs in flight), then ends

            stopper = asyncio.create_task(stop_later())
            server.run_task = asyncio.create_task(c.run_async())
            try:
                row = await run_row(label, c.log.dir, server.run_task, at)
            finally:
                stopper.cancel()
            if row:
                rows.append(row)
    finally:
        await server.shutdown()
        await runner.cleanup()
    return rows


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m scripts.lan_series", description=__doc__.splitlines()[0])
    p.add_argument("config", type=Path)
    p.add_argument("--variants", nargs="+", default=["sync", "async"])
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--seconds", type=float, default=180)
    p.add_argument("--devices", type=int, default=3, help="devices needed for each run to start")
    p.add_argument("--runs", default="runs")
    p.add_argument("--cert-dir", default="certs")
    args = p.parse_args(argv)
    runs = variants(load_config(args.config), args.variants, args.devices) * args.repeat
    at = tuple(range(30, int(args.seconds) + 1, 30))
    rows = asyncio.run(series(runs, args.seconds, Path(args.runs), Path(args.cert_dir), at))
    out = Path(args.runs) / f"series-{time.strftime('%Y%m%d-%H%M%S')}.md"
    out.write_text(f"{args.config} {' '.join(args.variants)} x{args.repeat}, {args.seconds:.0f} s each, "
                   f"{args.devices} devices\n\n{table(rows, at)}\n", encoding="utf-8")
    print(f"\n{table(rows, at)}\n\nwritten to {out}")


if __name__ == "__main__":
    main()
