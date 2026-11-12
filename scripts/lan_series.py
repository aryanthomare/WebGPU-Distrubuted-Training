"""A series of LAN runs on one host: devices connect once and stay connected from run to run (as with New run).
Each run trains for a fixed time (then stops after its round), so the modes are compared at equal wall-clock time.

python -m scripts.lan_series configs/nanogpt-baby-lan.toml --variants sync async:3 async:4 --repeat 2 --seconds 180

A variant is `sync`, `async` (the config's buffer) or `async:K` (buffer K). Runs go variant by variant, repeated, so
slow drift (heat, Wi-Fi) is spread over all of them. Results: a table printed at the end and written next to the runs.
"""
import argparse
import asyncio
import json
import socket
import ssl
import statistics as st
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from aiohttp import web

from host.coordinator.async_engine import make_coordinator
from host.coordinator.cert import ensure_cert
from host.coordinator.server import Server
from host.experiments.config import RunConfig, load_config
from host.serve import lan_ip

AT = (30, 60, 90, 120, 150, 180)  # seconds of training at which the test loss is read
LOSSES = (2.2, 2.0, 1.9, 1.8, 1.7, 1.6, 1.5)  # time to reach each


def variants(base: RunConfig, specs: list[str], devices: int) -> list[RunConfig]:
    out = []
    for spec in specs:
        mode, _, k = spec.partition(":")
        name = f"{base.name}-{mode}" + (f"-b{k}" if k else "")
        out.append(replace(base, name=name, mode=mode, buffer=int(k) if k else base.buffer, min_devices=devices,
                           target_loss=0.0, target_accuracy=0.0, patience=0, max_rounds=100_000))
    return out


def metrics(ev: list[dict], at=AT, losses=LOSSES) -> dict:
    """What a run did, from its events: training time (first round/job to the end), test loss at fixed times, time to
    each loss, samples trained, and the network and async counters."""
    of = lambda k: [e for e in ev if e["event"] == k]  # noqa: E731
    start = next(e["t"] for e in ev if e["event"] in ("round_start", "job_start"))
    evals = [(e["t"] - start, e["loss"]) for e in of("eval")]
    sent = of("sent")
    probes = [e for e in sent if e["what"] == "probe"]
    jobs = {e["job"]: e["t"] for e in of("job_start")}
    waits = [e["t"] - jobs[e["job"]] for e in of("probe") if e.get("job") in jobs]
    v = of("verify")
    trained = of("run_end")[-1]["t"] - start
    return {
        "seconds": round(trained, 1),
        "updates": of("run_end")[-1]["round"],
        "loss_at": {t: next((l for s, l in reversed(evals) if s <= t), None) if t <= trained else None for t in at},
        "time_to": {x: next((round(s, 1) for s, l in evals if l <= x), None) for x in losses},
        "final_loss": of("run_end")[-1].get("loss"),
        "samples": sum(e["samples_trained"] for e in of("result")),
        "probe_wait": round(st.median(waits), 2) if waits else round(st.median(e["seconds"] for e in of("probe")), 2),
        "down_mb": round(sum(e.get("wire_bytes", e["bytes"]) for e in sent) / 1e6, 1),
        "up_mb": round(sum(e["bytes"] for e in of("uploaded")) / 1e6, 1),
        "prefetched": (sum(1 for e in probes if e.get("prefetched")), len(probes)),
        "cached": sum(1 for e in probes if e.get("cached")),
        "staleness": dict(sorted(Counter(j["staleness"] for a in of("apply") for j in a["jobs"]).items())),
        "verify": (sum(e["ok"] for e in v), len(v)),
        "drops": len(of("dropped")),
        "devices": sorted(e["name"] for e in of("joined")),
    }


def table(rows: list[tuple[str, dict]]) -> str:
    f = lambda x: "-" if x is None else f"{x:.3f}" if isinstance(x, float) else str(x)  # noqa: E731
    head = ["run", "s", "updates", *(f"loss@{t}s" for t in AT), *(f"t(<={x})" for x in LOSSES), "final", "samples",
            "probe wait s", "down MB", "up MB", "prefetched", "cached", "staleness", "verify ok", "drops"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, m in rows:
        cells = [name, f(m["seconds"]), f(m["updates"]), *(f(m["loss_at"][t]) for t in AT),
                 *(f(m["time_to"][x]) for x in LOSSES), f(m["final_loss"]), f(m["samples"]), f(m["probe_wait"]),
                 f(m["down_mb"]), f(m["up_mb"]), "{}/{}".format(*m["prefetched"]), f(m["cached"]),
                 json.dumps(m["staleness"]) if m["staleness"] else "-", "{}/{}".format(*m["verify"]), f(m["drops"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


async def series(runs: list[RunConfig], seconds: float, runs_root: Path, cert_dir: Path) -> list[tuple[str, dict]]:
    host = socket.gethostname()
    cert, key = ensure_cert(cert_dir, sorted({"localhost", host, f"{host}.local"}), sorted({"127.0.0.1", lan_ip()}))
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.load_cert_chain(cert, key)
    c = make_coordinator(runs[0], [], runs_root, wait_for_devices=True)
    server = Server(c)
    runner = web.AppRunner(server.app)
    await runner.setup()
    rows = []
    try:
        await web.TCPSite(runner, "0.0.0.0", runs[0].port, ssl_context=ctx).start()
        server.join_url = f"https://{lan_ip()}:{runs[0].port}/"
        print(f"join: {server.join_url}\ndashboard: {server.join_url}dashboard", flush=True)
        for i, cfg in enumerate(runs):
            if i:
                c = make_coordinator(cfg, [], runs_root, wait_for_devices=True)
                server.attach(c)  # the connected devices join the new run
            print(f"\nrun {i + 1}/{len(runs)}: {cfg.name} (waiting for {cfg.min_devices} devices)", flush=True)
            started = asyncio.Event()

            def on(e, c=c, started=started):
                if e["event"] in ("round_start", "job_start"):
                    started.set()
                elif e["event"] == "eval":
                    print(f"  {time.strftime('%H:%M:%S')}  {'version' if c.cfg.mode == 'async' else 'round'} "
                          f"{e['round']:>4}  loss {e['loss']:.4f}", flush=True)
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
                s = await server.run_task
            except asyncio.CancelledError:
                if asyncio.current_task().cancelling():
                    raise
                print("  abandoned (force stop from the dashboard)", flush=True)
                continue
            finally:
                stopper.cancel()
            ev = [json.loads(line) for line in (s.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            m = metrics(ev)
            rows.append((s.run_dir.name, m))
            print(f"  done: {m['seconds']} s, {m['updates']} updates, final loss {m['final_loss']:.4f}", flush=True)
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
    rows = asyncio.run(series(runs, args.seconds, Path(args.runs), Path(args.cert_dir)))
    out = Path(args.runs) / f"series-{time.strftime('%Y%m%d-%H%M%S')}.md"
    out.write_text(f"{args.config} {' '.join(args.variants)} x{args.repeat}, {args.seconds:.0f} s each, "
                   f"{args.devices} devices\n\n{table(rows)}\n", encoding="utf-8")
    print(f"\n{table(rows)}\n\nwritten to {out}")


if __name__ == "__main__":
    main()
