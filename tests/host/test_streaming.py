"""Streaming DiLoCo, stage 1 (docs/superpowers/specs/2026-11-17-streaming-diloco-design.md): config, groups,
simulated devices, the engine."""
from pathlib import Path

import pytest

from host.experiments.config import RunConfig, load_config, streaming_settings

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def _write(tmp_path, text):
    p = tmp_path / "c.toml"
    p.write_text(text, encoding="utf-8")
    return p


# ---- Task 1: config ----
def test_streaming_config(tmp_path):
    cfg = load_config(_write(tmp_path, '[rounds]\nmode = "streaming"\nfragments = 4\nmerge_alpha = 0\n'))
    assert (cfg.mode, cfg.fragments, cfg.merge_alpha) == ("streaming", 4, 0)
    assert streaming_settings(cfg) == (4, 0.0)
    assert streaming_settings(RunConfig(mode="streaming")) == (2, 0.0)  # 0: LAN, 2026-12-26 (docs/benchmarks.md)


@pytest.mark.parametrize("text, match", [
    ('[rounds]\nfragments = 2', "fragments applies to"),            # sync
    ('[rounds]\nmerge_alpha = 0.5', "merge_alpha applies to"),
    ('[rounds]\nmode = "streaming"\nfragments = 0', "fragments must be"),
    ('[rounds]\nmode = "streaming"\nfragments = 1.5', "fragments must be"),
    ('[rounds]\nmode = "streaming"\nmerge_alpha = 1', "merge_alpha must be"),
    ('[rounds]\nmode = "streaming"\nmerge_alpha = -0.1', "merge_alpha must be"),
    ('[rounds]\nmode = "streaming"\nmerge_alpha = true', "merge_alpha must be"),
    ('[rounds]\nmode = "streaming"\nverify_every = 2', "verify_every needs"),
    ('[rounds]\nmode = "streaming"\nquick_checks = true', "quick_checks needs"),
    ('[rounds]\nmode = "streaming"\nbuffer = 2', "buffer applies to"),
    ('[train]\nlr_schedule = "cosine"\n[rounds]\nmode = "streaming"', 'needs mode = "sync"'),
])
def test_streaming_config_errors(tmp_path, text, match):
    with pytest.raises(ValueError, match=match):
        load_config(_write(tmp_path, text + "\n"))


# ---- Task 2: weight groups ----
from host.coordinator.engine import build_run  # noqa: E402
from host.coordinator.groups import groups  # noqa: E402


def test_groups_of_baby_gpt():
    w = build_run(load_config(CONFIGS / "nanogpt-baby-lan.toml")).weights
    size = lambda names: sum(w[n].numel() for n in names)  # noqa: E731
    assert [size(g) for g in groups(w, 2)] == [402_048, 402_048]
    assert [size(g) for g in groups(w, 4)] == [221_568, 188_544, 180_608, 213_376]
    assert sorted(n for g in groups(w, 4) for n in g) == sorted(w)  # each tensor in exactly one group
    assert groups(w, 4) == groups(w, 4) and groups(w, 1) == [list(w)]
    with pytest.raises(ValueError, match="28"):
        groups(w, 28)
    with pytest.raises(ValueError, match="0"):
        groups(w, 0)


# ---- Task 3: simulated devices: streaming jobs and merges ----
import asyncio  # noqa: E402

import torch  # noqa: E402

from host.coordinator.sim import SimDevice  # noqa: E402
from host.coordinator.simclock import run_virtual  # noqa: E402
from host.interp import run_chunk  # noqa: E402
from host.models import MODELS  # noqa: E402
from host.models.gpt import gpt, lm_loss  # noqa: E402
from host.models.shakespeare import windows  # noqa: E402
from host.transfer import sim_change  # noqa: E402
from test_gpt_run import BLOCK, TEXT  # noqa: E402

GPT = RunConfig(name="s", model="gpt-test", batch_size=4, lr=3e-3, optimizer="adamw", beta1=0.9, beta2=0.99,
                weight_decay=0.1, test_fraction=0.2)
H = {"lr": 3e-3}
PER = 1e-3  # seconds per sample: a step (batch 4) is 4 ms


@pytest.fixture
def tiny(monkeypatch):
    """Graph, params + consts, and data of a small AdamW GPT (model "gpt-test", no download)."""
    x, y, chars = windows(TEXT, BLOCK)
    model_fn = lambda seed: gpt(seed, vocab=len(chars), block=BLOCK, layers=2, heads=2, width=32)  # noqa: E731
    monkeypatch.setitem(MODELS, "gpt-test", (model_fn, lm_loss, lambda: (x, y)))
    s = build_run(GPT)
    return s


def _rows(s, start, n):
    return {"x": s.x[start:start + n], "y": s.y[start:start + n]}


def _m3(s, weights, batch, state):
    """M3 continuing `state`: params out."""
    return run_chunk(s.ir, {**weights, **s.consts}, batch, H, state=state)


def test_two_streaming_jobs_equal_one_long_run(tiny):
    s, b, names = tiny, GPT.batch_size, list(tiny.weights)
    d = SimDevice("a", 0.05, PER, wait=True)

    async def go():
        await d.probe(1, s.ir, {**s.weights, **s.consts}, _rows(s, 0, b), H)
        return await d.stream(1, _rows(s, b, 3 * b), H, names), await d.stream(2, _rows(s, 4 * b, 3 * b), H, names)

    (r1, r2), _ = run_virtual(go())
    state = {}
    w, _ = _m3(s, s.weights, _rows(s, 0, b), state)
    w, losses = _m3(s, w, _rows(s, b, 6 * b), state)
    assert all(torch.equal(r2.weights[k], w[k]) for k in w) and r1.losses + r2.losses == losses
    assert (r1.samples, r2.samples) == (4 * b, 3 * b) and r1.change is None and r1.merges == [] == r2.merges
    assert r1.seconds == pytest.approx(0.05 + PER * 3 * b) and r2.seconds == pytest.approx(PER * 3 * b)


def _after_one_job(s, d, group, change=False):
    """Probe + a one-step first job on the device; returns (its result, M3's weights and state after the same)."""
    b = GPT.batch_size

    async def go():
        await d.probe(1, s.ir, {**s.weights, **s.consts}, _rows(s, 0, b), H)
        return await d.stream(1, _rows(s, b, b), H, group, change=change)

    r1, _ = run_virtual(go())
    state = {}
    w, _ = _m3(s, s.weights, _rows(s, 0, b), state)
    w, _ = _m3(s, w, _rows(s, b, b), state)
    return r1, w, state


def test_merge_blends_only_its_group(tiny):
    s, b = tiny, GPT.batch_size
    g0 = list(s.weights)[:3]
    d = SimDevice("a", 0.05, PER, wait=True)
    _, w, state = _after_one_job(s, d, list(s.weights))
    glob = {k: torch.full_like(s.weights[k], 0.01) for k in g0}

    async def go():
        d.merge(5, glob, 0.5)
        return await d.stream(2, _rows(s, 2 * b, b), H, list(s.weights))

    r2, _ = run_virtual(go())
    blended = {k: (0.5 * w[k] + 0.5 * glob[k]) if k in g0 else w[k] for k in w}
    want, _ = _m3(s, blended, _rows(s, 2 * b, b), state)  # the optimizer state carried on untouched
    assert all(torch.equal(r2.weights[k], want[k]) for k in want)
    assert [(m["round"], m["step"]) for m in r2.merges] == [(5, 0)]


def test_merge_arrives_mid_job(tiny):
    s, b = tiny, GPT.batch_size
    d = SimDevice("a", 0.05, PER, wait=True, merge_delay_s=2.5 * PER * b)
    _after_one_job(s, d, list(s.weights))

    async def go():
        d.merge(5, {k: s.weights[k] for k in list(s.weights)[:2]}, 0.5)
        return await d.stream(2, _rows(s, 2 * b, 6 * b), H, list(s.weights))

    r2, _ = run_virtual(go())
    assert [(m["round"], m["step"]) for m in r2.merges] == [(5, 3)]


def test_change_covers_the_group_since_its_reference(tiny):
    s, b = tiny, GPT.batch_size
    g = list(s.weights)[1:4]
    d = SimDevice("a", 0.05, PER, wait=True)
    r1, w, state = _after_one_job(s, d, g, change=True)
    start = {k: s.weights[k] for k in g}
    assert set(r1.change) == set(g) == set(r1.weights)
    want = sim_change({k: w[k] for k in g}, start)
    assert all(torch.equal(r1.change[k], want[k]) and torch.equal(r1.weights[k], start[k] + want[k]) for k in g)
    glob = {k: s.weights[k] + 0.01 for k in g}

    async def go():
        d.merge(5, glob, 0.5)
        return await d.stream(2, _rows(s, 2 * b, b), H, g, change=True)

    r2, _ = run_virtual(go())
    w2, _ = _m3(s, {k: (0.5 * w[k] + 0.5 * glob[k]) if k in g else w[k] for k in w}, _rows(s, 2 * b, b), state)
    want = sim_change({k: w2[k] for k in g}, glob)  # relative to the merged values, the device's new reference
    assert all(torch.equal(r2.change[k], want[k]) for k in g)


def test_first_job_holds_merges(tiny):
    s, b = tiny, GPT.batch_size
    d = SimDevice("a", 0.05, PER, wait=True)
    names = list(s.weights)

    async def go():
        await d.probe(1, s.ir, {**s.weights, **s.consts}, _rows(s, 0, b), H)
        job = asyncio.ensure_future(d.stream(1, _rows(s, b, 6 * b), H, names))
        await asyncio.sleep(0.05 + 2 * PER * b)  # two steps into the first job
        d.merge(5, {names[0]: s.weights[names[0]]}, 0.5)
        r1 = await job
        return r1, await d.stream(2, _rows(s, 7 * b, 2 * b), H, names)

    (r1, r2), _ = run_virtual(go())
    assert r1.merges == [] and [(m["round"], m["step"]) for m in r2.merges] == [(5, 0)]


def test_merge_survives_a_cut_off_job(tiny):                          # Review Focus 1
    s, b = tiny, GPT.batch_size
    d = SimDevice("a", 0.05, PER, wait=True, merge_delay_s=5 * PER * b)
    _after_one_job(s, d, list(s.weights))
    names = list(s.weights)

    async def go():
        d.merge(5, {names[0]: s.weights[names[0]]}, 0.5)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(d.stream(2, _rows(s, 2 * b, 10 * b), H, names), 2.5 * PER * b)
        return await d.stream(3, _rows(s, 12 * b, 10 * b), H, names)

    r3, _ = run_virtual(go())
    assert [m["round"] for m in r3.merges] == [5] and r3.merges[0]["step"] > 0


# ---- Task 4: the streaming engine ----
import json  # noqa: E402
from dataclasses import replace  # noqa: E402

from host.coordinator.async_engine import make_coordinator  # noqa: E402
from host.experiments.runlog import RunLog  # noqa: E402

S = RunConfig(name="st", mode="streaming", target_seconds=0.3, max_rounds=6, checkpoint_every=2, min_devices=2,
              verify_steps=4)


class Rec(SimDevice):
    """A simulated device that keeps each streaming result by round."""

    @property
    def out(self):
        return self.__dict__.setdefault("_out", {})

    async def stream(self, rnd, *a, **kw):
        self.out[rnd] = t = await super().stream(rnd, *a, **kw)
        return t


def sdev(name, per=1e-3, cls=SimDevice, **kw):
    return cls(name, 0.05, per, wait=True, **kw)


def srun(cfg, devices, path, watch=None, **kw):
    """Run on the virtual clock. watch(c, event, now) sees each event as it is logged. Returns (c, summary, events)."""
    c = make_coordinator(cfg, devices, path, **kw)
    for d in devices:
        if hasattr(d, "coordinator"):
            d.coordinator = c
    if watch:
        import asyncio as _a
        c.log.listeners.append(lambda e: watch(c, e, _a.get_running_loop().time()))
    summary, _ = run_virtual(c.run_async())
    ev = [json.loads(line) for line in (summary.run_dir / "events.jsonl").read_text().splitlines()]
    return c, summary, ev


def of(ev, kind):
    return [e for e in ev if e["event"] == kind]


def snapshots(store):
    """A watch() that keeps the global weights after each round's averaging (its eval event)."""
    def watch(c, e, now):
        if e["event"] == "eval":
            store[e["round"]] = dict(c.weights)
    return watch


def test_make_coordinator_picks_streaming(tmp_path):
    from host.coordinator.streaming_engine import StreamingCoordinator
    c = make_coordinator(S, [], tmp_path)
    assert type(c) is StreamingCoordinator
    c.log.close()


def test_round_changes_only_its_group(tmp_path):
    w = {}
    c, s, ev = srun(S, [sdev("a"), sdev("b", 3e-3)], tmp_path, watch=snapshots(w))
    w[0] = dict(build_run(S).weights)
    g = groups(w[0], 2)
    assert s.rounds == 6 and sorted(w) == list(range(7))
    for r in range(1, 7):
        assert all(torch.equal(w[r][k], w[r - 1][k]) for k in g[(r + 1) % 2])  # the other group
        assert any(not torch.equal(w[r][k], w[r - 1][k]) for k in g[r % 2])
    assert all(e["group"] == e["round"] % 2 for e in of(ev, "result"))


def test_one_device_f1_global_equals_its_upload(tmp_path):
    w, d = {}, sdev("a", cls=Rec)
    srun(replace(S, min_devices=1, fragments=1, max_rounds=4), [d], tmp_path, watch=snapshots(w))
    assert all(torch.equal(w[r][k], d.out[r].weights[k]) for r in range(1, 5) for k in w[r])


def test_average_is_weighted_by_samples(tmp_path):
    w, a, b = {}, sdev("a", cls=Rec), sdev("b", 3e-3, cls=Rec)
    srun(replace(S, fragments=1, max_rounds=2), [a, b], tmp_path, watch=snapshots(w))
    ra, rb = a.out[1], b.out[1]
    n = ra.samples + rb.samples
    for k in w[1]:
        assert torch.allclose(w[1][k], ra.weights[k] * (ra.samples / n) + rb.weights[k] * (rb.samples / n))


def _times(store):
    def watch(c, e, now):
        store.append((e["event"], e.get("device"), e.get("round"), now))
    return watch


def test_no_waiting(tmp_path):
    t = []
    devs = [sdev("a", merge_delay_s=1.0), sdev("b", 3e-3, merge_delay_s=1.0)]  # merges slower than a round
    srun(S, devs, tmp_path, watch=_times(t))
    for d in ("a", "b"):
        mine = [x for x in t if x[1] == d and x[0] in ("job", "result")]
        for prev, nxt in zip(mine, mine[1:]):
            if prev[0] == "result":
                assert nxt[0] == "job" and nxt[3] == prev[3]  # the next job starts as the last one ends


def test_jobs_follow_the_round_clock(tmp_path):
    t = []
    srun(replace(S, max_rounds=8), [sdev("a"), sdev("b", 3e-3)], tmp_path, watch=_times(t))
    t0 = next(x[3] for x in t if x[0] == "run_start")
    for d, per in (("a", 1e-3), ("b", 3e-3)):
        results = [x for x in t if x[0] == "result" and x[1] == d]
        assert len(results) >= 6
        # from the third job: the first is sized from the probe (half the time left), the second from the first's
        # rate, which counts its fixed costs per step, so it ends early (never late: a probe's compile is no help)
        for _, _, r, now in results[2:]:
            assert abs(now - (t0 + r * S.target_seconds)) <= per * S.batch_size + 1e-9


class Compiles(SimDevice):
    """A real device's first probe: its time holds the graph's download and shader compile, which jobs don't pay
    (2.9 s of the M4's 15 s round on the LAN: a fifth of a round, as here)."""
    async def probe(self, *a, **kw):
        p = await super().probe(*a, **kw)
        await asyncio.sleep(0.06)  # gpu_ms: the steps alone, as a browser reports it
        return replace(p, seconds=p.seconds + 0.06, gpu_ms=self.per_sample_s * S.batch_size * 1000)


def test_a_slow_first_probe_does_not_oversize_the_next_job(tmp_path):
    """LAN, 2026-12-25: a line through the compile-heavy probe and the first job made the M4's second job 16,073
    steps (about 96 s) in a 15 s round; it was cut off and its later parts were gone from the store."""
    t = []
    srun(replace(S, max_rounds=6), [Compiles(d, 0.0, per, wait=True) for d, per in (("a", 1e-3), ("b", 3e-3))], tmp_path, watch=_times(t))
    t0 = next(x[3] for x in t if x[0] == "run_start")
    assert not [x for x in t if x[0] == "dropped"]
    for d, per in (("a", 1e-3), ("b", 3e-3)):
        for _, _, r, now in [x for x in t if x[0] == "result" and x[1] == d][1:]:
            assert now <= t0 + r * S.target_seconds + per * S.batch_size + 1e-9, (d, r, now - t0)


def test_fedopt_steps_only_the_group(tmp_path):                         # Review Focus 4
    m = {}

    def watch(c, e, now):
        if e["event"] == "eval":
            m[e["round"]] = {k: v.clone() for k, v in c.strategy.m.items()}

    cfg = replace(S, strategy="fedopt", server_optimizer="nesterov", max_rounds=2)
    srun(cfg, [sdev("a"), sdev("b", 3e-3)], tmp_path, watch=watch)
    g1 = groups(build_run(cfg).weights, 2)[1]  # round 1 syncs group 1, round 2 group 0
    assert set(m[1]) == set(g1) and all(torch.equal(m[2][k], m[1][k]) for k in g1)


def test_stopping_rules(tmp_path):
    c, s, ev = srun(S, [sdev("a"), sdev("b", 3e-3)], tmp_path / "max")
    assert (s.stopped_by, s.rounds, ev[-1]["event"], ev[-1]["mode"]) == ("max_rounds", 6, "run_end", "streaming")
    evals = {e["round"]: e["loss"] for e in of(ev, "eval")}
    assert s.best_round == min(evals, key=evals.get) and RunLog.read_best(s.run_dir)[0] == s.best_round
    c, s, ev = srun(replace(S, target_loss=10.0), [sdev("a"), sdev("b", 3e-3)], tmp_path / "target")
    assert (s.stopped_by, s.rounds) == ("target_loss", 1)


def test_join_check_only(tmp_path):
    c, s, ev = srun(S, [sdev("a"), sdev("b", 3e-3)], tmp_path)
    first = {}
    for e in of(ev, "result"):
        first.setdefault(e["device"], e["round"])
    v = of(ev, "verify")
    assert sorted((e["device"], e["round"], e["level"]) for e in v) == [("a", first["a"], "join"), ("b", first["b"], "join")]
    assert all(e["ok"] for e in v)


# ---- Task 5: cut-off, drops, joins, the end, resume, float16, repeatability ----
from host.experiments.runlog import load_samples  # noqa: E402
from host.transfer import start_weights  # noqa: E402


class Stalls(SimDevice):
    """Sleeps `stall` simulated seconds before training its job for round `at`."""
    at: int = 0
    stall: float = 0.0
    coordinator: object = None

    async def stream(self, rnd, *a, **kw):
        if rnd == self.at:
            await asyncio.sleep(self.stall)
        return await super().stream(rnd, *a, **kw)


def stalls(name, at, stall, per=1e-3):
    d = Stalls(name, 0.05, per, wait=True)
    d.at, d.stall = at, stall
    return d


def test_cut_off_device_keeps_training(tmp_path):
    T = S.target_seconds
    c, s, ev = srun(S, [sdev("a"), stalls("b", 3, 10 * T, 3e-3)], tmp_path)
    assert [(e["round"], e["device"], e["reason"], e["phase"]) for e in of(ev, "dropped")] == [(3, "b", "deadline", "train")]
    assert 3 in {e["round"] for e in of(ev, "eval")}
    assert {e["round"] for e in of(ev, "result") if e["device"] == "b"} & set(range(4, 7))


def test_late_device_skips_a_round(tmp_path):                           # Review Focus 2
    T, t = S.target_seconds, []
    srun(replace(S, max_rounds=8), [sdev("a"), stalls("b", 3, 1.6 * T, 3e-3)], tmp_path, watch=_times(t))
    t0 = next(x[3] for x in t if x[0] == "run_start")
    b = [(r, now) for kind, d, r, now in t if kind == "result" and d == "b"]
    i = [r for r, _ in b].index(3)
    (r3, end3), (r_next, end_next) = b[i], b[i + 1]
    assert end3 - (t0 + 3 * T) > T / 2 and r_next == 6  # 4 and 5 end too soon after round 3's late job
    assert abs(end_next - (t0 + r_next * T)) <= 3e-3 * S.batch_size + 1e-9


def test_drop_and_no_devices(tmp_path):
    drops = lambda: sdev("b", 3e-3, drop_rounds={2}, drop_phase="train")  # noqa: E731
    c, s, ev = srun(S, [sdev("a"), drops()], tmp_path / "two")
    assert [(e["round"], e["device"], e["reason"]) for e in of(ev, "dropped")] == [(2, "b", "dropped")]
    assert s.stopped_by == "no_devices" and s.rounds <= 2  # the next round to close after the drop
    c, s, ev = srun(replace(S, min_devices=1), [sdev("a"), drops()], tmp_path / "one")
    assert s.stopped_by == "max_rounds" and not [e for e in of(ev, "result") if e["device"] == "b" and e["round"] > 2]


class Joins(SimDevice):
    """Brings `newcomer` into the run when it starts its job for round 2."""
    newcomer: object = None
    coordinator: object = None
    join_after: float = 0.0  # simulated seconds into that job

    async def stream(self, rnd, *a, **kw):
        if rnd == 2 and self.newcomer is not None:
            await asyncio.sleep(self.join_after)
            self.coordinator.join(self.newcomer)
            self.newcomer = None
        return await super().stream(rnd, *a, **kw)


def test_join_mid_run(tmp_path):
    T = S.target_seconds
    late = SimDevice("c", 0.05, 1e-3, wait=True, stalls=lambda: 1.2 * T)  # its probe spans a round's close
    a = Joins("a", 0.05, 1e-3, wait=True)
    a.newcomer = late
    c, s, ev = srun(replace(S, max_rounds=8), [a, sdev("b", 3e-3)], tmp_path)
    held = next(e["round"] for e in of(ev, "joined") if e["device"] == "c")
    assert len([e for e in of(ev, "probe") if e["device"] == "c"]) == 1
    assert [(e["level"], e["ok"]) for e in of(ev, "verify") if e["device"] == "c"] == [("join", True)]
    merged = [e for e in of(ev, "merge") if e["device"] == "c"]
    assert [e["round"] for e in merged] == list(range(held + 1, held + 1 + len(merged)))  # none missed
    first_job = min(e["round"] for e in of(ev, "result") if e["device"] == "c")
    assert merged[0]["step"] == 0 and merged[0]["round"] <= first_job  # held during its first job


def _averaged(run_dir, ev, upto):
    return sum(len(load_samples(run_dir, e)) for e in ev if e["event"] in ("probe", "job") and e["round"] <= upto
               and any(r["event"] == "result" and r["device"] == e["device"] and r["round"] == e["round"] for r in ev))


class Stops(SimDevice):
    coordinator: object = None

    async def stream(self, rnd, *a, **kw):
        if rnd == 3:
            self.coordinator.stop()
        return await super().stream(rnd, *a, **kw)


def test_end_gives_back_running_jobs_samples(tmp_path):                  # Review Focus 3
    cfg = replace(S, checkpoint_every=10)
    c, s, ev = srun(cfg, [Stops("a", 0.05, 3e-3, wait=True), sdev("b", 6e-3)], tmp_path)
    assert s.stopped_by == "stop" and of(ev, "job")[-1]["round"] > s.rounds  # jobs past the last round were running
    rnd, _, state = RunLog(tmp_path, cfg, run_dir=s.run_dir).latest_checkpoint()
    assert rnd == s.rounds
    assert len(state["pool"]["remaining"]) == len(build_run(cfg).train_idx) - _averaged(s.run_dir, ev, s.rounds)


def test_resume_continues_rounds(tmp_path):
    first = srun(replace(S, max_rounds=3, checkpoint_every=1), [sdev("a"), sdev("b", 3e-3)], tmp_path)[1]
    c, s, ev = srun(replace(S, max_rounds=6, checkpoint_every=1), [sdev("a"), sdev("b", 3e-3)], tmp_path,
                    resume_from=first.run_dir)
    after = ev[next(i for i, e in enumerate(ev) if e["event"] == "run_resumed"):]
    assert [e["round"] for e in of(after, "eval")] == [4, 5, 6]
    assert sorted(e["device"] for e in of(after, "probe")) == ["a", "b"]
    assert sorted((e["device"], e["level"]) for e in of(after, "verify")) == [("a", "join"), ("b", "join")]


class Keeps(Rec):
    """Also keeps the merges it was sent."""

    def merge(self, rnd, tensors, alpha):
        self.__dict__.setdefault("_sent", {})[rnd] = tensors
        super().merge(rnd, tensors, alpha)


def test_float16_streaming_round(tmp_path):                            # Review Focus 5
    w, a, b = {}, sdev("a", cls=Keeps), sdev("b", 3e-3, cls=Keeps)
    cfg = replace(S, weights="float16", max_rounds=3)
    srun(cfg, [a, b], tmp_path, watch=snapshots(w))
    w[0] = dict(build_run(cfg).weights)
    g = groups(w[0], 2)[1]  # round 1's group
    ra, rb = a.out[1], b.out[1]
    n = ra.samples + rb.samples
    for k in g:  # the change is added to the float32 master, not to the float16 values the devices hold
        want = w[0][k] + ra.change[k] * (ra.samples / n) + rb.change[k] * (rb.samples / n)
        assert torch.allclose(w[1][k], want, atol=1e-7)
    sent = start_weights({k: w[1][k] for k in g})
    assert all(torch.equal(dev._sent[1][k], sent[k]) for dev in (a, b) for k in g)


class CutAfterTraining(Rec):
    """Trains its job for round `at`, applying the merges that arrived, but never answers: the host cuts it off."""
    at: int = 0

    async def stream(self, rnd, *a, **kw):
        t = await super().stream(rnd, *a, **kw)
        if rnd == self.at:
            del self.out[rnd]
            await asyncio.sleep(1e6)
        return t


def _own_average(w, devs, r, group):
    """The average of what the devices themselves held after job r, for the devices that answered it."""
    got = [d.out[r] for d in devs if r in d.out]
    n = sum(t.samples for t in got)
    return {k: sum(t.weights[k] * (t.samples / n) for t in got) for k in group}


@pytest.mark.parametrize("fragments", [1, 2])
@pytest.mark.parametrize("case", ["late round", "slow merge", "cut off"])
def test_float16_round_averages_the_devices_weights(tmp_path, case, fragments):
    """A change is measured from the values the device was last sent. When it uploads before it has the merge of the
    group's previous round, adding its change to the newest master would count its earlier movement twice."""
    a, b, w = sdev("a", cls=Rec), sdev("b", 3e-3, cls=Rec), {}
    if case == "late round":  # b answers round 2 late, so a's next uploads come before it closes
        b = type("Late", (Stalls, Rec), {})("b", 0.05, 3e-3, wait=True)
        b.at, b.stall = 2, 1.2
    elif case == "slow merge":
        a, b = sdev("a", cls=Rec, merge_delay_s=0.7), sdev("b", 3e-3, cls=Rec, merge_delay_s=0.7)
    else:
        b = sdev("b", 3e-3, cls=CutAfterTraining)
        b.at = 4
    cfg = replace(S, weights="float16", fragments=fragments, max_rounds=8, deadline_factor=4 if case == "cut off" else 8)
    _, s, ev = srun(cfg, [a, b], tmp_path, watch=snapshots(w))
    assert s.rounds == 8 and len(of(ev, "dropped")) == (case == "cut off")
    g = groups(w[1], fragments)
    for r in range(1, 9):
        if any(r in d.out for d in (a, b)):
            want = _own_average(w, (a, b), r, g[r % fragments])
            for k in want:  # the devices hold float16 values, the master float32: hence the tolerance
                assert torch.allclose(w[r][k], want[k], rtol=0, atol=5e-4), (r, k, (w[r][k] - want[k]).abs().max())


# ---- evaluation in the background ----
from host.coordinator.evaluate import evaluate  # noqa: E402
from host.encoding import decode_tensor_set  # noqa: E402


@pytest.fixture
def slow_eval(monkeypatch):
    """Every evaluation after the first takes 1 simulated second: over three 0.3 s rounds. Returns the settings."""
    from host.coordinator.streaming_engine import StreamingCoordinator
    real, at = StreamingCoordinator._evaluate, {"seconds": 1.0, "running": 0, "most": 0, "fail": False}

    async def slow(self, weights):
        if self.round:
            at["running"] += 1
            at["most"] = max(at["most"], at["running"])
            await asyncio.sleep(at["seconds"])
            at["running"] -= 1
            if at["fail"]:
                raise RuntimeError("evaluation broke")
        return await real(self, weights)

    monkeypatch.setattr(StreamingCoordinator, "_evaluate", slow)
    return at


class Clocked(SimDevice):
    """Keeps when each round's merge was sent to it."""

    def merge(self, rnd, tensors, alpha):
        self.__dict__.setdefault("sent_at", {})[rnd] = asyncio.get_running_loop().time()
        super().merge(rnd, tensors, alpha)


def test_a_slow_evaluation_holds_up_no_round(tmp_path, slow_eval):
    t, a = [], sdev("a", cls=Clocked)
    c, s, ev = srun(replace(S, max_rounds=12, checkpoint_every=1), [a, sdev("b", 3e-3)], tmp_path, watch=_times(t))
    t0 = next(x[3] for x in t if x[0] == "run_start")
    for r, sent in a.sent_at.items():  # the round's end, or its last result when that came later
        last = max(x[3] for x in t if x[0] == "result" and x[2] == r)
        assert sent == pytest.approx(max(t0 + r * S.target_seconds, last), abs=1e-6), r
    evals = of(ev, "eval")
    rounds = [e["round"] for e in evals]
    assert s.rounds == 12 and rounds == sorted(set(rounds)) and rounds[-1] == 12  # the final weights always are
    assert 3 <= len(rounds) < 8 and slow_eval["most"] == 1  # one at a time, the newest round each time
    for e in evals:  # each names the round whose weights it scored
        w = decode_tensor_set((s.run_dir / "checkpoints" / f"round-{e['round']:05d}.wgts").read_bytes())
        assert evaluate(c.model, c.loss_fn, w, c.test_x, c.test_y)["loss"] == pytest.approx(e["loss"], abs=1e-9)
    assert (ev[-1]["event"], ev[-1]["loss"], s.loss) == ("run_end", evals[-1]["loss"], evals[-1]["loss"])
    assert s.best_round == min(evals, key=lambda e: e["loss"])["round"]


def test_a_target_stops_the_run_when_its_evaluation_is_done(tmp_path, slow_eval):
    c, s, ev = srun(replace(S, max_rounds=50, target_loss=10.0), [sdev("a"), sdev("b", 3e-3)], tmp_path)
    first = of(ev, "eval")[0]["round"]
    assert s.stopped_by == "target_loss" and first < s.rounds <= first + 4
    assert of(ev, "eval")[-1]["round"] == s.rounds == of(ev, "checkpoint")[-1]["round"]


def test_a_target_met_in_the_last_round_is_the_reason(tmp_path, slow_eval):  # as in sync mode
    c, s, ev = srun(replace(S, max_rounds=1, target_loss=10.0), [sdev("a"), sdev("b", 3e-3)], tmp_path)
    assert (s.stopped_by, s.rounds) == ("target_loss", 1)


def test_a_failed_evaluation_ends_the_run(tmp_path, slow_eval):
    slow_eval["fail"] = True
    with pytest.raises(RuntimeError, match="evaluation broke"):
        srun(replace(S, max_rounds=50), [sdev("a"), sdev("b", 3e-3)], tmp_path)
    [log] = tmp_path.glob("*/events.jsonl")
    assert max(json.loads(x)["round"] for x in log.read_text().splitlines() if '"job"' in x) < 10  # at once


def test_same_seed_same_log(tmp_path):
    def log():
        ev = srun(S, [sdev("a"), sdev("b", 3e-3)], tmp_path)[2]
        return [{k: v for k, v in e.items() if k != "t"} for e in ev]
    assert log() == log()


def test_join_after_the_last_round_is_issued_ends_cleanly(tmp_path):
    a = Joins("a", 0.05, 1e-3, wait=True)
    a.newcomer, a.join_after = SimDevice("c", 0.05, 1e-3, wait=True), 0.5  # c joins too late for round 2, the last
    c, s, ev = srun(replace(S, max_rounds=2), [a, sdev("b", 3e-3)], tmp_path)
    assert s.stopped_by == "max_rounds" and s.rounds == 2


# ---- stage 2: serve and lan_series take streaming runs; replay still refuses them ----
def test_replay_refuses_streaming(tmp_path):
    from host.experiments.replay import compare, replay
    run_dir = srun(replace(S, max_rounds=1), [sdev("a"), sdev("b", 3e-3)], tmp_path / "sim")[1].run_dir
    for fn in (replay, compare):
        with pytest.raises(ValueError, match="replay does not support"):
            fn(run_dir)


def test_lan_series_takes_streaming_variants():
    from scripts.lan_series import variants
    [(spec, cfg)] = variants(RunConfig(), ["streaming,fragments=4"], 2)
    assert (spec, cfg.mode, cfg.fragments, cfg.min_devices) == ("streaming,fragments=4", "streaming", 4, 2)
