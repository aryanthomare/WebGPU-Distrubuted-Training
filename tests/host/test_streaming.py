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
    assert streaming_settings(RunConfig(mode="streaming")) == (2, 0.5)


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
        for _, _, r, now in results[1:]:  # after the first job (sized from the probe, to half the time left)
            assert abs(now - (t0 + r * S.target_seconds)) <= per * S.batch_size + 1e-9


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
