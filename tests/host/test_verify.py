"""Live verification against M3 (build step 5b): the checks themselves, and the engine running them."""

import pytest
import torch

from host.coordinator.engine import build_run
from host.coordinator.verify import _round, check, full_check, quick_check, verdict
from host.experiments.config import RunConfig, load_config
from host.interp import run_chunk

HYPER = {"lr": 0.1}


@pytest.fixture(scope="module")
def setup():
    return build_run(RunConfig())


def _batch(s, start, rows):
    idx = s.train_idx[start:start + rows]
    return {"x": s.x[idx], "y": s.y[idx]}


def test_quick_check_matches_m3(setup):
    probe, first = _batch(setup, 0, 8), _batch(setup, 8, 8)
    w, (probe_loss,) = run_chunk(setup.ir, setup.weights, probe, HYPER)
    _, (first_loss,) = run_chunk(setup.ir, w, first, HYPER)
    assert quick_check(setup.ir, setup.weights, probe, first, HYPER, probe_loss, first_loss) == 0.0


def test_quick_check_catches_wrong_loss(setup):
    probe, first = _batch(setup, 0, 8), _batch(setup, 8, 8)
    w, (probe_loss,) = run_chunk(setup.ir, setup.weights, probe, HYPER)
    _, (first_loss,) = run_chunk(setup.ir, w, first, HYPER)
    assert quick_check(setup.ir, setup.weights, probe, first, HYPER, probe_loss + 0.01, first_loss) > 1e-3
    assert quick_check(setup.ir, setup.weights, probe, first, HYPER, probe_loss, first_loss + 1e-3) > 1e-4


def test_full_check_matches_and_catches(setup):
    probe, chunk = _batch(setup, 0, 8), _batch(setup, 8, 24)
    w, _ = run_chunk(setup.ir, setup.weights, probe, HYPER)
    final, _ = run_chunk(setup.ir, w, chunk, HYPER)
    assert full_check(setup.ir, setup.weights, probe, chunk, HYPER, final) == 0.0
    # the share of the round's update the device got wrong: ||got - ref|| / ||ref - start||
    over = {k: setup.weights[k] + 1.02 * (final[k] - setup.weights[k]) for k in final}  # 2% too far
    assert full_check(setup.ir, setup.weights, probe, chunk, HYPER, over) == pytest.approx(0.02, rel=1e-3)
    move = torch.stack([(final[k] - setup.weights[k]).double().norm() for k in final]).norm().item()
    bad = {k: v.clone() for k, v in final.items()}
    bad[next(iter(bad))].view(-1)[0] += 1e-2
    assert full_check(setup.ir, setup.weights, probe, chunk, HYPER, bad) == pytest.approx(1e-2 / move, rel=1e-3)


def test_full_check_of_a_float16_change(setup):
    from host.transfer import sim_change, start_weights
    start = start_weights(setup.weights)
    probe, chunk = _batch(setup, 0, 8), _batch(setup, 8, 24)
    w, _ = run_chunk(setup.ir, start, probe, HYPER)
    trained, _ = run_chunk(setup.ir, w, chunk, HYPER)
    sent = {k: start[k] + c for k, c in sim_change(trained, start).items()}  # what the host makes of the upload
    assert full_check(setup.ir, start, probe, chunk, HYPER, sent, True) == 0.0  # M3's change rounded the same way
    assert 0 < full_check(setup.ir, start, probe, chunk, HYPER, sent) < 1e-3  # float16's rounding alone


def _trained(s, rows):
    """A device's correct round, trained with M3: (probe, chunk, probe loss, every job step's loss, final weights)."""
    probe, chunk = _batch(s, 0, 8), _batch(s, 8, rows)
    final, (probe_loss,), losses = _round(s.ir, s.weights, probe, chunk, HYPER)
    return probe, chunk, probe_loss, losses, final


def _check(s, t, steps, **kw):
    probe, chunk, probe_loss, losses, final = t
    return check(s.ir, s.weights, probe, chunk, HYPER, probe_loss, losses, steps, 1e-4, 0.05,
                 **{"final_weights": final, **kw})


def test_check_passes_correct_losses(setup):
    assert _check(setup, _trained(setup, 64), steps=4) == {"steps": 4, "error": 0.0, "ok": True}


@pytest.mark.parametrize("bad", [0, 3])  # the probe, and a later step
def test_check_names_the_first_bad_step(setup, bad):
    probe, chunk, probe_loss, losses, final = _trained(setup, 64)
    every = [probe_loss, *losses]
    every[bad] += 0.01
    every[bad + 1] += 0.01
    r = _check(setup, (probe, chunk, every[0], every[1:], final), steps=6)
    assert r["ok"] is False and r["first_bad_step"] == bad and r["error"] > 1e-3 and r["steps"] == 6


def test_check_ignores_steps_past_the_limit(setup):
    probe, chunk, probe_loss, losses, final = _trained(setup, 64)
    losses[3] += 1.0  # step 4: the first one steps=4 doesn't replay
    assert _check(setup, (probe, chunk, probe_loss, losses, final), steps=4)["ok"] is True
    assert _check(setup, (probe, chunk, probe_loss, losses, final), steps=5)["first_bad_step"] == 4


def test_check_compares_weights_when_the_round_fits(setup):
    t = _trained(setup, 24)  # the probe and 3 steps
    ok = _check(setup, t, steps=16)
    assert ok == {"steps": 4, "error": 0.0, "weights_error": 0.0, "ok": True}
    assert _check(setup, t, steps=4)["weights_error"] == 0.0  # exactly the whole round
    far = {k: setup.weights[k] + 1.1 * (v - setup.weights[k]) for k, v in t[4].items()}  # 10% too far
    bad = _check(setup, t, steps=16, final_weights=far)
    assert bad["ok"] is False and bad["weights_error"] == pytest.approx(0.1, rel=1e-3) and "first_bad_step" not in bad
    assert "weights_error" not in _check(setup, t, steps=3)


def test_check_fails_a_loss_that_is_not_finite(setup):
    probe, chunk, probe_loss, losses, final = _trained(setup, 64)
    losses[1] = float("nan")
    r = _check(setup, (probe, chunk, probe_loss, losses, final), steps=4)
    assert (r["error"], r["ok"], r["first_bad_step"]) == (None, False, 2)


def test_check_fails_weights_that_are_not_finite(setup):
    t = _trained(setup, 24)
    r = _check(setup, t, steps=16, final_weights={k: v * float("nan") for k, v in t[4].items()})
    assert (r["weights_error"], r["ok"], r["error"]) == (None, False, 0.0)


def test_check_of_a_float16_change(setup):
    from host.transfer import sim_change, start_weights
    start = start_weights(setup.weights)
    probe, chunk = _batch(setup, 0, 8), _batch(setup, 8, 24)
    trained, (probe_loss,), losses = _round(setup.ir, start, probe, chunk, HYPER)
    sent = {k: start[k] + c for k, c in sim_change(trained, start).items()}  # what the host makes of the upload
    run = lambda change: check(setup.ir, start, probe, chunk, HYPER, probe_loss, losses, 16, 1e-4, 0.05,  # noqa: E731
                               final_weights=sent, change=change)
    assert run(True)["weights_error"] == 0.0  # M3's change rounded the same way
    assert 0 < run(False)["weights_error"] < 1e-3  # float16's rounding alone


def test_round_err_edge_cases():
    from host.coordinator.verify import round_err
    w = {"a": torch.ones(3)}
    assert round_err(w, w, w) == 0.0                                          # nothing moved, nothing wrong
    assert verdict(round_err({"a": torch.zeros(3)}, w, w), 0.05)[1] is False  # nothing should have moved
    nan = {"a": torch.tensor([1.0, float("nan"), 1.0])}
    assert verdict(round_err(nan, w, {"a": torch.zeros(3)}), 0.05) == (None, False)


def test_verdict_nan():
    assert verdict(float("nan"), 1e-4) == (None, False)
    assert verdict(float("inf"), 1e-4) == (None, False)
    assert verdict(5e-5, 1e-4) == (5e-5, True)
    assert verdict(2e-4, 1e-4)[1] is False


def test_config_verify_keys(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text("[rounds]\nverify_every = 0\nverify_tolerance = 2e-4\nround_tolerance = 0.1\n", encoding="utf-8")
    cfg = load_config(p)
    assert (cfg.verify_every, cfg.verify_tolerance, cfg.round_tolerance) == (0, 2e-4, 0.1)
    assert (RunConfig().verify_every, RunConfig().verify_tolerance, RunConfig().round_tolerance) == (10, 1e-4, 0.05)


def test_full_checks_use_the_round_tolerance(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, "full_check", lambda *a: 0.03)  # above verify_tolerance, below round_tolerance
    ev = _events(Coordinator(BASE, _devices(), tmp_path / "a").run())
    assert [(e["error"], e["ok"]) for e in _verifies(ev, "join")] == [(0.03, True)] * 2
    ev = _events(Coordinator(replace(BASE, round_tolerance=0.02), _devices(), tmp_path / "b").run())
    assert [e["ok"] for e in _verifies(ev, "join")] == [False] * 2
    assert all(e["ok"] for e in _verifies(ev, "quick"))


# ---- the engine runs the three levels (sim devices train with M3, so their errors are exactly 0) ----
import asyncio
import json
import time
from dataclasses import replace

from host.coordinator import engine
from host.coordinator.engine import Coordinator
from host.coordinator.sim import SimDevice
from host.coordinator.strategy import FedAvg, Result
from host.encoding import decode_tensor_set

BASE = RunConfig(name="t", target_seconds=0.3, max_rounds=3, checkpoint_every=2, min_devices=2)


def _devices():
    return [SimDevice("a", 0.05, 1e-3), SimDevice("b", 0.05, 1e-3)]


def _events(summary):
    return [json.loads(line) for line in (summary.run_dir / "events.jsonl").read_text().splitlines()]


def _verifies(ev, level):
    return [e for e in ev if e["event"] == "verify" and e["level"] == level]


def test_every_result_gets_a_quick_check(tmp_path):
    ev = _events(Coordinator(BASE, _devices(), tmp_path).run())
    quick = _verifies(ev, "quick")
    assert len(quick) == 6
    assert all(e["steps"] == 2 and e["error"] == 0.0 and e["ok"] for e in quick)
    results = []
    for e in ev:
        if e["event"] == "round_start":
            rnd = e["round"]
        elif e["event"] == "result":
            results.append((rnd, e["device"]))
    assert [(e["round"], e["device"]) for e in quick] == results


class JoinTrigger(SimDevice):                            # in round 1, device "c" joins (it trains from round 2)
    coordinator = None

    async def train(self, rnd, chunk, hyper, **kw):
        if rnd == 1:
            self.coordinator.join(SimDevice("c", .05, 1e-3))
        return await super().train(rnd, chunk, hyper, **kw)


def test_join_check_once_per_device(tmp_path):
    a = JoinTrigger("a", .05, 1e-3)
    c = Coordinator(BASE, [a, SimDevice("b", .05, 1e-3)], tmp_path)
    a.coordinator = c
    ev = _events(c.run())
    joins = _verifies(ev, "join")
    assert sorted((e["device"], e["round"]) for e in joins) == [("a", 1), ("b", 1), ("c", 2)]
    steps = {}
    for e in ev:
        if e["event"] == "round_start":
            rnd = e["round"]
        elif e["event"] == "job":
            steps[(rnd, e["device"])] = e["steps"]
    assert all(e["steps"] == 1 + steps[(e["round"], e["device"])] and e["ok"] for e in joins)


def test_periodic_rotates(tmp_path):
    ev = _events(Coordinator(replace(BASE, verify_every=2, max_rounds=4), _devices(), tmp_path / "on").run())
    assert [(e["round"], e["device"]) for e in _verifies(ev, "periodic")] == [(2, "b"), (4, "a")]
    ev = _events(Coordinator(replace(BASE, verify_every=0, max_rounds=4), _devices(), tmp_path / "off").run())
    assert _verifies(ev, "periodic") == []


class RecordingDevice(SimDevice):                        # keeps what it sent; `bad` corrupts its GPU results
    bad = False

    async def train(self, rnd, chunk, hyper, **kw):
        r = await super().train(rnd, chunk, hyper, **kw)
        if self.bad:
            r.losses[0] += 1e-2
            name = next(iter(r.weights))
            r.weights = {k: v.clone() for k, v in r.weights.items()}
            r.weights[name].view(-1)[0] += 1.0  # a wrong weight, not float noise: well past 5% of the round's update
        self.sent = self.__dict__.setdefault("sent", {})
        self.sent[rnd] = r
        return r


def test_wrong_gpu_is_flagged_not_dropped(tmp_path):
    good, bad = RecordingDevice("a", .05, 1e-3), RecordingDevice("b", .05, 1e-3)
    bad.bad = True
    c = Coordinator(replace(BASE, checkpoint_every=1), [good, bad], tmp_path)
    start = c.weights
    s = c.run()
    ev = _events(s)
    assert s.rounds == 3 and not [e for e in ev if e["event"] == "dropped"]
    flags = {(e["level"], e["device"], e["ok"]) for e in ev if e["event"] == "verify" and e["round"] == 1}
    assert flags == {("quick", "a", True), ("join", "a", True), ("quick", "b", False), ("join", "b", False)}
    expected = FedAvg().combine(start, [Result(d.device_id, d.sent[1].weights, d.sent[1].samples,
                                                             d.sent[1].losses) for d in (good, bad)])
    got = decode_tensor_set((s.run_dir / "checkpoints" / "round-00001.wgts").read_bytes())
    assert all(torch.equal(got[k], expected[k]) for k in expected)   # the bad update was still averaged


def _slow_full_check(monkeypatch, seconds=1.0):
    real = engine.full_check

    def slow(*a):
        time.sleep(seconds)
        return real(*a)

    monkeypatch.setattr(engine, "full_check", slow)


def test_slow_full_check_does_not_hold_rounds(tmp_path, monkeypatch):   # Review Focus 1 + 2
    _slow_full_check(monkeypatch)
    ev = _events(Coordinator(BASE, _devices(), tmp_path).run())
    first_join = next(e for e in ev if e["event"] == "verify" and e["level"] == "join")
    assert all(e["t"] < first_join["t"] for e in ev if e["event"] == "eval")
    assert ev[-1]["event"] == "run_end"
    assert len(_verifies(ev, "join")) == 2


def test_force_stop_with_pending_check(tmp_path, monkeypatch):          # Review Focus 2
    _slow_full_check(monkeypatch, 0.5)
    errors = []

    async def main():
        asyncio.get_running_loop().set_exception_handler(lambda loop, ctx: errors.append(ctx))
        c = Coordinator(replace(BASE, max_rounds=50), _devices(), tmp_path)
        task = asyncio.create_task(c.run_async())
        while not c._checks:
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.8)                         # the worker thread finishes its check after the log closed
        return c

    c = asyncio.run(main())
    assert errors == []
    lines = (c.log.dir / "events.jsonl").read_text().splitlines()
    assert all(json.loads(line) for line in lines)


def test_rel_err_keeps_nan_from_any_tensor():                   # final review Important 1
    from host.coordinator.verify import rel_err
    t = lambda v: torch.tensor(v)
    err = rel_err({"probe": t(1.0), "step1": t(2.0)}, {"probe": t(1.0), "step1": t(float("inf"))})
    assert verdict(err, 1e-4) == (None, False)


def test_crashing_full_check_is_logged_not_fatal(tmp_path, monkeypatch):   # final review: a check must not end the run
    def boom(*a):
        raise RuntimeError("M3 failed")

    monkeypatch.setattr(engine, "full_check", boom)
    s = Coordinator(BASE, _devices(), tmp_path).run()
    ev = _events(s)
    assert s.rounds == 3 and ev[-1]["event"] == "run_end"
    assert [(e["error"], e["ok"]) for e in _verifies(ev, "join")] == [(None, False), (None, False)]


def test_crashing_quick_check_is_logged_not_fatal(tmp_path, monkeypatch):  # final review Critical 1 (host out of memory)
    def boom(*a):
        raise RuntimeError("not enough memory")

    monkeypatch.setattr(engine, "quick_check", boom)
    s = Coordinator(BASE, _devices(), tmp_path).run()
    ev = _events(s)
    assert s.rounds == 3 and ev[-1]["event"] == "run_end"
    assert {(e["error"], e["ok"]) for e in _verifies(ev, "quick")} == {(None, False)}


def test_host_cpu_work_does_not_block_the_event_loop(tmp_path, monkeypatch):  # final review Important 2
    slow = lambda f: lambda *a: (time.sleep(0.4), f(*a))[1]  # noqa: E731
    monkeypatch.setattr(engine, "evaluate", slow(engine.evaluate))
    monkeypatch.setattr(engine, "quick_check", slow(engine.quick_check))
    gaps = []

    async def main():
        c = Coordinator(replace(BASE, max_rounds=2), _devices(), tmp_path)
        task = asyncio.create_task(c.run_async())
        last = time.perf_counter()
        while not task.done():
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            gaps.append(now - last)
            last = now
        await task

    asyncio.run(main())
    assert max(gaps) < 0.3, max(gaps)  # heartbeats and the dashboard keep running while M3 works
