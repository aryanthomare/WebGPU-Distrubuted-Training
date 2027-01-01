"""Live verification against M3 (build step 5b): the checks themselves, and the engine running them."""

import pytest
import torch

from host.coordinator.engine import build_run
from host.coordinator.verify import _round, check, verdict
from host.experiments.config import RunConfig, load_config

HYPER = {"lr": 0.1}


@pytest.fixture(scope="module")
def setup():
    return build_run(RunConfig())


def _batch(s, start, rows):
    idx = s.train_idx[start:start + rows]
    return {"x": s.x[idx], "y": s.y[idx]}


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


def test_check_fails_losses_the_device_did_not_report(setup):
    probe, chunk, probe_loss, losses, final = _trained(setup, 24)
    r = _check(setup, (probe, chunk, probe_loss, losses[:1], final), steps=16)
    assert (r["steps"], r["error"], r["ok"], r["first_bad_step"]) == (4, None, False, 2)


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
    p.write_text("[rounds]\nverify_every = 3\nverify_steps = 8\nquick_checks = true\nverify_tolerance = 2e-4\n"
                 "round_tolerance = 0.1\n", encoding="utf-8")
    keys = lambda c: (c.verify_every, c.verify_steps, c.quick_checks, c.verify_tolerance, c.round_tolerance)  # noqa: E731
    assert keys(load_config(p)) == (3, 8, True, 2e-4, 0.1)
    assert keys(RunConfig()) == (0, 16, False, 1e-4, 0.05)


@pytest.mark.parametrize("line", ["verify_steps = 1", "bf16_verify_steps = 1", "bf16_verify_steps = 2.5", "verify_steps = true", "verify_steps = 2.5", "quick_checks = 1",
                                  "verify_every = -1", "verify_every = 1.5"])
def test_bad_verify_settings_are_refused(tmp_path, line):
    p = tmp_path / "c.toml"
    p.write_text(f"[rounds]\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=line.split()[0] + " must be"):
        load_config(p)


def test_checks_use_both_tolerances(tmp_path):
    devs = lambda: [RecordingDevice("a", .05, 1e-3), SimDevice("b", .05, 1e-3)]  # noqa: E731
    cfg = replace(BASE, verify_steps=10_000, max_rounds=1)  # whole rounds: weights are compared too
    ev = _events(Coordinator(cfg, devs(), tmp_path / "a").run())
    assert all(e["ok"] and e["weights_error"] == 0.0 for e in _verifies(ev, "join"))
    bad = devs()
    bad[0].bad = True  # losses[0] is 0.01 off and one weight is 1.0 off
    ev = _events(Coordinator(replace(cfg, verify_tolerance=1.0), bad, tmp_path / "b").run())
    (e,) = [e for e in _verifies(ev, "join") if e["device"] == "a"]
    assert e["ok"] is False and e["weights_error"] > 0.05 and "first_bad_step" not in e  # only the weights fail
    ev = _events(Coordinator(replace(cfg, verify_tolerance=1.0, round_tolerance=1e6), bad, tmp_path / "c").run())
    assert all(e["ok"] for e in _verifies(ev, "join"))


def test_check_uses_matmul_inputs():
    """A bfloat16 device (protocol.md, hello.matmul_inputs) is checked against M3 with the same rounding."""
    import json as _json
    from pathlib import Path as _Path
    from host.encoding import decode_tensor_set as _dec
    d = _Path(__file__).resolve().parents[2] / "fixtures" / "ir" / "gpt_tiny_adamw"
    ir = _json.loads((d / "graph.json").read_text())
    load = lambda n: _dec((d / f"{n}.wgts").read_bytes())  # noqa: E731
    weights, probe, chunk = {**load("weights"), **load("consts")}, load("probe"), load("chunk")
    hyper = {"lr": 1e-3}
    final, (probe_loss,), losses = _round(ir, weights, probe, chunk, hyper, matmul_inputs="bfloat16")
    params = {k: v for k, v in final.items()}
    ok = check(ir, weights, probe, chunk, hyper, probe_loss, losses, 16, 1e-4, 0.05, final_weights=params,
               matmul_inputs="bfloat16")
    plain = check(ir, weights, probe, chunk, hyper, probe_loss, losses, 16, 1e-4, 0.05, final_weights=params)
    assert ok["ok"] and ok["error"] == 0.0 and ok["weights_error"] == 0.0
    assert plain["error"] > 0 and plain["weights_error"] > 0  # tiny enough to pass at 1e-4: only exact rounding gives 0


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


def _checks(ev):
    return [(e["round"], e["device"], e["level"], e["steps"]) for e in ev if e["event"] == "verify"]


def _job_steps(ev):
    """(round, device) -> the job's steps."""
    out = {}
    for e in ev:
        if e["event"] == "round_start":
            rnd = e["round"]
        elif e["event"] == "job":
            out[(rnd, e["device"])] = e["steps"]
    return out


def test_defaults_check_each_device_once(tmp_path):
    ev = _events(Coordinator(BASE, _devices(), tmp_path).run())
    steps = _job_steps(ev)
    assert _checks(ev) == [(1, d, "join", min(16, 1 + steps[(1, d)])) for d in "ab"]
    assert all(e["error"] == 0.0 and e["ok"] for e in ev if e["event"] == "verify")


def test_quick_checks_every_round(tmp_path):
    ev = _events(Coordinator(replace(BASE, quick_checks=True), _devices(), tmp_path).run())
    checks = _checks(ev)
    assert [c[:3] for c in checks] == [(1, "a", "join"), (1, "b", "join"), (2, "a", "quick"), (2, "b", "quick"),
                                       (3, "a", "quick"), (3, "b", "quick")]
    assert all(c[3] == 2 for c in checks if c[2] == "quick")
    assert all(e["error"] == 0.0 and e["ok"] for e in ev if e["event"] == "verify")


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
    assert [(r, d, level) for r, d, level, _ in _checks(ev)] == [(1, "a", "join"), (1, "b", "join"), (2, "c", "join")]


def test_periodic_rotates(tmp_path):
    cfg = replace(BASE, verify_every=2, max_rounds=4)
    ev = _events(Coordinator(cfg, _devices(), tmp_path / "on").run())
    assert [(e["round"], e["device"]) for e in _verifies(ev, "periodic")] == [(2, "b"), (4, "a")]
    ev = _events(Coordinator(replace(cfg, quick_checks=True), _devices(), tmp_path / "both").run())
    checks = _checks(ev)
    assert len(checks) == 8 and len({c[:2] for c in checks}) == 8  # one check per device per round
    assert [c[:3] for c in checks if c[0] == 2] == [(2, "a", "quick"), (2, "b", "periodic")]
    assert all(c[3] == min(16, 1 + _job_steps(ev)[c[:2]]) for c in checks if c[2] == "periodic")


def test_check_settings_may_change_on_resume(tmp_path):  # Review Focus 5: a run folder from when verify_every was 10
    part = Coordinator(replace(BASE, verify_every=10, max_rounds=2), _devices(), tmp_path).run()
    cfg = replace(BASE, verify_every=0, verify_steps=4, quick_checks=True, verify_tolerance=1e-3, round_tolerance=0.1)
    s = Coordinator(cfg, _devices(), tmp_path, resume_from=part.run_dir).run()
    assert s.rounds == 3 and _checks(_events(s))[-2:] == [(3, "a", "join", 4), (3, "b", "join", 4)]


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
    flags = {(e["level"], e["device"], e["ok"], e.get("first_bad_step")) for e in ev if e["event"] == "verify"}
    assert flags == {("join", "a", True, None), ("join", "b", False, 1)}  # step 1: the job's first
    expected = FedAvg().combine(start, [Result(d.device_id, d.sent[1].weights, d.sent[1].samples,
                                                             d.sent[1].losses) for d in (good, bad)])
    got = decode_tensor_set((s.run_dir / "checkpoints" / "round-00001.wgts").read_bytes())
    assert all(torch.equal(got[k], expected[k]) for k in expected)   # the bad update was still averaged


def test_bfloat16_devices_have_their_own_tolerance(tmp_path):
    """User's choice, 2026-12-31: bfloat16 rounding flips make even M3 against M3 differ by up to 7e-2 within 16 steps,
    under 5e-5 within the first 4: a bfloat16 device's first 4 steps are checked, against bf16_verify_tolerance."""
    def devs():
        a = RecordingDevice("a", .05, 1e-3, matmul_inputs="bfloat16")
        a.bad = True  # losses[0] is 0.01 off
        return [a, SimDevice("b", .05, 1e-3)]
    cfg = replace(BASE, max_rounds=1, target_seconds=3.0, round_tolerance=1e6)  # rounds of > 16 steps; losses decide
    ev = _events(Coordinator(replace(cfg, bf16_verify_tolerance=1.0), devs(), tmp_path / "a").run())
    assert all(e["ok"] for e in _verifies(ev, "join"))  # a passes on its tolerance, not verify_tolerance's 1e-4
    assert {e["device"]: e["steps"] for e in _verifies(ev, "join")} == {"a": 4, "b": 16}
    ev = _events(Coordinator(replace(cfg, verify_tolerance=1.0, bf16_verify_tolerance=1e-6), devs(), tmp_path / "b").run())
    (e,) = [e for e in _verifies(ev, "join") if e["device"] == "a"]
    assert e["ok"] is False and e["first_bad_step"] == 1  # the job's first loss: the probe is step 0
    assert (RunConfig().bf16_verify_tolerance, RunConfig().bf16_verify_steps) == (1e-3, 4)


def test_a_bfloat16_rounds_weights_are_not_compared_past_its_checked_steps(tmp_path):
    """A round of 5 to 16 steps: 4 are replayed, so M3 has no final weights to compare the device's with."""
    cfg = replace(BASE, max_rounds=1, target_seconds=0.6)
    devs = [SimDevice("a", .05, 1e-3, matmul_inputs="bfloat16"), SimDevice("b", .05, 1e-3)]
    ev = _events(Coordinator(cfg, devs, tmp_path).run())
    (job,), (e,) = ([e for e in es if e["device"] == "a"] for es in ([e for e in ev if e["event"] == "job"], _verifies(ev, "join")))
    assert 4 < 1 + job["steps"] <= cfg.verify_steps
    assert e["ok"] and e["steps"] == 4 and "weights_error" not in e, e


def _slow_check(monkeypatch, seconds=1.0):
    real = engine.check

    def slow(*a):
        time.sleep(seconds)
        return real(*a)

    monkeypatch.setattr(engine, "check", slow)


def test_slow_check_does_not_hold_rounds(tmp_path, monkeypatch):
    _slow_check(monkeypatch)
    ev = _events(Coordinator(replace(BASE, quick_checks=True), _devices(), tmp_path).run())
    kinds = [e["event"] for e in ev]
    assert max(i for i, k in enumerate(kinds) if k == "round_start") < kinds.index("verify")
    assert kinds[-1] == "run_end" and kinds.count("verify") == 6


def test_force_stop_with_pending_check(tmp_path, monkeypatch):          # Review Focus 2
    _slow_check(monkeypatch, 0.5)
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


def test_crashing_check_is_logged_not_fatal(tmp_path, monkeypatch):   # final review: a check must not end the run
    def boom(*a):
        raise RuntimeError("M3 failed")

    monkeypatch.setattr(engine, "check", boom)
    s = Coordinator(BASE, _devices(), tmp_path).run()
    ev = _events(s)
    assert s.rounds == 3 and ev[-1]["event"] == "run_end"
    assert [(e["error"], e["ok"]) for e in _verifies(ev, "join")] == [(None, False), (None, False)]


def test_host_cpu_work_does_not_block_the_event_loop(tmp_path, monkeypatch):  # final review Important 2
    slow = lambda f: lambda *a: (time.sleep(0.4), f(*a))[1]  # noqa: E731
    monkeypatch.setattr(engine, "evaluate", slow(engine.evaluate))
    monkeypatch.setattr(engine, "check", slow(engine.check))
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


class DropsFirstTrain(SimDevice):
    alive = True  # still connected after its drop (a network device's deadline miss), so it trains again


def test_join_check_waits_for_a_result(tmp_path):
    devs = [SimDevice("a", .05, 1e-3), DropsFirstTrain("b", .05, 1e-3, drop_rounds={1}, drop_phase="train")]
    ev = _events(Coordinator(BASE, devs, tmp_path).run())
    assert [e["device"] for e in ev if e["event"] == "dropped"] == ["b"]
    assert [c[:3] for c in _checks(ev)] == [(1, "a", "join"), (2, "b", "join")]


def test_resume_checks_every_device_again(tmp_path):
    first = Coordinator(replace(BASE, max_rounds=2, checkpoint_every=1), _devices(), tmp_path).run()
    s = Coordinator(replace(BASE, max_rounds=3, checkpoint_every=1), _devices(), tmp_path, resume_from=first.run_dir).run()
    ev = _events(s)
    resumed = ev[next(i for i, e in enumerate(ev) if e["event"] == "run_resumed"):]
    assert [c[:3] for c in _checks(resumed)] == [(3, "a", "join"), (3, "b", "join")]



def test_each_device_is_checked_with_its_own_matmul_inputs(tmp_path):
    """One bfloat16 device and one float32 device in a run: both pass, each checked with its own rounding."""
    devs = [SimDevice("a", 0.05, 1e-3, matmul_inputs="bfloat16"), SimDevice("b", 0.05, 1e-3)]
    ev = _events(Coordinator(replace(BASE, max_rounds=1), devs, tmp_path).run())
    assert sorted(e["device"] for e in _verifies(ev, "join")) == ["a", "b"]
    assert all(e["ok"] and e["error"] == 0.0 for e in _verifies(ev, "join"))
