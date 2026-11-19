"""Live verification against M3 (build step 5b): the checks themselves, and the engine running them."""

import pytest
import torch

from host.coordinator.engine import build_run
from host.coordinator.verify import Check, check, full_check, pick_checks, quick_check, verdict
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


def _dev(s, rows, start=None):
    """A correct device's round: M3 over an 8-row probe, then a `rows`-row chunk (the probe's optimizer state kept).
    Returns (probe batch, chunk batch, probe loss, chunk losses, final weights)."""
    probe, chunk = _batch(s, 0, 8), _batch(s, 8, rows)
    state = {}
    w, (probe_loss,) = run_chunk(s.ir, s.weights if start is None else start, probe, HYPER, state=state)
    final, losses = run_chunk(s.ir, w, chunk, HYPER, state=state)
    return probe, chunk, probe_loss, list(losses), final


def test_check_correct_losses_pass(setup):
    probe, chunk, pl, losses, final = _dev(setup, 24)
    c = check(setup.ir, setup.weights, probe, chunk, HYPER, pl, losses, 16, 1e-4, final)
    assert c == Check(steps=4, error=0.0, first_bad_step=None, weights_error=0.0)
    assert check(setup.ir, setup.weights, probe, chunk, HYPER, pl, losses, 16, 1e-4).weights_error is None


@pytest.mark.parametrize("k", [0, 2])
def test_check_loss_off_at_step_k(setup, k):
    probe, chunk, pl, losses, final = _dev(setup, 24)
    got = [pl] + losses
    got[k] += 1e-3
    c = check(setup.ir, setup.weights, probe, chunk, HYPER, got[0], got[1:], 16, 1e-4, final)
    assert c.first_bad_step == k and c.error > 1e-4


def test_check_weights_only_when_the_round_fits(setup):
    probe, chunk, pl, losses, final = _dev(setup, 160)
    c = check(setup.ir, setup.weights, probe, chunk, HYPER, pl, losses, 16, 1e-4, final)
    assert c.steps == 16 and c.weights_error is None and c.error == 0.0
    c = check(setup.ir, setup.weights, probe, chunk, HYPER, pl, losses, 21, 1e-4, final)
    assert c.steps == 21 and c.weights_error == 0.0
    bad = {k: v.clone() for k, v in final.items()}
    bad[next(iter(bad))].view(-1)[0] += 1.0
    c = check(setup.ir, setup.weights, probe, chunk, HYPER, pl, losses, 21, 1e-4, bad)
    assert c.weights_error > 0.05 and c.first_bad_step is None


def test_check_steps_larger_than_the_round(setup):
    probe, chunk, pl, losses, final = _dev(setup, 24)
    assert check(setup.ir, setup.weights, probe, chunk, HYPER, pl, losses, 100, 1e-4, final).steps == 4


def test_check_non_finite_device_loss(setup):
    probe, chunk, pl, losses, final = _dev(setup, 24)
    losses[1] = float("nan")
    c = check(setup.ir, setup.weights, probe, chunk, HYPER, pl, losses, 16, 1e-4, final)
    assert verdict(c.error, 1e-4) == (None, False) and c.first_bad_step == 2


def test_check_short_losses_fail_at_the_missing_step(setup):          # Review Focus 1
    probe, chunk, pl, losses, final = _dev(setup, 24)
    c = check(setup.ir, setup.weights, probe, chunk, HYPER, pl, losses[:1], 16, 1e-4, final)
    assert c.first_bad_step == 2 and verdict(c.error, 1e-4)[1] is False


def test_check_compares_float16_weights_through_the_change(setup):   # Review Focus 4
    from host.transfer import sim_change, start_weights
    start = start_weights(setup.weights)
    probe, chunk, pl, losses, trained = _dev(setup, 24, start)
    sent = {k: start[k] + c for k, c in sim_change(trained, start).items()}  # what the host makes of the upload
    assert check(setup.ir, start, probe, chunk, HYPER, pl, losses, 16, 1e-4, sent, True).weights_error == 0.0
    assert 0 < check(setup.ir, start, probe, chunk, HYPER, pl, losses, 16, 1e-4, sent).weights_error < 1e-3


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


VERIFY_FIELDS = ("verify_steps", "quick_checks", "verify_every", "verify_tolerance", "round_tolerance")


def test_config_verify_keys(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text("[rounds]\nverify_steps = 8\nquick_checks = true\nverify_every = 0\nverify_tolerance = 2e-4\n"
                 "round_tolerance = 0.1\n", encoding="utf-8")
    cfg = load_config(p)
    assert tuple(getattr(cfg, k) for k in VERIFY_FIELDS) == (8, True, 0, 2e-4, 0.1)
    assert tuple(getattr(RunConfig(), k) for k in VERIFY_FIELDS) == (16, False, 0, 1e-4, 0.05)


@pytest.mark.parametrize("line", ["verify_steps = 1", "verify_steps = 2.5", "verify_steps = true", "quick_checks = 1",
                                  "verify_every = -1", "verify_every = 1.5"])
def test_config_verify_values_refused(tmp_path, line):
    p = tmp_path / "c.toml"
    p.write_text(f"[rounds]\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=f"{line.split()[0]} must be"):
        load_config(p)


def test_pick_checks():
    ids = ["a", "b"]
    assert pick_checks(1, ids, {"a", "b"}, 0, False, 16) == {"a": ("join", 16), "b": ("join", 16)}
    assert pick_checks(2, ids, set(), 0, False, 16) == {}
    assert pick_checks(2, ids, set(), 2, False, 16) == {"b": ("periodic", 16)}
    assert pick_checks(4, ids, set(), 2, False, 16) == {"a": ("periodic", 16)}
    assert pick_checks(2, ids, {"b"}, 2, False, 16) == {"b": ("join", 16)}  # the pick is new: no periodic check
    assert pick_checks(3, ids, set(), 0, True, 16) == {"a": ("quick", 2), "b": ("quick", 2)}
    assert pick_checks(2, ids, {"a"}, 2, True, 16) == {"a": ("join", 16), "b": ("periodic", 16)}


def test_weights_use_the_round_tolerance(tmp_path, monkeypatch):
    # losses exact, weights off by 3%: above verify_tolerance, below round_tolerance
    monkeypatch.setattr(engine, "check", lambda *a, **kw: Check(a[7], 0.0, None, 0.03))
    cfg = replace(BASE, verify_steps=1000)  # the whole round fits: weights are compared
    ev = _events(Coordinator(cfg, _devices(), tmp_path / "a").run())
    assert [(e["error"], e["weights_error"], e["ok"]) for e in _verifies(ev, "join")] == [(0.0, 0.03, True)] * 2
    ev = _events(Coordinator(replace(cfg, round_tolerance=0.02), _devices(), tmp_path / "b").run())
    assert [e["ok"] for e in _verifies(ev, "join")] == [False] * 2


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


def _job_steps(ev):
    """(round, device) -> the job's chunk steps."""
    steps = {}
    for e in ev:
        if e["event"] == "round_start":
            rnd = e["round"]
        elif e["event"] == "job":
            steps[(rnd, e["device"])] = e["steps"]
    return steps


def test_defaults_check_each_device_once_on_join(tmp_path):
    ev = _events(Coordinator(BASE, _devices(), tmp_path).run())
    checks = [e for e in ev if e["event"] == "verify"]
    steps = _job_steps(ev)
    assert sorted((e["level"], e["round"], e["device"]) for e in checks) == [("join", 1, "a"), ("join", 1, "b")]
    assert all(e["steps"] == min(16, 1 + steps[(1, e["device"])]) and e["error"] == 0.0 and e["ok"] for e in checks)
    assert all("first_bad_step" not in e for e in checks)


def test_quick_checks_every_round(tmp_path):
    ev = _events(Coordinator(replace(BASE, quick_checks=True), _devices(), tmp_path).run())
    checks = sorted((e["round"], e["device"], e["level"], e["steps"]) for e in ev if e["event"] == "verify")
    assert checks == [(1, "a", "join", min(16, 1 + _job_steps(ev)[(1, "a")])),
                      (1, "b", "join", min(16, 1 + _job_steps(ev)[(1, "b")])),
                      (2, "a", "quick", 2), (2, "b", "quick", 2), (3, "a", "quick", 2), (3, "b", "quick", 2)]
    assert all(e["ok"] for e in ev if e["event"] == "verify")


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
    steps = _job_steps(ev)
    assert all(e["steps"] == min(16, 1 + steps[(e["round"], e["device"])]) and e["ok"] for e in joins)
    assert [e for e in ev if e["event"] == "verify" and e["level"] != "join"] == []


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
    assert flags == {("join", "a", True), ("join", "b", False)}
    assert next(e for e in _verifies(ev, "join") if e["device"] == "b")["first_bad_step"] == 1  # its losses[0]
    expected = FedAvg().combine(start, [Result(d.device_id, d.sent[1].weights, d.sent[1].samples,
                                                             d.sent[1].losses) for d in (good, bad)])
    got = decode_tensor_set((s.run_dir / "checkpoints" / "round-00001.wgts").read_bytes())
    assert all(torch.equal(got[k], expected[k]) for k in expected)   # the bad update was still averaged


def _slow_check(monkeypatch, seconds=1.0):
    real = engine.check

    def slow(*a, **kw):
        time.sleep(seconds)
        return real(*a, **kw)

    monkeypatch.setattr(engine, "check", slow)


def test_slow_check_does_not_hold_rounds(tmp_path, monkeypatch):   # Review Focus 1 + 2
    _slow_check(monkeypatch)
    ev = _events(Coordinator(BASE, _devices(), tmp_path).run())
    first = next(e for e in ev if e["event"] == "verify")
    round2 = next(e for e in ev if e["event"] == "round_start" and e["round"] == 2)
    assert round2["t"] < first["t"] and all(e["t"] < first["t"] for e in ev if e["event"] == "eval")
    assert ev[-1]["event"] == "run_end"
    assert len(_verifies(ev, "join")) == 2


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


def test_crashing_check_is_logged_not_fatal(tmp_path, monkeypatch):  # a check must not end the run (host out of memory)
    def boom(*a, **kw):
        raise RuntimeError("not enough memory")

    monkeypatch.setattr(engine, "check", boom)
    s = Coordinator(replace(BASE, quick_checks=True), _devices(), tmp_path).run()
    ev = _events(s)
    assert s.rounds == 3 and ev[-1]["event"] == "run_end"
    assert [(e["error"], e["ok"]) for e in _verifies(ev, "join")] == [(None, False), (None, False)]
    assert {(e["error"], e["ok"], e["steps"]) for e in _verifies(ev, "quick")} == {(None, False, 2)}


def test_host_cpu_work_does_not_block_the_event_loop(tmp_path, monkeypatch):  # final review Important 2
    slow = lambda f: lambda *a: (time.sleep(0.4), f(*a))[1]  # noqa: E731
    monkeypatch.setattr(engine, "evaluate", slow(engine.evaluate))
    monkeypatch.setattr(engine, "check", slow(engine.check))
    gaps = []

    async def main():
        c = Coordinator(replace(BASE, max_rounds=2, quick_checks=True), _devices(), tmp_path)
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


def test_verify_settings_may_change_on_resume(tmp_path):
    first = Coordinator(replace(BASE, max_rounds=2, checkpoint_every=1), _devices(), tmp_path).run()
    changed = replace(BASE, max_rounds=3, checkpoint_every=1, verify_steps=4, quick_checks=True, verify_every=1,
                      verify_tolerance=1e-3, round_tolerance=0.1)
    s = Coordinator(changed, _devices(), tmp_path, resume_from=first.run_dir).run()
    assert s.rounds == 3 and s.stopped_by == "max_rounds"


class DropsFirstTrain(SimDevice):
    alive = True  # still connected after its drop (a network device's deadline miss), so it trains again


def test_join_check_waits_for_a_result(tmp_path):                      # Review Focus 3
    devs = [SimDevice("a", .05, 1e-3), DropsFirstTrain("b", .05, 1e-3, drop_rounds={1}, drop_phase="train")]
    ev = _events(Coordinator(BASE, devs, tmp_path).run())
    assert [e["device"] for e in ev if e["event"] == "dropped"] == ["b"]
    assert sorted((e["device"], e["round"]) for e in _verifies(ev, "join")) == [("a", 1), ("b", 2)]


def test_resume_checks_every_device_again(tmp_path):                 # Review Focus 2
    first = Coordinator(replace(BASE, max_rounds=2, checkpoint_every=1), _devices(), tmp_path).run()
    s = Coordinator(replace(BASE, max_rounds=3, checkpoint_every=1), _devices(), tmp_path, resume_from=first.run_dir).run()
    ev = _events(s)
    resumed = ev[next(i for i, e in enumerate(ev) if e["event"] == "run_resumed"):]
    assert sorted((e["level"], e["device"], e["round"]) for e in resumed if e["event"] == "verify") == \
        [("join", "a", 3), ("join", "b", 3)]
