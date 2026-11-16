import asyncio

import pytest

from scripts.lan_series import metrics, run_row, table, variants
from host.experiments.config import RunConfig


def ev(event, t, **kw):
    return {"event": event, "t": t, **kw}


def run_events(val=False):
    """A two-round run; with val, each eval also carries a validation loss and the best rounds are logged."""
    v = lambda x: {"val_loss": x} if val else {}  # noqa: E731
    best = lambda t, r, loss, vl: [ev("best", t, round=r, loss=loss, **v(vl))] if val else []  # noqa: E731
    return [
        ev("run_start", 0.0, round=0, devices=[]),
        *best(0.5, 0, 4.0, 4.1),
        ev("round_start", 10.0, round=1, epoch=0, devices=["a"]),
        ev("probe", 11.0, device="a", seconds=0.5, n_samples=12, loss=4.0, gpu_ms=1),
        ev("result", 15.0, device="a", samples_trained=1200, seconds=4.0),
        ev("eval", 16.0, round=1, loss=2.5, accuracy=0.3, **v(2.6)),
        *best(16.0, 1, 2.5, 2.6),
        ev("result", 40.0, device="a", samples_trained=2400, seconds=4.0),
        ev("eval", 41.0, round=2, loss=1.85, accuracy=0.4, **v(1.9)),
        *best(41.0, 2, 1.85, 1.9),
        ev("verify", 41.0, round=2, device="a", level="quick", steps=2, error=1e-7, ok=True),
        ev("run_end", 45.0, round=2, stopped_by="stop", loss=1.85, accuracy=0.4),
    ]


def test_metrics_read_loss_at_fixed_times_and_time_to_loss():
    m = metrics(run_events(), at=(10, 30, 60), losses=(2.0, 1.8))
    assert m["seconds"] == 35.0                      # from the first round to the end
    assert m["loss_at"] == {10: 2.5, 30: 2.5, 60: None}  # the run trained 35 s: no reading at 60 s
    assert m["time_to"] == {2.0: 31.0, 1.8: None}
    assert m["samples"] == 3600 and m["final_loss"] == 1.85
    assert m["verify"] == (1, 1)


def test_metrics_read_validation_loss_and_the_best_round():
    m = metrics(run_events(val=True), at=(10, 30), losses=(2.0,))
    assert m["loss_kind"] == "validation" and m["loss_at"] == {10: 2.6, 30: 2.6} and m["time_to"] == {2.0: 31.0}
    assert m["best"] == {"round": 2, "loss": 1.9, "test": 1.85}


def test_metrics_fall_back_to_test_loss():  # Review Focus 4
    m = metrics(run_events(), at=(10,), losses=(2.0,))
    assert m["loss_kind"] == "test" and m["best"] is None


def test_variants_are_named_and_run_for_a_fixed_time():
    base = RunConfig(name="g", target_loss=2.0, patience=15, min_devices=2)
    vs = variants(base, ["sync", "async:3", "async"], devices=3)
    assert [label for label, _ in vs] == ["sync", "async:3", "async"]
    assert [v.name for _, v in vs] == ["g-sync", "g-async-b3", "g-async"]
    assert [(v.mode, v.buffer) for _, v in vs] == [("sync", None), ("async", 3), ("async", None)]
    assert all(v.min_devices == 3 and v.target_loss == 0 and v.target_accuracy == 0 for _, v in vs)
    assert all(v.patience == 0 for _, v in vs)  # fixed time: patience would stop a variant early


def test_variants_take_overrides_and_keep_their_spec_as_label():
    base = RunConfig(name="g", min_devices=2)
    (label, v), = variants(base, ["sync,strategy=fedopt,server_optimizer=nesterov,target_seconds=15"], devices=3)
    assert label == "sync,strategy=fedopt,server_optimizer=nesterov,target_seconds=15"
    assert (v.mode, v.strategy, v.server_optimizer, v.target_seconds, v.patience) == \
        ("sync", "fedopt", "nesterov", 15, 0)
    assert v.name == "g-sync-strategy-fedopt-server_optimizer-nesterov-target_seconds-15"


@pytest.mark.parametrize("key", ["patience", "max_rounds", "mode", "port"])  # port: bound once, by the first run
def test_variants_refuse_overrides_of_what_the_series_fixes(key):  # Review Focus 2
    with pytest.raises(ValueError, match=key):
        variants(RunConfig(name="g"), [f"sync,{key}=5"], devices=3)


@pytest.mark.parametrize("base, spec", [(RunConfig(name="g"), "sync,lr_schedule=cosine"),
                                        (RunConfig(name="g", lr_schedule="cosine"), "sync")])
def test_variants_refuse_cosine(base, spec):  # it decays over max_rounds, which the series sets to 100000
    with pytest.raises(ValueError, match="lr_schedule"):
        variants(base, [spec], devices=3)


def test_a_failed_run_is_a_row_and_the_series_goes_on(tmp_path):  # Review Focus 3
    async def boom():
        raise ValueError("Out of range float values are not JSON compliant")
    row = asyncio.run(run_row("sync", tmp_path / "r1", boom(), at=(30,)))
    assert row == ("sync", "r1", {"failed": "Out of range float values are not JSON compliant"})


def test_table_shows_a_failed_run():  # Review Focus 3
    out = table([("sync", "r1", {"failed": "Out of range float values are not JSON compliant"})], at=(30,),
                losses=(1.5,))
    assert "failed: Out of range float values" in out and "| sync | r1 |" in out


def test_up_mb_counts_gzip_uploads_as_sent():  # lossless float16, final review: wire_bytes, as down_mb
    events = run_events()
    events[3:3] = [ev("uploaded", 14.0, device="a", round=1, bytes=2_000_000, wire_bytes=1_500_000),
                   ev("uploaded", 14.5, device="a", round=1, bytes=1_000_000)]  # an older log: no wire_bytes
    assert metrics(events, at=(10,), losses=(2.0,))["up_mb"] == 2.5
