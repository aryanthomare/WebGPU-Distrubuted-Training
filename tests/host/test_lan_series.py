from scripts.lan_series import metrics, variants
from host.experiments.config import RunConfig


def ev(event, t, **kw):
    return {"event": event, "t": t, **kw}


def test_metrics_read_loss_at_fixed_times_and_time_to_loss():
    events = [
        ev("run_start", 0.0, round=0, devices=[]),
        ev("round_start", 10.0, round=1, epoch=0, devices=["a"]),
        ev("probe", 11.0, device="a", seconds=0.5, n_samples=12, loss=4.0, gpu_ms=1),
        ev("result", 15.0, device="a", samples_trained=1200, seconds=4.0),
        ev("eval", 16.0, round=1, loss=2.5, accuracy=0.3),
        ev("result", 40.0, device="a", samples_trained=2400, seconds=4.0),
        ev("eval", 41.0, round=2, loss=1.85, accuracy=0.4),
        ev("verify", 41.0, round=2, device="a", level="quick", steps=2, error=1e-7, ok=True),
        ev("run_end", 45.0, round=2, stopped_by="stop", loss=1.85, accuracy=0.4),
    ]
    m = metrics(events, at=(10, 30, 60), losses=(2.0, 1.8))
    assert m["seconds"] == 35.0                      # from the first round to the end
    assert m["loss_at"] == {10: 2.5, 30: 2.5, 60: None}  # the run trained 35 s: no reading at 60 s
    assert m["time_to"] == {2.0: 31.0, 1.8: None}
    assert m["samples"] == 3600 and m["final_loss"] == 1.85
    assert m["verify"] == (1, 1)


def test_variants_are_named_and_run_for_a_fixed_time():
    base = RunConfig(name="g", target_loss=2.0, patience=15, min_devices=2)
    vs = variants(base, ["sync", "async:3", "async"], devices=3)
    assert [v.name for v in vs] == ["g-sync", "g-async-b3", "g-async"]
    assert [(v.mode, v.buffer) for v in vs] == [("sync", None), ("async", 3), ("async", None)]
    assert all(v.min_devices == 3 and v.target_loss == 0 and v.target_accuracy == 0 for v in vs)
    assert all(v.patience == 0 for v in vs)  # fixed time: patience would stop a variant early
