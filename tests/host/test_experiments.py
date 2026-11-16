import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from host.experiments.config import RunConfig, load_config, lr_at, with_overrides
from host.experiments.runlog import RunLog

ROOT = Path(__file__).resolve().parents[2]


def test_load_example_config():
    cfg = load_config(ROOT / "configs" / "spiral-sim.toml")
    assert cfg.name == "spiral-sim" and cfg.batch_size == 8 and cfg.target_seconds == 2.0


def test_unknown_key_is_refused(tmp_path):
    p = tmp_path / "bad.toml"
    p.write_text('name = "x"\n[train]\nlrr = 0.1\n')
    with pytest.raises(ValueError, match="lrr"):
        load_config(p)



def test_fedopt_config_loads(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('name = "x"\n[train]\nstrategy = "fedopt"\nserver_optimizer = "adam"\nserver_lr = 0.03\n')
    cfg = load_config(p)
    assert (cfg.strategy, cfg.server_optimizer, cfg.server_lr) == ("fedopt", "adam", 0.03)


def test_nesterov_config_takes_diloco_defaults(tmp_path):
    from host.coordinator.strategy import FedOpt, make_strategy
    p = tmp_path / "c.toml"
    p.write_text('name = "x"\n[train]\nstrategy = "fedopt"\nserver_optimizer = "nesterov"\n')
    s = make_strategy(load_config(p))
    assert isinstance(s, FedOpt) and (s.lr, s.momentum) == (0.7, 0.9)


def test_overrides_parse_numbers_booleans_and_names():
    cfg = with_overrides(RunConfig(), ["strategy=fedopt", "server_optimizer=nesterov", "target_seconds=15",
                                       "server_lr=0.5", "timing_override=true"])
    assert (cfg.strategy, cfg.server_optimizer, cfg.target_seconds, cfg.server_lr, cfg.timing_override) == \
        ("fedopt", "nesterov", 15, 0.5, True)


@pytest.mark.parametrize("pair, word", [
    ("colour=red", "colour"),                         # not a field
    ("target_seconds=fast", "target_seconds"),        # Review Focus 1: wrong type
    ("server_lr=yes", "server_lr"),                   # Review Focus 1: an optional field still has a type
    ("buffer=abc", "buffer"),
    ("timing_override=1", "timing_override"),         # a number is not a bool
    ("max_rounds=1.5", "max_rounds"),
    ("server_optimizer=lamb", "lamb"),                # the config checks still run
    ("nonsense", "key=value"),                        # no '='
])
def test_bad_overrides_are_refused(pair, word):
    with pytest.raises(ValueError, match=word):
        with_overrides(RunConfig(), [pair])


def test_bad_fedopt_config_is_refused(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('name = "x"\n[train]\nstrategy = "fedopt"\nserver_optimizer = "sgd"\nserver_tau = 1e-3\n')
    with pytest.raises(ValueError, match="server_tau"):
        load_config(p)


def test_runlog_writes_folder_events_and_checkpoints(tmp_path):
    cfg = load_config(ROOT / "configs" / "spiral-sim.toml")
    log = RunLog(tmp_path, cfg)
    conf = json.loads((log.dir / "config.json").read_text())
    assert conf["name"] == "spiral-sim" and "torch_version" in conf
    log.event("round_start", round=1)
    log.event("eval", round=1, accuracy=0.5)
    log.flush()  # written by a background thread (build step 5e)
    lines = [json.loads(line) for line in (log.dir / "events.jsonl").read_text().splitlines()]
    assert [e["event"] for e in lines] == ["round_start", "eval"] and lines[1]["accuracy"] == 0.5
    weights = {"w": torch.arange(3, dtype=torch.float32)}
    log.checkpoint(10, weights, {"round": 10})
    rnd, w, state = log.latest_checkpoint()
    assert rnd == 10 and torch.equal(w["w"], weights["w"]) and state == {"round": 10}
    assert RunLog(tmp_path, cfg).dir != log.dir


def test_lr_at_constant_and_cosine():
    base = RunConfig(lr=1e-3, max_rounds=100)
    assert lr_at(base, 1) == lr_at(base, 100) == 1e-3
    cos = replace(base, lr_schedule="cosine", lr_min=1e-4, lr_warmup=2)
    assert [lr_at(cos, r) for r in (1, 2)] == [5e-4, 1e-3]          # warm-up
    assert lr_at(cos, 3) == 1e-3 and abs(lr_at(cos, 100) - 1e-4) < 1e-12
    mid = lr_at(cos, 3 + 97 // 2)
    assert 5e-4 < mid < 6.2e-4                                      # about halfway down
    assert all(lr_at(cos, r) >= lr_at(cos, r + 1) for r in range(2, 100))
    assert lr_at(replace(base, lr_schedule="cosine"), 100) == pytest.approx(1e-4)  # lr_min defaults to lr / 10
    for edge in (replace(cos, max_rounds=1, lr_warmup=0), replace(cos, max_rounds=3, lr_warmup=5)):
        assert all(0 < lr_at(edge, r) <= 1e-3 for r in range(1, edge.max_rounds + 1))


def test_bad_lr_schedule_configs_are_refused(tmp_path):
    p = tmp_path / "c.toml"
    for train in ['lr_schedule = "step"', 'lr_min = 1e-4', 'lr_warmup = 2',
                  'lr_schedule = "cosine"\nlr = 1e-3\nlr_min = 1e-2', 'lr_schedule = "cosine"\nlr_warmup = -1']:
        p.write_text(f'model = "spiral"\n[train]\n{train}\n')
        with pytest.raises(ValueError):
            load_config(p)
    p.write_text('model = "spiral"\n[train]\nlr_schedule = "cosine"\n[rounds]\nmode = "async"\n')
    with pytest.raises(ValueError, match="sync"):
        load_config(p)

def test_window_stride_is_checked(tmp_path):
    p = tmp_path / "c.toml"
    for model, stride in [("spiral", 8), ("nanogpt-baby", 65), ("nanogpt-baby", -1)]:
        p.write_text(f'model = "{model}"\n[data]\nwindow_stride = {stride}\n')
        with pytest.raises(ValueError, match="window_stride"):
            load_config(p)
    p.write_text('model = "nanogpt-baby"\n[data]\nwindow_stride = 8\n')
    assert load_config(p).window_stride == 8


def test_async_baby_gpt_config_is_the_sync_one_in_async_mode():          # final review I4
    from dataclasses import asdict
    sync, asyn = (asdict(load_config(ROOT / "configs" / f)) for f in ("nanogpt-baby-lan.toml", "nanogpt-baby-lan-async.toml"))
    # target_seconds: sync rounds became 15 s on the LAN series (2026-11-13); async jobs weren't measured, so stay 5 s
    assert {k for k in sync if sync[k] != asyn[k]} == {"name", "mode", "buffer", "target_seconds"}


def test_val_fraction_is_checked(tmp_path):
    def load(data):
        p = tmp_path / "c.toml"
        p.write_text(f"[data]\n{data}\n")
        return load_config(p)
    assert load("val_fraction = 0.1").val_fraction == 0.1
    for bad in ("val_fraction = -0.1", "val_fraction = 0.5\ntest_fraction = 0.5"):
        with pytest.raises(ValueError, match="val_fraction"):
            load(bad)


def test_patience_is_checked(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text("[rounds]\npatience = 5\n")
    assert load_config(p).patience == 5
    for bad in ("-1", "1.5"):
        p.write_text(f"[rounds]\npatience = {bad}\n")
        with pytest.raises(ValueError, match="patience"):
            load_config(p)


def test_dropout_config_checked(tmp_path):
    p = tmp_path / "c.toml"
    for model, rate in [("spiral", 0.1), ("gpt-tiny", 0.001), ("gpt-tiny", 1.0)]:
        p.write_text(f'model = "{model}"\n[train]\ndropout = {rate}\n')
        with pytest.raises(ValueError, match="dropout"):
            load_config(p)
    p.write_text('model = "gpt-tiny"\n[train]\ndropout = 0.1\n')
    assert load_config(p).dropout == 0.1


def test_network_weights_is_checked(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[network]\nweights = "float16"\n')
    assert load_config(p).weights == "float16"
    p.write_text('[network]\nweights = "int8"\n')
    with pytest.raises(ValueError, match="weights"):
        load_config(p)


def test_network_compress_uploads_is_checked(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[network]\nweights = "float16"\ncompress_uploads = true\n')
    assert load_config(p).compress_uploads is True
    for bad in ('compress_uploads = true\n', 'weights = "float16"\ncompress_uploads = "yes"\n'):
        p.write_text("[network]\n" + bad)
        with pytest.raises(ValueError, match="compress_uploads"):
            load_config(p)
