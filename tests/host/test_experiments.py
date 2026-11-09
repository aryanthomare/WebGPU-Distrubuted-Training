import json
from pathlib import Path

import pytest
import torch

from host.experiments.config import load_config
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
