"""Transformer training runs: optimizer config, simulated runs with AdamW and Muon, constants, resume, replay,
evaluation in batches, Shakespeare windows, sampling text."""
import json
from dataclasses import replace

import pytest
import torch

from host.coordinator.engine import Coordinator
from host.coordinator.evaluate import evaluate
from host.coordinator.sim import SimDevice
from host.encoding import encode_tensor_set
from host.experiments.config import RunConfig, load_config
from host.experiments.replay import compare
from host.experiments.runlog import RunLog
from host.experiments.sample import sample
from host.models import MODELS
from host.models.gpt import gpt, lm_loss
from host.models.shakespeare import windows

TEXT = ("First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll:\nSpeak, speak.\n\n" * 30)[:2000]
BLOCK = 16


@pytest.fixture(autouse=True)
def tiny_model(monkeypatch):
    """A 2-layer, 32-wide GPT on a fixed 2,000-character text, registered as model "gpt-test" (no download)."""
    x, y, chars = windows(TEXT, BLOCK)
    model_fn = lambda seed: gpt(seed, vocab=len(chars), block=BLOCK, layers=2, heads=2, width=32)  # noqa: E731
    monkeypatch.setitem(MODELS, "gpt-test", (model_fn, lm_loss, lambda: (x, y)))
    monkeypatch.setattr("host.experiments.sample.vocabulary", lambda cfg: chars)


BASE = RunConfig(name="gpt", model="gpt-test", batch_size=4, lr=3e-3, optimizer="adamw", beta1=0.9, beta2=0.99,
                 weight_decay=0.1, target_seconds=0.3, max_rounds=6, checkpoint_every=2, timing_override=True,
                 fixed_s=0.05, per_sample_s=2e-3, verify_every=2, quick_checks=True, test_fraction=0.2)


def devices():
    return [SimDevice("a", 0.05, 2e-3), SimDevice("b", 0.05, 2e-3)]


def events(summary):
    return [json.loads(line) for line in (summary.run_dir / "events.jsonl").read_text().splitlines()]


def write(tmp_path, text):
    p = tmp_path / "c.toml"
    p.write_text(text)
    return p


def test_config_optimizer_fields(tmp_path):
    cfg = load_config(write(tmp_path, 'model = "spiral"\n[train]\noptimizer = "muon"\nmomentum = 0.9\n'
                                      'muon_weight_decay = 0.05\nbeta2 = 0.95\n[rounds]\ntarget_loss = 1.5\n'))
    assert (cfg.optimizer, cfg.momentum, cfg.muon_weight_decay, cfg.beta2, cfg.target_loss) == ("muon", 0.9, 0.05, 0.95, 1.5)
    with pytest.raises(ValueError, match="optimizer"):
        load_config(write(tmp_path, 'model = "spiral"\n[train]\noptimizer = "lion"\n'))
    with pytest.raises(ValueError, match="beta1"):
        load_config(write(tmp_path, 'model = "spiral"\n[train]\nbeta1 = 0.8\n'))  # an AdamW key with plain SGD
    with pytest.raises(ValueError, match="momentum"):
        load_config(write(tmp_path, 'model = "spiral"\n[train]\noptimizer = "adamw"\nmomentum = 0.9\n'))  # Muon only


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_sim_run_lowers_the_loss_and_verifies(tmp_path, optimizer):
    s = Coordinator(replace(BASE, optimizer=optimizer), devices(), tmp_path).run()
    ev = events(s)
    losses = [e["loss"] for e in ev if e["event"] == "eval"]
    assert len(losses) == 6 and losses[-1] < losses[0] - 0.5, losses
    verifies = [e for e in ev if e["event"] == "verify"]
    assert {e["level"] for e in verifies} >= {"quick", "join", "periodic"}
    assert all(e["ok"] for e in verifies), [e for e in verifies if not e["ok"]]


class SpyDevice(SimDevice):
    seen: list = []

    async def probe(self, rnd, ir, weights, batch, hyper, **kw):
        self.seen.append(set(weights))
        return await super().probe(rnd, ir, weights, batch, hyper, **kw)


def test_consts_are_sent_but_not_averaged_or_checkpointed(tmp_path):
    from host.encoding import decode_tensor_set
    SpyDevice.seen = []
    c = Coordinator(replace(BASE, max_rounds=2), [SpyDevice("a", 0.05, 2e-3), SpyDevice("b", 0.05, 2e-3)], tmp_path)
    s = c.run()
    masks = {"h.0.attn.mask", "h.1.attn.mask"}
    assert all(masks <= keys for keys in SpyDevice.seen) and len(SpyDevice.seen) == 4
    assert not masks & set(c.weights)
    saved = decode_tensor_set((s.run_dir / "checkpoints" / "round-00002.wgts").read_bytes())
    assert set(saved) == set(c.weights)


class StoppingDevice(SimDevice):
    coordinator = None

    async def train(self, rnd, chunk, hyper, **kw):
        if rnd == 2:
            self.coordinator.stop()
        return await super().train(rnd, chunk, hyper, **kw)


def test_resume_from_checkpoint_matches_an_uninterrupted_run(tmp_path):
    cfg = replace(BASE, max_rounds=4)
    a = Coordinator(cfg, devices(), tmp_path / "a")
    a.run()
    stopper = StoppingDevice("a", 0.05, 2e-3)
    b1 = Coordinator(cfg, [stopper, SimDevice("b", 0.05, 2e-3)], tmp_path / "b")
    stopper.coordinator = b1
    assert b1.run().rounds == 2
    b2 = Coordinator(cfg, devices(), tmp_path / "b", resume_from=b1.log.dir)
    b2.run()
    assert all(torch.equal(b2.weights[k], a.weights[k]) for k in a.weights)


def test_replay_matches_with_optimizer_state(tmp_path):
    s = Coordinator(replace(BASE, max_rounds=4, optimizer="muon"), devices(), tmp_path).run()
    result = compare(s.run_dir)
    assert result["max_rel_err"] < 1e-6, result
    assert all(err < 1e-6 for err in result["per_round"].values()), result


def test_evaluate_batches_sequences():
    x, y, chars = windows(TEXT, BLOCK)
    model = gpt(0, vocab=len(chars), block=BLOCK, layers=2, heads=2, width=32)
    weights = {k: v.detach() for k, v in model.named_parameters()}
    got = evaluate(model, lm_loss, weights, x, y)  # 124 rows: more than one batch of 64
    with torch.no_grad():
        logits = model(x)
    assert got["loss"] == pytest.approx(lm_loss(logits, y).item(), abs=1e-6)
    assert got["accuracy"] == pytest.approx((logits.argmax(-1) == y).float().mean().item(), abs=1e-9)


def test_target_loss_stops_the_run(tmp_path):
    s = Coordinator(replace(BASE, max_rounds=10, target_loss=3.0), devices(), tmp_path).run()
    assert s.stopped_by == "target_loss" and s.rounds < 10 and s.loss <= 3.0


def test_shakespeare_windows_do_not_overlap():
    x, y, chars = windows(TEXT, BLOCK)
    ids = torch.tensor([chars.index(c) for c in TEXT])
    assert chars == sorted(set(TEXT)) and x.dtype == y.dtype == torch.int64
    assert x.shape == ((len(TEXT) - 1) // BLOCK, BLOCK)
    for i in (0, 7, len(x) - 1):
        assert torch.equal(x[i], ids[i * BLOCK:(i + 1) * BLOCK]) and torch.equal(y[i], ids[i * BLOCK + 1:(i + 1) * BLOCK + 1])


def test_sample_prints_text(tmp_path):
    s = Coordinator(replace(BASE, max_rounds=2), devices(), tmp_path).run()
    _, _, chars = windows(TEXT, BLOCK)
    text = sample(s.run_dir, chars=50, seed=1)
    assert len(text) == 50 and set(text) <= set(chars)
    assert sample(s.run_dir, chars=50, seed=1) == text


def test_sample_uses_the_best_weights_unless_final(tmp_path):
    s = Coordinator(replace(BASE, max_rounds=2), devices(), tmp_path).run()
    rnd, best, info = RunLog.read_best(s.run_dir)
    zero = {k: torch.zeros_like(v) for k, v in best.items()}
    (s.run_dir / "checkpoints" / f"best-{rnd:05d}.wgts").write_bytes(encode_tensor_set(zero))
    assert sample(s.run_dir, chars=20) != sample(s.run_dir, chars=20, final=True)
    for p in (s.run_dir / "checkpoints").glob("best*"):  # Review Focus 4: an older run folder
        p.unlink()
    assert sample(s.run_dir, chars=20) == sample(s.run_dir, chars=20, final=True)
