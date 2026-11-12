"""Transformers: exporter (buffers, optimizers, functionalization, decomposed attention) and the GPT models."""
import copy
import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from host.encoding import decode_tensor_set
from host.exporter import ExportError, export
from host.interp import run_chunk, run_step, validate_ir
from host.models.bench import bench_mlp
from host.models.cnn import cnn_zoo, mnist_cnn
from host.models.gpt import gpt, lm_loss, transformer_zoo
from host.models.spiral import make_spiral, spiral_loss, spiral_mlp

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures"
TINY = dict(vocab=65, block=16, layers=2, heads=2, width=32)
ADAMW = {"name": "adamw", "beta1": 0.9, "beta2": 0.99, "eps": 1e-8, "weight_decay": 0.1}
MUON = {"name": "muon", "momentum": 0.95, "ns_steps": 5, "muon_weight_decay": 0.1, **{k: v for k, v in ADAMW.items() if k != "name"}}

# every op the transformer fixtures use that had no kernel before this work (device/kernels must cover these)
NEW_TRANSFORMER_OPS = {
    "aten._softmax.default", "aten.add.Scalar", "aten.alias.default", "aten.arange.start_step",
    "aten.bitwise_and.Tensor", "aten.bitwise_not.default", "aten.bmm.default", "aten.clone.default",
    "aten.embedding.default", "aten.eq.Scalar", "aten.full.default", "aten.index_put.default",
    "aten.logical_and.default", "aten.logical_not.default", "aten.native_layer_norm.default",
    "aten.pow.Scalar", "aten.select.int", "aten.split.Tensor", "aten.split_with_sizes.default", "aten.sqrt.default",
}


def tokens(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 65, (n, 16), generator=g), torch.randint(0, 65, (n, 16), generator=g)


def weights_of(res):
    return {**res.weights, **res.consts}


def test_gpt_exports_and_one_step_matches_torch_sgd():
    model = gpt(**TINY)
    x, y = tokens(4)
    res = export(model, lm_loss, x, y)
    validate_ir(res.ir)
    new, loss = run_step(res.ir, weights_of(res), {"x": x, "y": y}, {"lr": 0.1})
    ref = copy.deepcopy(model)
    ref_loss = lm_loss(ref(x), y)
    ref_loss.backward()
    assert abs(float(loss) - float(ref_loss)) < 1e-6
    for name, p in ref.named_parameters():
        assert torch.allclose(new[name], p.detach() - 0.1 * p.grad, atol=1e-6), name


def decay_groups(model, wd):
    params = list(model.parameters())
    return [{"params": [p for p in params if p.dim() >= 2], "weight_decay": wd},
            {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}]


def test_adamw_three_steps_match_torch_optim_adamw():
    model = gpt(**TINY)
    x, y = tokens(12)
    res = export(model, lm_loss, x[:4], y[:4], optimizer=ADAMW)
    validate_ir(res.ir)
    assert res.ir["version"] == 3
    state = {}
    new, losses = run_chunk(res.ir, weights_of(res), {"x": x, "y": y}, {"lr": 1e-3}, state=state)
    ref = copy.deepcopy(model)
    opt = torch.optim.AdamW(decay_groups(ref, 0.1), lr=1e-3, betas=(0.9, 0.99), eps=1e-8)
    ref_losses = []
    for i in range(3):
        opt.zero_grad()
        loss = lm_loss(ref(x[4 * i:4 * i + 4]), y[4 * i:4 * i + 4])
        loss.backward()
        opt.step()
        ref_losses.append(loss.item())
    assert losses == pytest.approx(ref_losses, abs=1e-5)
    for name, p in ref.named_parameters():
        assert torch.allclose(new[name], p.detach(), atol=1e-5), name
    assert float(state["adamw.t"]) == 3.0
    assert {"adamw.m.ln_f.weight", "adamw.v.ln_f.weight"} <= set(state)


def test_muon_three_steps_match_a_float32_copy_of_torch_muon(monkeypatch):
    model = gpt(**TINY)
    x, y = tokens(12)
    res = export(model, lm_loss, x[:4], y[:4], optimizer=MUON)
    validate_ir(res.ir)
    state = {}
    new, _ = run_chunk(res.ir, weights_of(res), {"x": x, "y": y}, {"lr": 1e-3}, state=state)

    # torch's own Muon, with its bfloat16 step turned into float32 (the graph has no bfloat16)
    monkeypatch.setattr(torch.Tensor, "bfloat16", lambda self: self.clone())
    ref = copy.deepcopy(model)
    shared = {id(m.weight) for m in ref.modules() if isinstance(m, nn.Embedding)}
    hidden = [m.weight for m in ref.modules() if isinstance(m, nn.Linear) and id(m.weight) not in shared]
    hidden_ids = {id(p) for p in hidden}
    rest = [p for p in ref.parameters() if id(p) not in hidden_ids]
    muon = torch.optim.Muon(hidden, lr=1e-3, weight_decay=0.1, momentum=0.95, adjust_lr_fn="match_rms_adamw")
    adamw = torch.optim.AdamW([{"params": [p for p in rest if p.dim() >= 2], "weight_decay": 0.1},
                               {"params": [p for p in rest if p.dim() < 2], "weight_decay": 0.0}],
                              lr=1e-3, betas=(0.9, 0.99), eps=1e-8)
    for i in range(3):
        muon.zero_grad()
        adamw.zero_grad()
        lm_loss(ref(x[4 * i:4 * i + 4]), y[4 * i:4 * i + 4]).backward()
        muon.step()
        adamw.step()
    for name, p in ref.named_parameters():
        assert torch.allclose(new[name], p.detach(), atol=1e-5), name
    # block Linear weights are Muon's; the tied embedding and every 1-D param are AdamW's
    assert "muon.m.h.0.fc.weight" in state and "adamw.m.h.0.fc.weight" not in state
    assert "adamw.m.wte.weight" in state and "muon.m.wte.weight" not in state  # tied: named after the embedding
    assert "adamw.m.h.0.fc.bias" in state


def test_mask_buffer_becomes_a_const_and_tied_weights_are_one_param():
    res = export(gpt(**TINY), lm_loss, *tokens(4))
    consts = [i for i in res.ir["inputs"] if i["role"] == "const"]
    assert [c["state_dict"] for c in consts] == ["h.0.attn.mask", "h.1.attn.mask"]
    assert set(res.consts) == {"h.0.attn.mask", "h.1.attn.mask"} and res.consts["h.0.attn.mask"].shape == (1, 1, 16, 16)
    assert res.ir["version"] == 3
    names = [i["state_dict"] for i in res.ir["inputs"] if i["role"] == "param"]
    assert "wte.weight" in names and "head.weight" not in names and len(names) == len(set(names))


def test_sdpa_exports_without_the_fused_op():
    builtin = F.scaled_dot_product_attention
    res = export(gpt(**TINY, flash=True), lm_loss, *tokens(4))
    assert not [op for op in res.ir["ops"] if "scaled_dot_product" in op]
    assert res.ir["version"] == 2 and not res.consts  # no buffer, plain SGD: nothing new in the format
    x, y = tokens(4)
    _, loss = run_step(res.ir, res.weights, {"x": x, "y": y}, {"lr": 0.1})
    assert abs(float(loss) - float(lm_loss(gpt(**TINY, flash=True)(x), y))) < 1e-6
    assert F.scaled_dot_product_attention is builtin  # the patch is undone


def test_sdpa_dropout_is_refused():
    class Dropped(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb, self.head = nn.Embedding(65, 8), nn.Linear(8, 65)

        def forward(self, idx):
            x = self.emb(idx).unsqueeze(1)
            return self.head(F.scaled_dot_product_attention(x, x, x, dropout_p=0.1).squeeze(1))

    with pytest.raises(ExportError, match="dropout"):
        export(Dropped(), lm_loss, *tokens(4))


def test_in_place_models_export_functionalized():
    res = export(transformer_zoo(), lm_loss, *tokens(4))
    validate_ir(res.ir)
    names = [op.split(".")[1] for op in res.ir["ops"]]
    assert not [n for n in names if n.endswith("_") or (n.endswith("_copy") and n != "_to_copy")], names
    x, y = tokens(4)
    _, loss = run_step(res.ir, weights_of(res), {"x": x, "y": y}, {"lr": 0.1})
    assert abs(float(loss) - float(lm_loss(transformer_zoo()(x), y))) < 1e-5


def test_zoo_ops_are_the_expected_set():
    known = set(json.loads((FIXTURES / "ir" / "cnn_zoo" / "graph.json").read_text())["ops"])
    for name in ("spiral_mlp", "mnist_mlp", "mnist_cnn", "bench_mlp"):
        known |= set(json.loads((FIXTURES / "ir" / name / "graph.json").read_text())["ops"])
    used = set()
    for name in ("gpt_tiny", "gpt_tiny_adamw", "gpt_tiny_muon", "transformer_zoo"):
        used |= set(json.loads((FIXTURES / "ir" / name / "graph.json").read_text())["ops"])
    assert used - known == NEW_TRANSFORMER_OPS


def test_existing_graphs_are_unchanged():
    g = torch.Generator().manual_seed(0)
    images, labels = torch.rand(48, 784, generator=g), torch.randint(0, 10, (48,), generator=g)
    sx, sy = make_spiral()
    cases = {"spiral_mlp": (spiral_mlp(seed=0), sx[:8], sy[:8]), "mnist_cnn": (mnist_cnn(seed=0), images[:8], labels[:8]),
             "cnn_zoo": (cnn_zoo(seed=0), images[:8], labels[:8])}
    g = torch.Generator().manual_seed(0)
    bx, by = torch.rand(384, 24, generator=g), torch.randint(0, 65, (384,), generator=g)
    cases["bench_mlp"] = (bench_mlp(0, width=24, hidden=96), bx[:64], by[:64])
    for name, (model, x, y) in cases.items():
        assert export(model, spiral_loss, x, y).ir == json.loads((FIXTURES / "ir" / name / "graph.json").read_text()), name


@pytest.mark.parametrize("name", ["gpt_tiny", "gpt_tiny_adamw", "gpt_tiny_muon", "transformer_zoo"])
def test_fixtures_match_record(name):
    fix = FIXTURES / "ir" / name
    ir = json.loads((fix / "graph.json").read_text())
    expected = json.loads((fix / "expected.json").read_text())
    load = lambda f: decode_tensor_set((fix / f).read_bytes())  # noqa: E731
    weights = {**load("weights.wgts"), **(load("consts.wgts") if (fix / "consts.wgts").exists() else {})}
    state = {}
    after_probe, probe_losses = run_chunk(ir, weights, load("probe.wgts"), {"lr": expected["lr"]}, state=state)
    consts = {k: v for k, v in weights.items() if k not in after_probe}
    after_chunk, chunk_losses = run_chunk(ir, {**after_probe, **consts}, load("chunk.wgts"), {"lr": expected["lr"]}, state=state)
    assert probe_losses + chunk_losses == pytest.approx([expected["probe_loss"], *expected["chunk_losses"]], rel=1e-5)
    for k, v in load("after_chunk.wgts").items():
        # atol 1e-5: Adam divides by sqrt(v) + eps, so on a parameter whose true gradient is zero (attention's key
        # bias) it turns float noise into steps that differ between machines and thread counts (measured 1.7e-6)
        assert torch.allclose(after_chunk[k], v, rtol=1e-5, atol=1e-5), k


def _tokens(rows, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 65, (rows, 16), generator=g), torch.randint(0, 65, (rows, 16), generator=g)


def test_dropout_zero_is_todays_graph():
    x, y = _tokens(2)
    for opt in (None, ADAMW):
        a = export(gpt(**TINY, dropout=0.0), lm_loss, x, y, optimizer=opt).ir
        b = export(gpt(**TINY), lm_loss, x, y, optimizer=opt).ir
        assert json.dumps(a) == json.dumps(b)


def test_dropout_graph_inputs_and_version():
    x, y = _tokens(2)
    for opt in (None, ADAMW):  # SGD has no optimizer state, but still gets the step counter
        ir = export(gpt(**TINY, dropout=0.2), lm_loss, x, y, optimizer=opt).ir
        validate_ir(ir)
        assert ir["version"] == 4
        roles = {(i["role"], i.get("hyper_name") or i.get("state_name")): i["dtype"] for i in ir["inputs"]}
        assert roles[("hyper", "seed")] == "int32" and roles[("state", "dropout.step")] == "int32"
        masks = [n for n in ir["nodes"] if n["op"] == "wgdt.dropout_mask.default"]
        assert len(masks) == 1 + 3 * TINY["layers"]
        assert [n["args"][4] for n in masks] == list(range(len(masks)))  # streams in forward order
        assert all(n["args"][3] == 0.2 and n["args"][5] == 51 for n in masks)


def test_dropout_step_matches_pytorch():
    """3 SGD steps in M3 against eager PyTorch with F.dropout multiplying by the same masks (forward and backward)."""
    from host.dropout import mask
    x, y = _tokens(6, seed=1)
    lr, seed, p = 0.1, 5, 0.2
    res = export(gpt(**TINY, dropout=p), lm_loss, x[:2], y[:2])
    weights, losses = run_chunk(res.ir, {**res.weights, **res.consts}, {"x": x, "y": y}, {"lr": lr, "seed": seed})

    model = gpt(**TINY, dropout=p)
    params = dict(model.named_parameters())
    original, eager = F.dropout, []
    try:
        for step in range(3):
            streams = iter(range(100))
            F.dropout = lambda t, p=0.5, training=True, inplace=False, s=step: (
                t * mask(seed, s, list(t.shape), p, next(streams)) if training and p > 0 else t)
            loss = lm_loss(model(x[2 * step:2 * step + 2]), y[2 * step:2 * step + 2])
            grads = torch.autograd.grad(loss, list(params.values()))
            with torch.no_grad():
                for prm, g in zip(params.values(), grads):
                    prm -= lr * g
            eager.append(loss.item())
    finally:
        F.dropout = original
    assert losses == pytest.approx(eager, rel=1e-5)
    for name, prm in params.items():
        torch.testing.assert_close(weights[name], prm.detach(), rtol=1e-5, atol=1e-6)


def test_flash_dropout_still_refused():
    class Flash(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Linear(8, 8)

        def forward(self, x):
            q = self.w(x).view(2, 1, 4, 8)
            return F.scaled_dot_product_attention(q, q, q, dropout_p=0.1).sum(-1).view(2, 4)

    with pytest.raises(ExportError, match="dropout"):
        export(Flash(), lambda o, t: ((o - t) ** 2).mean(), torch.randn(2, 4, 8), torch.randn(2, 4))
