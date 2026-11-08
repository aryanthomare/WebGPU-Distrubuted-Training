import asyncio
import json
from pathlib import Path

import pytest
import torch

from host.coordinator.sim import DeviceDropped, SimDevice
from host.encoding import decode_tensor_set
from host.interp import run_chunk

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "ir" / "spiral_mlp"
IR = json.loads((FIX / "graph.json").read_text())
HYPER = {"lr": 0.1}


def load(name):
    return decode_tensor_set((FIX / name).read_bytes())


def test_probe_then_train_matches_m3():
    dev = SimDevice("a", 0.05, 1e-3)
    p = asyncio.run(dev.probe(1, IR, load("weights.wgts"), load("probe.wgts"), HYPER))
    t = asyncio.run(dev.train(1, load("chunk.wgts"), HYPER))
    w1, l1 = run_chunk(IR, load("weights.wgts"), load("probe.wgts"), HYPER)
    w2, l2 = run_chunk(IR, w1, load("chunk.wgts"), HYPER)
    assert p.loss == l1[0] and t.losses == l2 and t.samples == 48
    assert all(torch.equal(t.weights[k], w2[k]) for k in w2)


def test_simulated_seconds():
    dev = SimDevice("a", 0.05, 1e-3)
    assert asyncio.run(dev.probe(1, IR, load("weights.wgts"), load("probe.wgts"), HYPER)).seconds == pytest.approx(0.058)
    assert asyncio.run(dev.train(1, load("chunk.wgts"), HYPER)).seconds == pytest.approx(0.09)


def test_drops_on_configured_round():
    dev = SimDevice("a", 0.05, 1e-3, drop_rounds={2})
    asyncio.run(dev.probe(1, IR, load("weights.wgts"), load("probe.wgts"), HYPER))
    with pytest.raises(DeviceDropped):
        asyncio.run(dev.probe(2, IR, load("weights.wgts"), load("probe.wgts"), HYPER))
    late = SimDevice("b", 0.05, 1e-3, drop_rounds={2}, drop_phase="train")
    asyncio.run(late.probe(2, IR, load("weights.wgts"), load("probe.wgts"), HYPER))
    with pytest.raises(DeviceDropped):
        asyncio.run(late.train(2, load("chunk.wgts"), HYPER))
