"""Print text sampled from a GPT run's best round (host CPU), to read what the model has learned.

python -m host.experiments.sample <run dir> [--chars 500] [--seed 0] [--temperature 1.0] [--final]

The best round's weights (checkpoints/best.json) by default; --final, or a run folder made before best rounds were
kept, uses the latest checkpoint instead.
"""
import argparse
import json
from dataclasses import fields
from pathlib import Path

import torch
from torch.func import functional_call

from host.experiments.config import RunConfig
from host.experiments.runlog import RunLog
from host.models import MODELS


def vocabulary(cfg: RunConfig) -> list[str]:
    """The characters the run's token ids stand for (tiny-Shakespeare's sorted character set)."""
    from host.models.shakespeare import vocabulary as shakespeare
    return shakespeare()


def sample(run_dir: Path, chars: int = 500, seed: int = 0, temperature: float = 1.0, final: bool = False) -> str:
    meta = json.loads((Path(run_dir) / "config.json").read_text(encoding="utf-8"))
    cfg = RunConfig(**{f.name: meta[f.name] for f in fields(RunConfig) if f.name in meta})
    model_fn, _, data_fn = MODELS[cfg.model]
    model = model_fn(cfg.seed).eval()  # sampling runs with dropout off
    found = None if final else RunLog.read_best(Path(run_dir))
    found = found or RunLog.read_latest_checkpoint(Path(run_dir))
    if found is None:
        raise ValueError(f"{run_dir}: no checkpoint")
    weights = found[1]
    block = data_fn()[0].shape[1]
    vocab = vocabulary(cfg)
    g = torch.Generator().manual_seed(seed)
    ids = [0]  # start from the first character of the vocabulary (a newline for Shakespeare)
    with torch.no_grad():
        for _ in range(chars):
            context = torch.tensor([ids[-block:]])
            logits = functional_call(model, weights, (context,))[0, -1] / temperature
            ids.append(int(torch.multinomial(torch.softmax(logits, -1), 1, generator=g)))
    return "".join(vocab[i] for i in ids[1:])


if __name__ == "__main__":
    p = argparse.ArgumentParser(prog="python -m host.experiments.sample", description=__doc__.splitlines()[0])
    p.add_argument("run_dir", type=Path)
    p.add_argument("--chars", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--final", action="store_true", help="the last checkpoint's weights, not the best round's")
    a = p.parse_args()
    print(sample(a.run_dir, a.chars, a.seed, a.temperature, a.final))
