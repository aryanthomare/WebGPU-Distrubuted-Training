"""M11 run log: runs/<time>-<name>/ with config.json, events.jsonl (flushed per event) and checkpoints/."""
import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import torch

from host.encoding import decode_tensor_set, encode_tensor_set
from host.experiments.config import RunConfig


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5,
                             cwd=Path(__file__).resolve().parent)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


class RunLog:
    def __init__(self, root: Path, cfg: RunConfig, run_dir: Path | None = None):
        """New run folder under root, or (run_dir given) reopen an existing one to append to."""
        if run_dir is None:
            base = Path(root) / f"{time.strftime('%Y%m%d-%H%M%S')}-{cfg.name}"
            run_dir, n = base, 1
            while run_dir.exists():
                n += 1
                run_dir = base.with_name(f"{base.name}-{n}")
            (run_dir / "checkpoints").mkdir(parents=True)
            meta = asdict(cfg) | {"torch_version": torch.__version__.split("+")[0], "git_commit": _git_commit()}
            (run_dir / "config.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        self.dir = Path(run_dir)
        self._events = open(self.dir / "events.jsonl", "a", encoding="utf-8")
        self.listeners: list = []  # called with each event dict after it is written (terminal now, dashboard later)

    def event(self, kind: str, **fields) -> None:
        if self._events.closed:  # the run has ended; devices disconnecting afterwards aren't part of it
            return
        e = {"event": kind, "t": round(time.time(), 3), **fields}
        self._events.write(json.dumps(e, allow_nan=False) + "\n")
        self._events.flush()
        for listener in self.listeners:
            listener(e)

    def checkpoint(self, rnd: int, weights: dict[str, torch.Tensor], state: dict) -> None:
        stem = self.dir / "checkpoints" / f"round-{rnd:05d}"
        stem.with_suffix(".wgts").write_bytes(encode_tensor_set(weights))
        stem.with_suffix(".json").write_text(json.dumps(state) + "\n", encoding="utf-8")

    def latest_checkpoint(self) -> tuple[int, dict[str, torch.Tensor], dict] | None:
        found = sorted((self.dir / "checkpoints").glob("round-*.json"))
        if not found:
            return None
        stem = found[-1].with_suffix("")
        return (int(stem.name.split("-")[1]), decode_tensor_set(stem.with_suffix(".wgts").read_bytes()),
                json.loads(found[-1].read_text(encoding="utf-8")))

    def close(self) -> None:
        self._events.close()
