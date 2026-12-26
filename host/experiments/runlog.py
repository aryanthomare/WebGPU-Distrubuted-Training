"""M11 run log: runs/<time>-<name>/ with config.json, events.jsonl, checkpoints/, and the per-sample and per-step
lists in samples.bin (int32) and losses.bin (float32), little-endian, appended in order. Events point into them with
samples_at / losses_at = [offset, count] in elements. One background thread writes everything in order, so logging
never waits for the disk; flush() and close() wait for it (docs/assumptions.md, "Compact run log")."""
import json
import os
import queue
import subprocess
import threading
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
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


def _drop_torn_line(path: Path) -> None:
    """Cut off a last line without its newline (left by a crash), so the next event starts on a line of its own."""
    with open(path, "r+b") as f:
        whole = sum(len(line) for line in f if line.endswith(b"\n"))
        f.truncate(whole)


def _write_whole(path: Path, data: bytes) -> None:
    """Write a file so that a crash or power loss leaves the old one or the new one, never part of it."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())  # else a power loss can keep the rename but lose the data
    os.replace(tmp, path)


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
        if (self.dir / "events.jsonl").exists():
            _drop_torn_line(self.dir / "events.jsonl")
        self._events = open(self.dir / "events.jsonl", "ab")
        self._samples = open(self.dir / "samples.bin", "ab")
        self._losses = open(self.dir / "losses.bin", "ab")
        # offsets in elements, counted here (the caller's thread); a reopened run continues after what is there.
        # A crash or a full disk can leave part of an element at the end: pad it out so offsets stay aligned.
        for f in (self._samples, self._losses):
            f.write(bytes(1) * (-f.tell() % 4))
        self._n_samples = self._samples.tell() // 4
        self._n_losses = self._losses.tell() // 4
        self._closed = False
        self._error: BaseException | None = None
        self._queue: queue.Queue = queue.Queue()
        self._writer = threading.Thread(target=self._drain, name="runlog-writer", daemon=True)
        self._writer.start()
        self.listeners: list = []  # called with each event dict as it is logged (terminal, dashboards)

    def event(self, kind: str, *, samples=None, losses=None, **fields) -> None:
        """Log one event. samples (indices) and losses (per step) go to the binary files; the event points at them."""
        if self._closed:  # the run has ended; devices disconnecting afterwards aren't part of it
            return
        self._raise_error()
        e = {"event": kind, "t": round(time.time(), 3), **fields}
        items = []
        if samples is not None:
            data = torch.as_tensor(samples).numpy().astype("<i4").tobytes()
            e |= {"n_samples": len(data) // 4, "samples_at": [self._n_samples, len(data) // 4]}
            self._n_samples += len(data) // 4
            items.append((self._samples, data))
        if losses is not None:
            data = np.asarray(losses, dtype="<f4").tobytes()
            e |= {"n_losses": len(losses), "first_loss": losses[0] if losses else None,
                  "last_loss": losses[-1] if losses else None, "losses_at": [self._n_losses, len(losses)]}
            self._n_losses += len(losses)
            items.append((self._losses, data))
        line = (json.dumps(e, allow_nan=False) + "\n").encode()  # here, so a NaN raises where it is logged
        for item in [*items, (self._events, line)]:  # a list's bytes before the event that points at them
            self._queue.put(item)
        for listener in self.listeners:
            listener(e)

    def _write(self, f, data: bytes) -> None:
        f.write(data)
        f.flush()

    def _drain(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                if self._error is None:  # after a failure nothing more is written; the error is raised to the caller
                    self._write(*item)
            except BaseException as err:  # noqa: BLE001 - handed to the caller's thread
                self._error = err
            finally:
                self._queue.task_done()

    def _raise_error(self) -> None:
        if self._error is not None:
            raise self._error

    def flush(self) -> None:
        """Return once everything logged so far is on disk (raises a write error from the background thread)."""
        if not self._closed:
            self._queue.join()
        self._raise_error()

    def checkpoint(self, rnd: int, weights: dict[str, torch.Tensor], state: dict,
                   optimizer: dict[str, torch.Tensor] | None = None) -> None:
        """optimizer: the server optimizer's state (fedopt), saved as opt-round-NNNNN.wgts when there is any."""
        self.flush()  # a checkpoint on disk means every event before it is too (resume and replay rely on it)
        ckpt = self.dir / "checkpoints"
        _write_whole(ckpt / f"round-{rnd:05d}.wgts", encode_tensor_set(weights))
        if optimizer:  # before the .json, which marks the checkpoint complete
            _write_whole(ckpt / f"opt-round-{rnd:05d}.wgts", encode_tensor_set(optimizer))
        _write_whole(ckpt / f"round-{rnd:05d}.json", (json.dumps(state) + "\n").encode())

    def best(self, rnd: int, weights: dict[str, torch.Tensor], info: dict) -> None:
        """The best round so far: weights as best-NNNNN.wgts, then best.json naming the round (each replaced whole),
        then the older best weights go, so best.json always names weights that are on disk."""
        self.flush()
        ckpt = self.dir / "checkpoints"
        name = f"best-{rnd:05d}.wgts"
        _write_whole(ckpt / name, encode_tensor_set(weights))
        _write_whole(ckpt / "best.json", (json.dumps({"round": rnd, **info}) + "\n").encode())
        for old in ckpt.glob("best-*.wgts"):
            if old.name != name:
                old.unlink()

    @staticmethod
    def read_best(run_dir: Path) -> tuple[int, dict[str, torch.Tensor], dict] | None:
        """(round, weights, info) of a run folder's best round; None for a run without one (made before it was kept)."""
        ckpt = Path(run_dir) / "checkpoints"
        if not (ckpt / "best.json").exists():
            return None
        info = json.loads((ckpt / "best.json").read_text(encoding="utf-8"))
        weights = ckpt / f"best-{info['round']:05d}.wgts"
        if not weights.exists():
            return None
        return info["round"], decode_tensor_set(weights.read_bytes()), info

    def latest_checkpoint(self) -> tuple[int, dict[str, torch.Tensor], dict] | None:
        return RunLog.read_latest_checkpoint(self.dir)

    @staticmethod
    def read_latest_checkpoint(run_dir: Path) -> tuple[int, dict[str, torch.Tensor], dict] | None:
        """(round, weights, state) of a run folder's latest complete checkpoint, without opening the run."""
        found = sorted((Path(run_dir) / "checkpoints").glob("round-*.json"))
        if not found:
            return None
        stem = found[-1].with_suffix("")
        return (int(stem.name.split("-")[1]), decode_tensor_set(stem.with_suffix(".wgts").read_bytes()),
                json.loads(found[-1].read_text(encoding="utf-8")))

    def close(self) -> None:
        """Wait for everything queued, stop the writer and close the files; raises a write error if there was one."""
        if self._closed:
            return
        self._closed = True
        self._queue.put(None)
        self._writer.join()
        for f in (self._events, self._samples, self._losses):
            f.close()
        self._raise_error()


def _load(run_dir: Path, event: dict, name: str, file: str, dtype: str) -> list:
    if name in event:  # a log from before build step 5e
        return list(event[name])
    offset, count = event[f"{name}_at"]
    with open(Path(run_dir) / file, "rb") as f:
        f.seek(offset * 4)
        return np.frombuffer(f.read(count * 4), dtype=dtype).tolist()


def load_optimizer(run_dir: Path, rnd: int) -> dict[str, torch.Tensor]:
    """The server optimizer state saved with round rnd's checkpoint; {} if none (FedAvg, earlier runs)."""
    f = Path(run_dir) / "checkpoints" / f"opt-round-{rnd:05d}.wgts"
    return decode_tensor_set(f.read_bytes()) if f.exists() else {}


def load_samples(run_dir: Path, event: dict) -> list[int]:
    """A probe or job event's sample indices (from samples.bin, or the event itself in an older log)."""
    return _load(run_dir, event, "samples", "samples.bin", "<i4")


def load_losses(run_dir: Path, event: dict) -> list[float]:
    """A result event's per-step losses (from losses.bin, or the event itself in an older log)."""
    return _load(run_dir, event, "losses", "losses.bin", "<f4")
