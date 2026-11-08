# Build Step 3a: Round Engine (M7 core + M10 host half + M11) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run complete federated-training runs in one Python process: simulated devices train with M3, and the host samples data, sizes each device's chunk from measured speed, averages results, evaluates, logs every event, checkpoints, and can replay a run.

**Architecture:** Small focused modules under `host/`. `data.py` (sample pool), `coordinator/sizing.py`, `coordinator/strategy.py`, `coordinator/evaluate.py`, `coordinator/sim.py` (simulated devices) and `coordinator/engine.py` (the round loop and run lifecycle) make up the coordinator; `experiments/config.py`, `experiments/runlog.py` and `experiments/replay.py` make up M11. Simulated devices report *simulated* seconds (fixed cost + cost per sample), so runs are deterministic and fast. 3b later swaps them for devices over the network without changing the engine.

**Tech Stack:** Python 3.14, torch 2.13.0, stdlib `tomllib`, pytest. No new dependencies.

**Spec:** decisions in [docs/assumptions.md](../../assumptions.md) (round cycle, sizing model, averaging, lifecycle, evaluation, reproducibility, run logs); [spec/encoding.md](../../../spec/encoding.md) for checkpoints; M2/M3 interfaces in `host/exporter`, `host/interp`.

## Global Constraints

- **Round cycle:** probe (one batch of B samples, real training) → size → train (chunk continues from the probe weights) → average. Re-measured every round, with no smoothing.
- **Sizing model:** a device's round time = fixed + per_sample × samples. It's fitted from the probe (B samples) and that device's previous chunk. In the first round (no previous chunk), fixed = 0 and per_sample = probe_seconds ÷ B. The chunk fills the time left after the probe, so the whole round hits the target: chunk rows = floor((target − probe_seconds − fixed) ÷ per_sample), rounded down to a multiple of B, at least B, at most `MAX_STEPS` × B (65536 × B, matching `device/data.js`).
- **Timing override (deterministic mode):** when enabled, sizing uses the configured `fixed_s` and `per_sample_s` instead of measurements.
- **Averaging:** federated averaging weighted by samples trained (probe + chunk), summed in device-ID order, after every device still in the round has reported.
- **Data:** a fixed train/test split by seed; training samples are drawn without replacement until every sample has been served (one epoch); a dropped device's samples go back to the pool and are served next.
- **Deadline:** a device whose simulated probe + train seconds exceed `deadline_factor × target_seconds` is dropped from the round, the same as a disconnect.
- **Lifecycle:** start when at least `min_devices` are active; pause (no round) when fewer; stop on `max_rounds`, `target_accuracy` (if > 0) or `stop()`. The current round finishes before stopping; a final checkpoint is always written.
- **Checkpoints** every `checkpoint_every` rounds and at stop: weights as a tensor set plus state JSON (round, epoch, pool order).
- **Run folder:** `runs/<YYYYmmdd-HHMMSS>-<name>/` with `config.json`, `events.jsonl` (one JSON object per line, written and flushed as it happens) and `checkpoints/`.
- **Test-set evaluation** after every round, using the real `nn.Module` with the global weights (`torch.func.functional_call`).

## Review Focus

1. **Epoch boundary:** `take(n)` when fewer than n samples remain must finish the current epoch, then continue into a new reshuffled one, with no repeats within an epoch and no losses. Task 1.
2. **Dropped device mid-round:** its probe and chunk samples return to the pool and are served next; averaging uses only the devices that reported. Task 6.
3. **Every device dropped in a round:** the global weights stay unchanged, and the run carries on (or pauses). No division by zero in averaging. Tasks 3 and 6.
4. **Sizing edge cases:** per-sample cost ≤ 0 from a noisy fit, and target − fixed ≤ 0 (a slow device). Both must still give a valid chunk (at least B, at most MAX_STEPS × B), never NaN or negative. Task 2.
5. **Resume:** resuming from a checkpoint continues with the same pool order and round number, so a stopped-and-resumed run equals an uninterrupted one in deterministic mode. Task 7.

---

## File structure

```
host/data.py                      split_train_test, SamplePool                         (Task 1)
host/coordinator/__init__.py
host/coordinator/sizing.py        fit_timing, chunk_rows, MAX_STEPS                   (Task 2)
host/coordinator/strategy.py      Result, FedAvg                                       (Task 3)
host/coordinator/evaluate.py      evaluate                                             (Task 3)
host/coordinator/sim.py           ProbeResult, TrainResult, DeviceDropped, SimDevice    (Task 4)
host/experiments/__init__.py
host/experiments/config.py        RunConfig, load_config                               (Task 5)
host/experiments/runlog.py        RunLog                                               (Task 5)
host/coordinator/engine.py        Coordinator, RunSummary                              (Tasks 6–7)
host/experiments/replay.py        replay                                               (Task 7)
host/models/__init__.py           + MODELS registry: name -> (model_fn, loss_fn, data_fn) (Task 5)
configs/spiral-sim.toml           example run config                                   (Task 5)
tests/host/test_data.py, test_sizing.py, test_strategy.py, test_sim.py, test_experiments.py, test_engine.py
```

---

### Task 1: M10 host half: train/test split and the sample pool

**Files:** Create `host/data.py`, `tests/host/test_data.py`.

**Interfaces:**
- `split_train_test(n: int, test_fraction: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]`: train and test index tensors (int64), disjoint, together covering `0..n-1`; test size `round(n × test_fraction)`.
- `class SamplePool(indices: torch.Tensor, seed: int)`, with these methods:
  - `take(n: int) -> torch.Tensor`: the next n training indices. n may exceed the pool size; `take` keeps crossing into new epochs.
  - `give_back(idx: torch.Tensor) -> None`: returned indices are served first, before the rest of the current order.
  - `epoch: int`: starts at 0 and counts completed epochs.
  - `state() -> dict` and `SamplePool.from_state(indices, seed, state)`, for checkpoints.

  The epoch-e order is `indices[randperm(len, generator=Generator().manual_seed(seed + e))]`.

- [ ] **Step 1: Write failing tests:**
  - `test_split_is_disjoint_and_complete`: `split_train_test(900, 0.2, 0)` gives sizes 720/180, disjoint, union = 0..899, the same on a second call.
  - `test_take_serves_each_sample_once_per_epoch`: a pool over 720 indices. Taking 100, 7 times (700), then 40 (crossing into epoch 1). The first 720 served are a permutation of the pool with no repeats, and `epoch == 1` after the crossing.
  - `test_take_larger_than_pool`: `take(1500)` from a 720-index pool returns 1500 indices, with `epoch == 2` and each index appearing at most 3 times.
  - `test_give_back_is_served_next`: `a = take(16)`, `give_back(a[8:])`, then `take(8)` equals `a[8:]`.
  - `test_state_round_trip`: take, give back, `state()` → `from_state` → the next 50 taken are identical from both pools.
- [ ] **Step 2: Run to verify they fail.** Run: `python -m pytest tests/host/test_data.py -q -p no:logging`. Expected: `ModuleNotFoundError`.
- [ ] **Step 3: Implement** `host/data.py`. The pool state is the remaining order (given-back samples first) plus `epoch`.
- [ ] **Step 4: Run to verify they pass.**
- [ ] **Step 5: Commit** `feat(host): train/test split and sample pool (M10 host half)`.

---

### Task 2: Sizing

**Files:** Create `host/coordinator/__init__.py`, `host/coordinator/sizing.py`, `tests/host/test_sizing.py`.

**Interfaces:**
- `MAX_STEPS = 65536`.
- `fit_timing(probe: tuple[int, float], chunk: tuple[int, float] | None) -> tuple[float, float]`: each argument is `(samples, seconds)`; returns `(fixed_s, per_sample_s)`.
  - With `chunk` None: `(0.0, probe_s / probe_n)`.
  - Otherwise, the line through both points: `per = (chunk_s − probe_s) / (chunk_n − probe_n)` and `fixed = probe_s − per × probe_n`.
  - If the two sample counts are equal, or `per <= 0`, fall back to `(0.0, max(probe_s, chunk_s) / max(probe_n, chunk_n))`. `fixed` is clamped to `>= 0`.
- `chunk_rows(fixed_s: float, per_sample_s: float, target_s: float, batch: int) -> int`: `floor((target_s − fixed_s) / per_sample_s)` rounded down to a multiple of `batch`, clamped to `[batch, MAX_STEPS × batch]`. A non-positive or NaN result gives `batch`.

- [ ] **Step 1: Write failing tests:**
  - `test_first_round_uses_probe_only`: `fit_timing((8, 0.08), None) == (0.0, 0.01)`.
  - `test_fit_recovers_fixed_and_per_sample`: the points `(8, 0.05 + 8e-3)` and `(320, 0.05 + 320e-3)` give `(0.05, 1e-3)` within 1e-9.
  - `test_fit_falls_back_on_bad_slope` (Review Focus 4): `(8, 0.5)` and `(320, 0.4)` give `fixed == 0` and `per > 0`.
  - `test_chunk_rows_hits_target`: `chunk_rows(0.05, 1e-3, 2.0, 8) == 1944`.
  - `test_chunk_rows_clamps` (Review Focus 4): `chunk_rows(3.0, 1e-3, 2.0, 8) == 8`; `chunk_rows(0, 1e-12, 2.0, 8) == 65536 * 8`; `chunk_rows(0, 0.0, 2.0, 8) == 8`.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify they pass.**
- [ ] **Step 5: Commit** `feat(host): chunk sizing from probe and previous chunk timings`.

---

### Task 3: Federated averaging and evaluation

**Files:** Create `host/coordinator/strategy.py`, `host/coordinator/evaluate.py`, `tests/host/test_strategy.py`.

**Interfaces:**
- `@dataclass Result: device_id: str; weights: dict[str, Tensor]; samples: int; losses: list[float]`.
- `class FedAvg: name = "fedavg"`, with `combine(global_weights: dict[str, Tensor], results: list[Result]) -> dict[str, Tensor]`. It returns the samples-weighted mean, summed in `device_id` order, keyed and ordered like `global_weights`. With no results, it returns `global_weights` unchanged (Review Focus 3). Strategies are looked up by name: `STRATEGIES = {"fedavg": FedAvg}`.
- `evaluate(model: nn.Module, loss_fn, weights: dict[str, Tensor], x: Tensor, y: Tensor) -> dict`: returns `{"loss": float, "accuracy": float}` via `torch.func.functional_call` under `torch.no_grad()`, with accuracy = mean of `argmax(logits, 1) == y`.

- [ ] **Step 1: Write failing tests:**
  - `test_weighted_mean`: two results with `{"w": [0.0]}` × 300 samples and `{"w": [4.0]}` × 100 → `[1.0]`.
  - `test_order_independent`: the same results in reversed list order give a bit-identical result (`torch.equal`).
  - `test_no_results_keeps_weights`: `combine(g, [])` is equal to `g`.
  - `test_evaluate_spiral`: the spiral MLP with fixture `weights.wgts` on `make_spiral()` gives `0 <= accuracy <= 1` and a finite loss. With weights that make the logits favour class 0 (all weights 0, `2.bias = [5, 0, 0]`), accuracy equals the fraction of class-0 labels.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify they pass.**
- [ ] **Step 5: Commit** `feat(host): federated averaging strategy and test-set evaluation`.

---

### Task 4: Simulated devices

**Files:** Create `host/coordinator/sim.py`, `tests/host/test_sim.py`.

**Interfaces:**
- `@dataclass ProbeResult: loss: float; seconds: float`
- `@dataclass TrainResult: weights: dict[str, Tensor]; losses: list[float]; samples: int; seconds: float`. Here `samples` is probe + chunk.
- `class DeviceDropped(Exception)`.
- `class SimDevice(device_id: str, fixed_s: float, per_sample_s: float, drop_rounds: set[int] = frozenset())`:
  - `probe(round: int, ir: dict, weights: dict, batch: dict, hyper: dict) -> ProbeResult`: runs M3 `run_chunk` from `weights` and keeps the resulting weights. `seconds = fixed_s + per_sample_s × B`.
  - `train(round: int, chunk: dict, hyper: dict) -> TrainResult`: continues from the probe weights. `seconds = fixed_s + per_sample_s × chunk_rows`.
  - Raises `DeviceDropped` from `probe` when `round in drop_rounds`. Also has `drop_phase: str = "probe"` (`"probe"` or `"train"`), which controls where it drops.

- [ ] **Step 1: Write failing tests** (using `fixtures/ir/spiral_mlp`):
  - `test_probe_then_train_matches_m3`: probe on `probe.wgts`, then train on `chunk.wgts` gives losses and weights equal (`torch.equal`) to M3's `run_chunk` probe-then-chunk. `samples == 48`.
  - `test_simulated_seconds`: `SimDevice("a", 0.05, 1e-3)` gives probe seconds `0.058` and train seconds `0.09` for 40 rows.
  - `test_drops_on_configured_round`: `drop_rounds={2}` raises `DeviceDropped` on `probe(2, ...)` only. With `drop_phase="train"`, it raises from `train` instead.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify they pass.**
- [ ] **Step 5: Commit** `feat(host): simulated devices that train with M3`.

---

### Task 5: Run config, model registry, run log

**Files:** Create `host/experiments/__init__.py`, `host/experiments/config.py`, `host/experiments/runlog.py`, `configs/spiral-sim.toml`, `tests/host/test_experiments.py`; modify `host/models/__init__.py`.

**Interfaces:**
- `MODELS = {"spiral": (spiral_mlp, spiral_loss, make_spiral)}` in `host/models/__init__.py`.
- `@dataclass(frozen=True) RunConfig`. Every field has a default, and `configs/spiral-sim.toml` sets them all:
  - `name: str = "run"`, `seed: int = 0`, `model: str = "spiral"`
  - `test_fraction: float = 0.2`, `batch_size: int = 8`, `lr: float = 0.1`, `strategy: str = "fedavg"`
  - `target_seconds: float = 2.0`, `deadline_factor: float = 3.0`, `min_devices: int = 2`, `max_rounds: int = 200`, `target_accuracy: float = 0.0`, `checkpoint_every: int = 10`
  - `timing_override: bool = False`, `fixed_s: float = 0.05`, `per_sample_s: float = 0.001`
- `load_config(path: Path) -> RunConfig`. The TOML has sections `[data]`, `[train]`, `[rounds]` and `[timing_override]` (keys as above, flattened). Unknown keys raise `ValueError` naming the key. So do unknown `model`/`strategy` names.
- `class RunLog(root: Path, cfg: RunConfig)`:
  - creates `root/<YYYYmmdd-HHMMSS>-<name>/` (with a `-2`, `-3`, … suffix if it already exists) and `checkpoints/`, and writes `config.json` = `asdict(cfg) | {"torch_version", "git_commit" (`git rev-parse HEAD` or `null`)}`
  - `event(kind: str, **fields)` appends `{"event": kind, **fields}` as one line and flushes
  - `checkpoint(round: int, weights, state: dict)` writes `checkpoints/round-<round:05d>.wgts` and `.json`
  - `latest_checkpoint() -> tuple[int, dict, dict] | None`
  - `.dir: Path`

- [ ] **Step 1: Write failing tests:**
  - `test_load_example_config`: `load_config(Path("configs/spiral-sim.toml"))` has `name == "spiral-sim"`, `batch_size == 8`, `target_seconds == 2.0`.
  - `test_unknown_key_is_refused`: a TOML file with `[train] lrr = 0.1` → `ValueError` matching `lrr`.
  - `test_runlog_writes_folder_events_and_checkpoints(tmp_path)`:
    - `config.json` has `torch_version` and the config fields
    - two `event` calls give two parseable lines in order
    - `checkpoint(10, weights, {"round": 10})` then `latest_checkpoint()` returns round 10 with equal weights
    - a second `RunLog` in the same second gets a different folder
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify they pass.**
- [ ] **Step 5: Commit** `feat(host): run config (TOML), model registry and run log (M11)`.

---

### Task 6: The coordinator: rounds, sizing, dropouts, lifecycle

**Files:** Create `host/coordinator/engine.py`, `tests/host/test_engine.py`.

**Interfaces:**
- `@dataclass RunSummary: rounds: int; accuracy: float; loss: float; stopped_by: str; run_dir: Path`. `stopped_by` is one of `"max_rounds"`, `"target_accuracy"`, `"stop"` or `"no_devices"`.
- `class Coordinator(cfg: RunConfig, devices: list, runs_root: Path)`:
  - `run() -> RunSummary`
  - `stop()`: the current round finishes, then the run stops
  - `join(device)`: takes part from the next round
  - `.weights` (the current global weights)

  On construction it builds the model from `MODELS[cfg.model]`, exports it with M2 using one batch, splits the data (`split_train_test`), and makes the `SamplePool` and the `RunLog`.

  Each round:
  1. Log `round_start` with `round`, `epoch` and `devices`.
  2. For each active device in ID order: take B samples, call `probe`, and log `probe` with `device`, `samples` (index list), `loss` and `seconds`.
  3. Fit timing (or apply the override) and compute `chunk_rows(fixed, per_sample, target_seconds − probe_seconds, B)`. Take that many samples, call `train`, and log `job` with `device`, `samples` and `steps`, then `result` with `device`, `samples_trained`, `losses` and `seconds`.
  4. A `DeviceDropped`, or a device whose probe + train seconds exceed the deadline, gets `give_back` of its probe and chunk samples and is logged as `dropped` with `device`, `reason` and `phase`. A dropped device leaves the active set until it calls `join` again.
  5. Combine with the strategy, then `evaluate`, and log `eval` with `round`, `accuracy` and `loss`.
  6. Checkpoint every `checkpoint_every` rounds (logged as `checkpoint`).

  If fewer than `min_devices` are active, there's no round: log `paused` and stop with `"no_devices"`. In 3a nothing can rejoin mid-run, so pausing ends the run. 3b keeps waiting instead. `run_start` and `run_end` events bracket the run, and the final checkpoint is always written.

- [ ] **Step 1: Write failing tests** (with a config fixture: spiral, `target_seconds=0.3` to keep M3 runs short, `max_rounds=3`, `checkpoint_every=2`, the log under `tmp_path`; default devices `SimDevice("a", 0.05, 1e-3)` and `SimDevice("b", 0.05, 1e-3)`):
  - `test_runs_rounds_and_logs`: two `SimDevice`s → `rounds == 3` and `stopped_by == "max_rounds"`. `events.jsonl` has `run_start`, 3 × `round_start`/`eval`, 6 × `probe`/`job`/`result`, and `run_end`, with checkpoints for rounds 2 and 3.
  - `test_sizing_evens_round_times` (PoC criterion 3): a fast `SimDevice("fast", 0.02, 5e-4)` and a slow `SimDevice("slow", 0.1, 2e-3)`, `max_rounds=4`. From round 2, each round's probe + train seconds for the two devices are within 20% of each other, and the fast device trains more samples.
  - `test_dropped_device_samples_return` (Review Focus 2): `drop_rounds={2}` with `drop_phase="train"` on one device. That device's round-2 probe + chunk indices are the first indices served in round 3, its result is absent from round 2, and round 2's average equals the other device's weights alone.
  - `test_everyone_dropped_keeps_weights` (Review Focus 3): both devices drop in round 2 → round 2's weights equal round 1's. The run then stops with `"no_devices"`, with no exception.
  - `test_deadline_drops_slow_device`: `deadline_factor=0.01` → every device is dropped with `reason == "deadline"`.
  - `test_target_accuracy_and_stop`: `target_accuracy=0.01` → `stopped_by == "target_accuracy"` after round 1. A device whose `train` calls `coordinator.stop()` → `stopped_by == "stop"` after that round finishes.
  - `test_training_improves_accuracy` (with `timing_override=True`, `target_seconds=0.3`, `lr=0.5`, `max_rounds=30`, 2 devices): the final accuracy > the round-1 accuracy + 0.2, and the final loss < the round-1 loss.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify they pass.** If `test_training_improves_accuracy` misses its bar, don't change the sizing or averaging code to meet it. Record the measured accuracy in the ledger and raise `max_rounds` in the test only.
- [ ] **Step 5: Commit** `feat(host): coordinator round engine with sizing, dropouts and lifecycle (M7 core)`.

---

### Task 7: Checkpoints, resume, replay

**Files:** Modify `host/coordinator/engine.py`; create `host/experiments/replay.py`; extend `tests/host/test_engine.py`; update `docs/plans.md` status.

**Interfaces:**
- `Coordinator(..., resume_from: Path | None = None)` loads the latest checkpoint in that run folder and continues into the same folder:
  - weights, round, `SamplePool.from_state`
  - appends `run_resumed` to `events.jsonl`
- `replay(run_dir: Path) -> dict[str, Tensor]` rebuilds the run from `config.json` and `events.jsonl` alone, then returns the final global weights. For each round it starts from the global weights. For each device with a `result` (in ID order), it runs M3 `run_chunk` on the logged probe indices, then on the logged chunk indices. It then combines with the configured strategy. Logged indices are into the full dataset.

- [ ] **Step 1: Write failing tests:**
  - `test_replay_reproduces_run`: a 3-round run with one dropout → `replay(run_dir)` equals the run's final weights (`torch.equal`).
  - `test_resume_equals_uninterrupted` (Review Focus 5): with `timing_override=True`, run A runs 4 rounds straight. Run B stops after round 2 via `stop()`, then resumes with `max_rounds=4`. The final weights are equal (`torch.equal`), and B's `events.jsonl` contains `run_resumed`.
- [ ] **Step 2: Run to verify they fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the whole Python suite.** Expected: all pass. Also run `npm test` in `device/` (unaffected, but the suite is the contract).
- [ ] **Step 5: Update** `docs/plans.md` Status with `- [x] Build step 3a: in-process round engine (M7 core, M10 host half, M11) with simulated devices`.
- [ ] **Step 6: Commit** `feat(host): checkpoint resume and run replay (M11); build step 3a complete`.
