# Server-side optimizers (fedopt) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A `fedopt` round strategy that treats `avg − global` as a pseudo-gradient and applies a server optimizer
step (sgd, momentum, adam, yogi), with its state saved in checkpoints, restored on resume/Continue and reproduced
by replay.

**Architecture:** `host/coordinator/strategy.py` gets a `FedOpt` class next to `FedAvg` and a `make_strategy(cfg)`
factory that resolves per-optimizer defaults and validates the config (the one place that knows the rules;
`load_config` calls it). Both strategies expose `state()` / `load_state()`. `RunLog.checkpoint` writes the state
as `checkpoints/opt-round-NNNNN.wgts` when there is any; a module function `load_optimizer` reads it back for the
engine (resume) and replay (per-round compare).

**Tech Stack:** Python 3.14, torch, pytest.

**Spec:** `docs/assumptions.md` → "Server-side optimizers (user confirmed 2026-11-08)".

## Global Constraints

- `Δ = avg − global`, where `avg` is FedAvg's weighted average (by samples, device-ID order), unchanged.
- `sgd`: `w += lr·Δ`. Default lr 1.0.
- `momentum`: `m = β·m + Δ; w += lr·m`. Defaults lr 1.0, β 0.9.
- `adam`: `m = β1·m + (1−β1)·Δ; v = β2·v + (1−β2)·Δ²; w += lr·m / (√v + τ)`, no bias correction.
- `yogi`: as adam, but `v = v − (1−β2)·Δ²·sign(v − Δ²)`.
- adam/yogi defaults: lr 0.01, β1 0.9, β2 0.99, τ 1e-3. State starts at `m = 0`, `v = τ²`.
- `[train]` keys: `strategy = "fedopt"`, `server_optimizer`, `server_lr`, `server_momentum`, `server_beta1`,
  `server_beta2`, `server_tau`. Unset keys take the chosen optimizer's defaults. `strategy = "fedavg"` stays the default.
- A round with no results takes no step: weights and optimizer state (and the step count) unchanged.
- State file: `checkpoints/opt-round-NNNNN.wgts` (tensor set); step count in the checkpoint JSON. Checkpoints
  without it load as before.
- Devices, protocol, live verification, dashboard: unchanged.

## Review Focus

- `fedopt` with no `server_optimizer`, an unknown optimizer, or a `server_*` key the chosen optimizer doesn't use
  (or any `server_*` key under `fedavg`): refused at config load with the key named, never silently ignored.
- Resume/Continue with a changed `server_*` setting: refused like any other changed training field.
- A resumed adam/yogi run must equal the uninterrupted run bit for bit (state round-trips through float32 files exactly).
- Replay of a run that crashed and resumed must run the optimizer continuously across the resume point.
- A round where every device dropped: no step, step count unchanged, `m`/`v` untouched.

---

### Task 1: FedOpt strategy, factory and config

**Files:**
- Modify: `host/coordinator/strategy.py`, `host/experiments/config.py`, `host/coordinator/engine.py:15,79`,
  `host/experiments/replay.py:10,23`, `tests/host/test_verify.py:76,165`
- Test: `tests/host/test_strategy.py`, `tests/host/test_experiments.py`

**Interfaces:**
- Produces:
  - `RunConfig` fields (all in `[train]`): `server_optimizer: str = ""`, `server_lr: float | None = None`,
    `server_momentum: float | None = None`, `server_beta1: float | None = None`, `server_beta2: float | None = None`,
    `server_tau: float | None = None`.
  - `OPTIMIZERS: dict[str, dict[str, float]]` = `{"sgd": {"lr": 1.0}, "momentum": {"lr": 1.0, "momentum": 0.9},
    "adam": {"lr": 0.01, "beta1": 0.9, "beta2": 0.99, "tau": 1e-3}, "yogi": <same as adam>}`.
  - `make_strategy(cfg: RunConfig) -> FedAvg | FedOpt`; raises `ValueError` naming the problem.
  - `FedOpt(optimizer: str, lr: float, momentum=0.9, beta1=0.9, beta2=0.99, tau=1e-3)` with
    `combine(global_weights, results) -> dict`, `steps: int`, `state() -> dict[str, Tensor]` (keys `m/<name>` and,
    for adam/yogi, `v/<name>`; `{}` before the first step), `load_state(tensors: dict[str, Tensor], steps: int)`.
  - `FedAvg.steps = 0`, `FedAvg.state() -> {}`, `FedAvg.load_state(tensors, steps)` (no-op).
  - `STRATEGIES = {"fedavg": FedAvg, "fedopt": FedOpt}` (names, for messages).

- [ ] **Step 1: Write the failing tests** in `tests/host/test_strategy.py` (reuse its `r()` helper;
  `g = {"w": torch.tensor([0.0])}`, a result at 1.0 gives Δ = 1):

```python
def opt(name, **kw):
    return make_strategy(replace(RunConfig(), strategy="fedopt", server_optimizer=name, **kw))

def test_sgd_scales_the_step():
    assert opt("sgd", server_lr=0.5).combine(g, [r("a", 1.0, 10)])["w"].item() == 0.5

def test_sgd_lr_1_is_fedavg():
    res = [r("a", 0.3, 7), r("b", 0.9, 3)]
    assert torch.allclose(opt("sgd").combine(g, res)["w"], FedAvg().combine(g, res)["w"], rtol=0, atol=1e-7)

def test_momentum_accumulates():                      # m=1, w=1; then Δ=1 again: m=1.9, w=2.9
    s = opt("momentum")
    w = s.combine(g, [r("a", 1.0, 1)])
    w = s.combine(w, [r("a", w["w"].item() + 1.0, 1)])
    assert w["w"].item() == pytest.approx(2.9, rel=1e-6) and s.steps == 2

@pytest.mark.parametrize("name, v", [("adam", 0.99 * 1e-6 + 0.01), ("yogi", 1e-6 + 0.01)])
def test_adaptive_first_step(name, v):                # m = 0.1; v from τ² = 1e-6
    w = opt(name).combine(g, [r("a", 1.0, 1)])["w"].item()
    assert w == pytest.approx(0.01 * 0.1 / (math.sqrt(v) + 1e-3), rel=1e-5)

def test_yogi_v_shrinks_gently():                    # v > Δ²: yogi takes off only (1−β2)·Δ², adam would take 1% of v
    s = opt("yogi"); s.combine(g, [r("a", 1.0, 1)])
    v1 = s.state()["v/w"].item()
    w = {"w": torch.tensor([5.0])}
    s.combine(w, [r("a", 5.001, 1)])                  # Δ² = 1e-6 < v1
    assert s.state()["v/w"].item() == pytest.approx(v1 - 0.01 * 1e-6 * 1, rel=1e-4)

def test_no_results_takes_no_step():
    s = opt("adam"); w = s.combine(g, [r("a", 1.0, 1)]); before = s.state()
    assert torch.equal(s.combine(w, [])["w"], w["w"]) and s.steps == 1
    assert all(torch.equal(before[k], s.state()[k]) for k in before)

def test_state_round_trip():
    a = opt("yogi"); w = a.combine(g, [r("a", 1.0, 1)])
    b = opt("yogi"); b.load_state(a.state(), a.steps)
    nxt = [r("a", 0.4, 1)]
    assert torch.equal(a.combine(w, nxt)["w"], b.combine(w, nxt)["w"]) and b.steps == 2

@pytest.mark.parametrize("kw, word", [
    ({"strategy": "fedopt"}, "server_optimizer"),
    ({"strategy": "fedopt", "server_optimizer": "lamb"}, "lamb"),
    ({"strategy": "fedopt", "server_optimizer": "sgd", "server_beta1": 0.9}, "server_beta1"),
    ({"server_lr": 0.5}, "server_lr"),                # fedavg takes no server_* keys
])
def test_bad_server_settings_are_refused(kw, word):
    with pytest.raises(ValueError, match=word):
        make_strategy(replace(RunConfig(), **kw))
```

  Also replace `assert STRATEGIES["fedavg"] is FedAvg` with `assert isinstance(make_strategy(RunConfig()), FedAvg)`.
  In `tests/host/test_experiments.py`, add `test_fedopt_config_loads` (a TOML with `[train] strategy = "fedopt"`,
  `server_optimizer = "adam"`, `server_lr = 0.03` loads with those values) and `test_bad_fedopt_config_is_refused`
  (`server_optimizer = "sgd"` + `server_tau = 1e-3` raises `ValueError` matching `server_tau`).

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest -q -p no:logging tests/host/test_strategy.py tests/host/test_experiments.py`
Expected: FAIL / errors on `make_strategy` import and unknown `server_*` fields.

- [ ] **Step 3: Implement**
  - `strategy.py`: `FedOpt.combine` computes `avg` with `FedAvg().combine` (no copy of the averaging), returns
    `dict(global_weights)` untouched when `results` is empty, lazily creates `m = zeros_like`, `v = full_like(τ²)`
    on the first step, `steps += 1`. `make_strategy` resolves `server_<key>` overrides onto `OPTIMIZERS[name]`;
    a set key outside the optimizer's defaults (map `momentum` ↔ `server_momentum`) is refused, as is any set
    `server_*` key (or a non-empty `server_optimizer`) when `strategy == "fedavg"`.
  - `config.py`: add the six fields, add their names to `SECTIONS["train"]`, and replace the strategy-name check with
    `make_strategy(cfg)` wrapped to prefix the path: `raise ValueError(f"{path}: {e}") from e`.
  - `engine.py:79` → `self.strategy = make_strategy(cfg)`; `replay.py:23` → `make_strategy(cfg)`;
    `test_verify.py:165` → `FedAvg().combine(...)`.

- [ ] **Step 4: Run the tests to verify they pass, then the whole host suite**

Run: `python -m pytest -q -p no:logging tests/host`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add host/coordinator/strategy.py host/experiments/config.py host/coordinator/engine.py host/experiments/replay.py tests/host
git commit -m "feat(strategy): fedopt server optimizers (sgd, momentum, adam, yogi) and their config keys"
```

### Task 2: Optimizer state in checkpoints; resume restores it

**Files:**
- Modify: `host/experiments/runlog.py:109-121`, `host/coordinator/engine.py:103-106,139-144`
- Test: `tests/host/test_engine.py`, `tests/host/test_runlog.py`

**Interfaces:**
- Consumes: `make_strategy`, `strategy.state()`, `strategy.steps`, `strategy.load_state()` (Task 1).
- Produces:
  - `RunLog.checkpoint(rnd, weights, state, optimizer: dict[str, Tensor] | None = None)`: writes
    `checkpoints/opt-round-{rnd:05d}.wgts` only when `optimizer` is non-empty, before the round's `.json`
    (the JSON is what marks a checkpoint complete).
  - `load_optimizer(run_dir: Path, rnd: int) -> dict[str, Tensor]` (module function in `runlog.py`): `{}` when the file is absent.
  - Checkpoint JSON gains `"server_steps": int` (the engine writes `self.strategy.steps`); resume reads it with
    `state.get("server_steps", 0)`.

- [ ] **Step 1: Write the failing tests**
  - `test_engine.py::test_fedopt_resume_equals_uninterrupted` — copy `test_resume_equals_uninterrupted` with
    `cfg = replace(BASE, timing_override=True, max_rounds=4, strategy="fedopt", server_optimizer="adam", server_lr=0.05)`;
    same `torch.equal` assertion on the final weights; also assert
    `(first.run_dir / "checkpoints" / "opt-round-00002.wgts").exists()`.
  - `test_engine.py::test_resume_refuses_changed_server_optimizer` — a fedopt adam run (`max_rounds=2`), then
    resume with `server_optimizer="yogi"` raises `ValueError` matching `server_optimizer`.
  - `test_engine.py::test_fedavg_writes_no_optimizer_file` — a BASE run: no `opt-round-*` file in `checkpoints/`.
  - `test_runlog.py::test_load_optimizer_missing_is_empty` — `load_optimizer(log.dir, 2) == {}` after a checkpoint
    written without `optimizer`; with `optimizer={"m/w": torch.ones(2)}` it reads back equal.

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest -q -p no:logging tests/host/test_engine.py tests/host/test_runlog.py -k "fedopt or optimizer"`
Expected: FAIL (resumed weights differ: state restarts at zero; `load_optimizer` missing).

- [ ] **Step 3: Implement** the `RunLog.checkpoint` parameter and `load_optimizer`; in `engine._checkpoint` pass
  `optimizer=self.strategy.state()` and put `server_steps` in `state`; on resume call
  `self.strategy.load_state(load_optimizer(resume_from, self.round), state.get("server_steps", 0))`.

- [ ] **Step 4: Run the host suite**

Run: `python -m pytest -q -p no:logging tests/host`
Expected: all pass (the restart tests cover Continue, which resumes through the same path).

- [ ] **Step 5: Commit**

```bash
git add host/experiments/runlog.py host/coordinator/engine.py tests/host
git commit -m "feat(checkpoint): save server optimizer state with each checkpoint; resume restores it"
```

### Task 3: Replay and compare run the optimizer; docs

**Files:**
- Modify: `host/experiments/replay.py`, `docs/plans.md`, `CLAUDE.md`, `docs/assumptions.md`
- Test: `tests/host/test_engine.py`

**Interfaces:**
- Consumes: `make_strategy` (Task 1), `load_optimizer`, `server_steps` in checkpoint JSON (Task 2).
- Produces: `replay(run_dir, upto=None, start_round=0, start_weights=None, start_state=None)`, where
  `start_state: tuple[dict[str, Tensor], int] | None` is loaded into the strategy before the first replayed round.

- [ ] **Step 1: Write the failing tests** in `test_engine.py`:
  - `test_fedopt_replay_reproduces_run` — `test_replay_reproduces_run` with `strategy="fedopt", server_optimizer="yogi"`
    (device b drops in round 2's train phase, so a round has one result); `torch.equal` on every weight.
  - `test_fedopt_crash_resume_replay` — `test_crash_resume_replay` with `strategy="fedopt", server_optimizer="momentum"`.
  - `test_fedopt_compare_per_round_is_exact` — a fedopt adam run with `checkpoint_every=1, max_rounds=3`; 
    `compare(run_dir)["per_round"]` has keys `"1","2","3"`, all values `== 0.0`.

- [ ] **Step 2: Run them to verify they fail**

Run: `python -m pytest -q -p no:logging tests/host/test_engine.py -k fedopt`
Expected: `test_fedopt_compare_per_round_is_exact` FAILS (rounds 2-3 replay from zero state). The other two may
already pass after Task 1, since a from-scratch replay runs the optimizer continuously; that is fine, they pin it.

- [ ] **Step 3: Implement** `start_state` in `replay`, and in `compare` pass
  `start_state=(load_optimizer(run_dir, r - 1), <server_steps from round-(r-1).json, default 0>)` when `r > 1`.

- [ ] **Step 4: Run both suites**

Run: `python -m pytest -q -p no:logging` then `npm test` in `device/`
Expected: all pass.

- [ ] **Step 5: Docs, then commit**
  - `docs/plans.md`: a checked status line "Server-side optimizers (fedopt: sgd, momentum, adam, yogi)".
  - `CLAUDE.md`: phase line adds "server-side optimizers (`strategy = "fedopt"`)".
  - `docs/assumptions.md` (Server-side optimizers): append "Built 2026-11-08; config refuses `server_*` keys the
    chosen optimizer doesn't use, and `fedopt` without `server_optimizer`."

```bash
git add host/experiments/replay.py tests/host docs CLAUDE.md
git commit -m "feat(replay): replay and per-round compare restore the server optimizer state; docs"
```
