# Learning-Rate Schedule Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** a sync run can decay its learning rate over the run (warm-up, then cosine down to `lr_min`). This gets
Baby GPT below the ~1.36 test loss where a constant `lr = 1e-3` stalls.

**Architecture:**
- `host/experiments/config.py` gets three `[train]` keys and `lr_at(cfg, round) -> float`.
- The sync engine sends `{"lr": lr_at(cfg, r)}` for round r, and uses the same value in its quick and full checks.
- `replay` uses the same value per round.
- `round_start` events carry `lr`.
- Host only: `lr` is already a per-job input (spec/protocol.md, `hyper`), so there is no device, IR or protocol change.

**Tech Stack:** Python 3.14, pytest.

**Spec:** the in-chat design approved 2026-11-12 (no spec file: a bounded config option). Evidence: run
20261112-001450 (Baby GPT, 100 rounds, constant lr): test loss 1.391 at round 10, 1.368 at 30, 1.360 at 100.

## Global Constraints

- **Branch:** `lr-schedule` from `main`.
- **Commits:** commit after each task; every message ends with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Don't push, don't merge.
- **Config keys,** all in `[train]`:
  - `lr_schedule`: `"constant"` (the default, today's behaviour) or `"cosine"`;
  - `lr_min`: a float, default `lr / 10`;
  - `lr_warmup`: rounds, an integer ≥ 0, default 0.
  - `lr_min` and `lr_warmup` are refused unless `lr_schedule = "cosine"`.
  - `cosine` is refused with `mode = "async"` (sync only for now: async versions don't map to a fixed horizon).
- **`lr_at(cfg, r)` for round r = 1..max_rounds** (W = lr_warmup, R = max_rounds):
  - constant: `cfg.lr`;
  - cosine, r ≤ W: `lr * r / W`;
  - cosine, r > W: `lr_min + 0.5 * (lr - lr_min) * (1 + cos(pi * p))`, with `p = min(1, (r - W - 1) / max(1, R - W - 1))`.
  - So the first round after warm-up runs at `lr` and round R at `lr_min`.
- **Old run folders** (their config.json has no schedule keys) replay exactly as before.

## Review Focus

1. **A resumed run** (`resume_from`) must continue the schedule at its checkpoint round, not restart it: Task 2 resume test.
2. **Verification** (quick and full checks) must replay with the round's lr, or every check fails once lr moves:
   Task 2 runs a cosine run and asserts every `verify` event is `ok`.
3. **`max_rounds` = 1 or `lr_warmup` ≥ `max_rounds`:** no division by zero; lr stays ≤ `lr`: Task 1 test.
4. **A config with `lr_min > lr`** is a typo: refused: Task 1 test.
5. **The dashboard and `replay` with an older run folder:** an extra `lr` field on `round_start` must not break either:
   existing `tests/host/test_dashboard.py` and `test_replay_accepts_config_without_newer_fields`.

---

### Task 1: Config keys and `lr_at`

**Files:**
- Modify: `host/experiments/config.py` (`RunConfig` fields, `SECTIONS["train"]`, `lr_at`, a check called from
  `load_config`)
- Test: `tests/host/test_experiments.py`

**Interfaces:**
- Produces: `lr_at(cfg: RunConfig, r: int) -> float`; `RunConfig.lr_schedule: str = "constant"`,
  `lr_min: float | None = None`, `lr_warmup: int = 0`.

- [ ] **Step 1: Write the failing tests:**

```python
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
    for train in ['lr_schedule = "step"', 'lr_min = 1e-4', 'lr_warmup = 2',
                  'lr_schedule = "cosine"\nlr = 1e-3\nlr_min = 1e-2', 'lr_schedule = "cosine"\nlr_warmup = -1']:
        p = tmp_path / "c.toml"
        p.write_text(f'model = "spiral"\n[train]\n{train}\n')
        with pytest.raises(ValueError):
            load_config(p)
    p.write_text('model = "spiral"\n[train]\nlr_schedule = "cosine"\n[rounds]\nmode = "async"\n')
    with pytest.raises(ValueError, match="sync"):
        load_config(p)
```

- [ ] **Step 2: Run** `python -m pytest -q -p no:logging tests/host/test_experiments.py`. Expected: FAIL
  (`lr_at` can't be imported).
- [ ] **Step 3: Implement** per Global Constraints.
- [ ] **Step 4: Run** the same. Expected: PASS.
- [ ] **Step 5: Commit:** `feat(host): lr_schedule = "cosine" (warm-up, then cosine to lr_min) in [train]`.

### Task 2: The sync engine and replay use it

**Files:**
- Modify: `host/coordinator/engine.py` (`_round`'s `hyper`, `_full_check`'s `hyper`, `round_start` gets `lr`),
  `host/experiments/replay.py` (`replay`: the per-round `hyper`)
- Test: `tests/host/test_engine.py`

**Interfaces:**
- Consumes: Task 1's `lr_at`.

- [ ] **Step 1: Write the failing tests:**
  - `test_cosine_lr_reaches_devices_checks_and_replay(tmp_path)`:
    - `replace(BASE, max_rounds=4, lr=0.1, lr_schedule="cosine", lr_min=0.01, lr_warmup=1, min_devices=1)`, with
      `verify_every=1`;
    - `round_start` events' `lr` == `[lr_at(cfg, r) for r in 1..4]`;
    - every `verify` event is `ok`;
    - `replay(s.run_dir)` equals `c.weights` exactly.
  - `test_cosine_resume_continues_the_schedule(tmp_path)`: the `CrashingDevice` pattern of
    `test_fedopt_crash_resume_replay`, with the cosine config:
    - the resumed run's `round_start` `lr` values for the redone rounds equal `lr_at` of those rounds;
    - its final weights equal an uninterrupted run's.
- [ ] **Step 2: Run** `python -m pytest -q -p no:logging tests/host/test_engine.py -k cosine`. Expected: FAIL
  (no `lr` on `round_start`).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `python -m pytest -q -p no:logging`. Expected: all pass.
- [ ] **Step 5: Commit:** `feat(host): the sync engine, its checks and replay use the round's scheduled lr`.

### Task 3: Simulate, then train on the LAN, and record

**Files:**
- Modify: `configs/nanogpt-baby-lan.toml` (only if the LAN run wins: a commented `lr_schedule` line, or the
  schedule on), `docs/benchmarks.md` (new section "Learning-rate schedule"), `CLAUDE.md` (one line under Run),
  `docs/assumptions.md` (Decided: the lr schedule option, approved 2026-11-12), `docs/plans.md` (checklist)

- [ ] **Step 1: Simulate** with `host.experiments.compare.compare_modes(cfg, profile, runs_root, buffers=())` (sync
  only):
  - profile: `rtx5080`, `m4` and `iphone` from `LAN`;
  - Baby GPT LAN settings, `target_seconds = 2.0`, `max_rounds = 40`, `target_loss = 0`;
  - runs: constant lr, then cosine (`lr_min = 1e-4`, `lr_warmup = 2`);
  - record each run's final test loss and accuracy.
- [ ] **Step 2: LAN run:**
  - the 100-round config of run 20261112-001450 (`min_devices = 3`, `target_loss = 1.2`, `max_rounds = 100`), plus
    `lr_schedule = "cosine"`, `lr_min = 1e-4`, `lr_warmup = 2`;
  - PC and Mac via `join.js`, iPhone in Chrome;
  - compare the loss at rounds 10/30/60/100 with the constant run.
- [ ] **Step 3: Write it up** in the files above; then
  `python -m host.experiments.sample <run dir>`.
- [ ] **Step 4: Commit:** `docs: learning-rate schedule, simulated and on the LAN`.
