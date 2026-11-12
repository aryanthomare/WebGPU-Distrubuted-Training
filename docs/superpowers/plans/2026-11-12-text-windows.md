# Overlapping Text Windows Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Baby GPT stops overfitting a fixed set of training windows. Today it sees ~15,700 non-overlapping 64-character
windows ~155 times by round 57, and its test loss rises after round ~30.

**Architecture:**
- A `[data] window_stride` key (a text model's training windows start every `stride` characters).
- With it set, the text is split by position:
  - training windows come from the first `1 - test_fraction` of the text, at that stride;
  - test windows are the non-overlapping windows wholly in the rest.
- Unset (0) keeps today's non-overlapping windows and random row split, so old run folders replay unchanged (their
  logs store sample indices).
- Host only: no device, IR or protocol change.

**Tech Stack:** Python 3.14, PyTorch, pytest.

**Spec:** the in-chat design approved 2026-11-12. Evidence: run `*-nanogpt-baby-lan-cosine`, epoch 155 at round 57,
test loss 1.369 (round 30) -> 1.443 (round 57).

## Global Constraints

- **Branch:** `lr-schedule` (continues the same goal: lower Baby GPT loss). Commit per task, messages end with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Don't push except to the Mac, don't merge.
- **`window_stride`:** an integer ≥ 0 in `[data]`, default 0 (off).
  - Allowed only for the text models (`nanogpt-baby`, `nanogpt-char`, `gpt-tiny`), and only ≤ the model's block.
  - Refused otherwise, with a `ValueError` from `load_config`.
- **`windows_at(text, block, stride)`** in `host/models/shakespeare.py`:
  - returns `(x, y, pos)`: row i starts at text position `pos[i] = i * stride`, `x` is ids `[pos, pos + block)`,
    `y` the same shifted by one;
  - rows are those with `pos + block + 1 <= len(text)`; int64.
- **The split** in `host/data.py`: `split_by_position(pos, block, test_fraction) -> (train_idx, test_idx)`.
  - `cut = round(L * (1 - test_fraction))`, where `L = pos[-1] + block + 1` (the text the windows cover).
  - Train: rows with `pos + block + 1 <= cut`.
  - Test: rows with `pos >= cut` and `(pos - cut0) % block == 0`, where `cut0` is the first test row's pos. That makes
    the test windows non-overlapping, so evaluation costs what it does today.
- **Data source:** the Shakespeare loader returns `(x, y)` when stride is 0 (today's `windows`, unchanged) and
  `(x, y, pos)` otherwise. `build_run` splits by position when it gets `pos`.
- `host/experiments/sample.py` keeps calling the loader with no stride (it only needs the block).

## Review Focus

1. **No test text in training:** no training window may cover a character at or past `cut`. Task 1 test.
2. **Old runs replay unchanged:** a config without `window_stride` builds the same rows and split as before. Task 2
   test against `windows()`.
3. **Memory:** Baby GPT at stride 8 is ~140k rows x 64 x int64 x 2 ≈ 140 MB on the host. Acceptable (note it in docs);
   `nanogpt-char` at stride 32 is the same.
4. **`test_fraction = 0`** gives an empty test set: `evaluate` must not crash. Today's random split has the same
   behaviour; keep it (the Task 1 test checks `split_by_position` returns an empty test set without error).
5. **Async mode and replay** use `build_run`, so they get the same split: covered by running the existing suite.

---

### Task 1: Windows at a stride and the position split

**Files:**
- Modify: `host/models/shakespeare.py` (`windows_at`; `load_shakespeare(block, stride=0)`), `host/data.py`
  (`split_by_position`)
- Test: `tests/host/test_data.py`

- [ ] **Step 1: Write the failing tests:**
  - `test_windows_at_overlap(...)`: text `"abcdefghij"`, block 3, stride 2:
    - pos `[0, 2, 4, 6]`;
    - `x[1]` ids of `"cde"`, `y[1]` ids of `"def"`.
  - `test_split_by_position_keeps_test_text_out_of_training()`:
    - pos `arange(0, 1000, 8)`, block 64, fraction 0.1, so L = 992 + 65 = 1057 and cut = 951;
    - every train row has `pos + 65 <= 951`;
    - every test row has `pos >= 951`, and test rows are 64 apart;
    - they are disjoint;
    - fraction 0 gives an empty test set.
- [ ] **Step 2: Run** `python -m pytest -q -p no:logging tests/host/test_data.py`. Expected: FAIL (import).
- [ ] **Step 3: Implement** per Global Constraints.
- [ ] **Step 4: Run** the same. Expected: PASS.
- [ ] **Step 5: Commit:** `feat(host): text windows at a stride, and a train/test split by text position`.

### Task 2: The `window_stride` config key

**Files:**
- Modify: `host/experiments/config.py` (`window_stride` in `RunConfig` and `[data]`; its check), `host/models/__init__.py`
  (text loaders take `stride`; `TEXT_BLOCKS = {"nanogpt-baby": 64, "nanogpt-char": 256, "gpt-tiny": 16}`),
  `host/coordinator/engine.py` (`build_run`)
- Test: `tests/host/test_experiments.py`, `tests/host/test_engine.py`

- [ ] **Step 1: Write the failing tests:**
  - `test_window_stride_is_checked(tmp_path)`: refused for `model = "spiral"`, for stride 65 with `nanogpt-baby`, and
    for -1; `stride = 8` with `nanogpt-baby` loads.
  - `test_build_run_text_split(tmp_path)` (in test_engine.py, `gpt-tiny`, block 16):
    - with `window_stride = 4`: every train row's window ends before every test row's start, and `len(train_idx)` is
      about 4x the stride-0 count;
    - with 0: `setup.x` equals `windows(read_text(), 16)[0]` and the split is `split_train_test`'s.
- [ ] **Step 2: Run** them. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `python -m pytest -q -p no:logging`. Expected: all pass.
- [ ] **Step 5: Commit:** `feat(host): [data] window_stride for text models (overlapping training windows, test text held out)`.

### Task 3: Simulate, then train on the LAN, and record

- [ ] **Step 1: Simulate** as in the lr-schedule plan's Task 3 (sync, rtx5080/m4/iphone, `target_seconds = 2.0`,
  40 rounds), with `window_stride = 8`: constant lr, then cosine. Record the test loss at the end.
- [ ] **Step 2: LAN run:** the 100-round, 3-device config with `window_stride = 8` and the lr setting the simulation
  favours. Record the loss at rounds 10/30/60/100, the epochs reached, and every `verify` event.
- [ ] **Step 3: Write it up:**
  - `docs/benchmarks.md`: section "Learning-rate schedule and overlapping windows", including the cosine run that
    overfit;
  - `configs/nanogpt-baby-lan.toml`: set the winning keys with a comment;
  - `CLAUDE.md`: one line;
  - `docs/assumptions.md`: Decided, the two options, approved 2026-11-12;
  - `docs/plans.md`: the checklist.

  Then sample text.
- [ ] **Step 4: Commit:** `docs: lr schedule and overlapping text windows, simulated and on the LAN`.
