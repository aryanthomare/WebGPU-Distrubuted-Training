# Validation Split, Best Round and Patience Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The host scores each round on a validation set and a test set, keeps the best round's weights, can stop
when validation stops improving, and gives a trustworthy Baby GPT baseline.

**Architecture:** Host only. The split functions in `host/data.py` return three parts. `Coordinator` (sync) gains
three helpers that `AsyncCoordinator` (its subclass) reuses: evaluate both sets, note the best round, and name the
stop reason. `RunLog` stores the best weights. The dashboard reads two new fields from events it already receives.

**Tech Stack:** Python 3 (torch, pytest), plain JS for the dashboard (`node:test`).

**Spec:** `docs/superpowers/specs/2026-11-12-accuracy-design.md`, Part 1 and steps 1 of Part 3. Dropout (Part 2) is
the next plan.

## Global Constraints

- No change to `spec/ir.md`, `spec/protocol.md` or `spec/encoding.md`.
- Every new setting defaults to off: `val_fraction = 0`, `patience = 0`. With the defaults, a run's `train_idx`,
  `test_idx`, weights and existing event fields are identical to today's.
- In events and summaries, `loss` and `accuracy` always mean the **test** set (as today). Validation is `val_loss`
  and `val_accuracy`, present only when `val_fraction > 0`.
- Validation drives decisions (best round, `patience`, `target_loss`, `target_accuracy`) when it exists; otherwise the
  test set does, as today.
- Works in sync and async mode.
- Branch `best-round` off `main` at 990d8d6 or later. Don't build on the old `accuracy-best-round` branch: it
  predates the review fixes (b087d82) in `build_run`, the resume check, the async engine and `replay`. Commit
  locally per task; do not push.
- Tests: `.venv/bin/python -m pytest -q -p no:logging` (root; `python -m pytest ...` on Windows);
  `node --test device/tests/dashboard.test.js`.

## Review Focus

1. **Resume from a checkpoint older than the best round** (a crash after `best.json` was written): the run resumes,
   keeps that best, and counts patience from it. Test in Task 3.
2. **A validation loss of NaN** (a diverged run): never counts as an improvement; a later finite loss replaces a NaN
   best. Test in Task 3.
3. **A `val_fraction` that leaves no validation rows**, or `val_fraction + test_fraction >= 1`: a clear `ValueError`
   when the run is built or the config is loaded, not an empty-tensor crash in `evaluate`. Tests in Task 1.
4. **Run folders made before this change** (no `best.json`, `eval` events without `val_loss`):
   `host.experiments.sample`, replay and the dashboard still work. Tests in Tasks 5 and 6.
5. **Async stop with a partly filled buffer** (`_apply(force=True)`): the forced update is also considered for best.
   Test in Task 3.

---

### Task 1: Three-way split

**Files:**
- Modify: `host/data.py`, `host/experiments/config.py`, `host/coordinator/engine.py` (`RunSetup`, `build_run`,
  `Coordinator.__init__`)
- Test: `tests/host/test_data.py`, `tests/host/test_experiments.py`, `tests/host/test_engine.py`

**Interfaces:**
- Produces:
  - `split_train_test(n: int, test_fraction: float, seed: int, val_fraction: float = 0.0) -> tuple[Tensor, Tensor, Tensor]`
    returning `(train, val, test)`. With `perm` as today: `test = perm[:n_test]`, `val = perm[n_test:n_test + n_val]`,
    `train = perm[n_test + n_val:]`, `n_val = round(n * val_fraction)`.
  - `split_by_position(pos, block, test_fraction, val_fraction: float = 0.0) -> (train, val, test)`. With
    `L = int(pos[-1]) + block + 1`: `cut_test = round(L * (1 - test_fraction))` (unchanged),
    `cut_val = round(L * (1 - test_fraction - val_fraction))`. Train: windows with `pos + block + 1 <= cut_val`.
    Validation: non-overlapping windows with `pos >= cut_val` and `pos + block + 1 <= cut_test`. Test: as today.
  - `RunConfig.val_fraction: float = 0.0`, in `SECTIONS["data"]`.
  - `RunSetup.val_idx: Tensor` (after `train_idx`); `Coordinator.val_x`, `Coordinator.val_y` (`None` when
    `val_fraction == 0`).

- [ ] **Step 1: Write the failing tests**

`tests/host/test_data.py` (update the two existing split tests to unpack three values, then add):

```python
def test_three_way_split_is_disjoint_and_keeps_the_old_test_set():
    train, val, test = split_train_test(100, 0.2, seed=3, val_fraction=0.1)
    assert (len(train), len(val), len(test)) == (70, 10, 20)
    assert sorted(train.tolist() + val.tolist() + test.tolist()) == list(range(100))
    old_train, none, old_test = split_train_test(100, 0.2, seed=3)
    assert len(none) == 0 and old_test.tolist() == test.tolist()
    assert old_train.tolist() == val.tolist() + train.tolist()


def test_split_by_position_orders_train_validation_test():
    pos = torch.arange(0, 4000, 8)                      # L = 4057: cut_val = 3651, cut_test = 3854 at 5% / 5%
    train, val, test = split_by_position(pos, 64, 0.05, 0.05)
    assert (pos[train] + 65 <= 3651).all() and len(train) > 0
    assert (pos[val] >= 3651).all() and (pos[val] + 65 <= 3854).all() and len(val) > 0
    assert (torch.diff(pos[val]) >= 64).all()
    assert (pos[test] >= 3854).all() and len(test) > 0
    train0, val0, test0 = split_by_position(pos, 64, 0.1)
    assert len(val0) == 0                               # and train0 / test0 as the existing test checks
```

`tests/host/test_experiments.py`:

```python
def test_val_fraction_is_checked(tmp_path):
    def load(data):
        p = tmp_path / "c.toml"
        p.write_text(f"[data]\n{data}\n")
        return load_config(p)
    assert load("val_fraction = 0.1").val_fraction == 0.1
    for bad in ("val_fraction = -0.1", "val_fraction = 0.5\ntest_fraction = 0.5"):
        with pytest.raises(ValueError, match="val_fraction"):
            load(bad)
```

`tests/host/test_engine.py`:

```python
def test_defaults_keep_the_old_split_and_no_validation_set(tmp_path):
    c = Coordinator(BASE, devices(), tmp_path / "a")
    setup = build_run(BASE)
    perm = torch.randperm(len(setup.x), generator=torch.Generator().manual_seed(BASE.seed))
    n_test = round(len(setup.x) * BASE.test_fraction)
    assert setup.test_idx.tolist() == perm[:n_test].tolist() and setup.train_idx.tolist() == perm[n_test:].tolist()
    assert len(setup.val_idx) == 0 and c.val_x is None
    c.log.close()


def test_empty_validation_set_is_refused():
    with pytest.raises(ValueError, match="no validation rows"):
        build_run(replace(BASE, val_fraction=1e-6))
```

- [ ] **Step 2: Run them; expect failures** (unpacking errors, unknown key `val_fraction`, no `val_idx`).

- [ ] **Step 3: Implement**
  - `host/data.py`: the two signatures above.
  - `host/experiments/config.py`: the field, the `SECTIONS` entry, and `_check_held_out(cfg)` called from
    `load_config`: `ValueError` unless `0 <= val_fraction` and `val_fraction + test_fraction < 1` (message contains
    `val_fraction`).
  - `host/coordinator/engine.py`: `build_run` passes `cfg.val_fraction` to both split functions, raises
    `ValueError(f"val_fraction {cfg.val_fraction} leaves no validation rows")` when it is above 0 and the part is
    empty, and fills `RunSetup.val_idx`. `Coordinator.__init__` sets `val_x`, `val_y`.
  - Update every other caller of the two split functions (`grep -rn "split_train_test\|split_by_position" host tests`).

- [ ] **Step 4: Run the whole Python suite; expect all passing.**

- [ ] **Step 5: Commit** `feat(host): [data] val_fraction: a validation set next to the test set`

---

### Task 2: Evaluate both sets; targets read validation

**Files:**
- Modify: `host/coordinator/engine.py`, `host/coordinator/async_engine.py`
- Test: `tests/host/test_engine.py`, `tests/host/test_async.py`

**Interfaces:**
- Consumes: `Coordinator.val_x`, `val_y` (Task 1).
- Produces:
  - `async Coordinator._evaluate(self) -> dict`: `{"loss", "accuracy"}` on the test set, plus `"val_loss"` and
    `"val_accuracy"` when `val_x` is not `None`. Both evaluations run through `offload`, as the current calls do.
  - `decision(metrics: dict) -> tuple[float, float]` in `engine.py`: `(val_loss, val_accuracy)` when present, else
    `(loss, accuracy)`.
  - The four existing `offload(None, evaluate, ...)` call sites (two per engine) call `_evaluate()`. The `eval` and
    `run_end` events carry the whole dict.
  - `target_accuracy` and `target_loss` in both engines compare against `decision(metrics)`.

- [ ] **Step 1: Write the failing tests**

```python
# test_engine.py
def test_eval_events_carry_validation_metrics(tmp_path):
    s = Coordinator(replace(BASE, val_fraction=0.2), devices(), tmp_path / "v").run()
    evals = [e for e in events(s) if e["event"] == "eval"]
    assert len(evals) == 3 and all({"loss", "accuracy", "val_loss", "val_accuracy"} <= set(e) for e in evals)
    s0 = Coordinator(BASE, devices(), tmp_path / "n").run()
    assert all("val_loss" not in e for e in events(s0))


def test_targets_read_the_validation_set(tmp_path, monkeypatch):
    import host.coordinator.engine as engine
    real = engine.evaluate
    def fake(model, loss_fn, weights, x, y):     # the validation set is the smaller one at 0.1 vs 0.2
        m = real(model, loss_fn, weights, x, y)
        return {**m, "accuracy": 1.0} if len(x) == n_val else {**m, "accuracy": 0.0}
    cfg = replace(BASE, val_fraction=0.1, target_accuracy=0.9, max_rounds=5)
    n_val = len(build_run(cfg).val_idx)
    monkeypatch.setattr(engine, "evaluate", fake)
    s = Coordinator(cfg, devices(), tmp_path / "t").run()
    assert s.stopped_by == "target_accuracy" and s.rounds == 1 and s.accuracy == 0.0
```

```python
# test_async.py (uses that file's A, dev, run, of)
def test_async_eval_events_carry_validation_metrics(tmp_path):
    c, s, ev = run(replace(A, val_fraction=0.2), [dev("a"), dev("b")], tmp_path)
    assert of(ev, "eval") and all("val_loss" in e for e in of(ev, "eval"))
```

- [ ] **Step 2: Run them; expect failures** (no `val_loss` in events; the run doesn't stop at round 1).
- [ ] **Step 3: Implement the interfaces above.**
- [ ] **Step 4: Run the whole Python suite; expect all passing** (replay and resume tests prove old runs are unchanged).
- [ ] **Step 5: Commit** `feat(host): each round is scored on validation and test; targets read validation`

---

### Task 3: Best round

**Files:**
- Modify: `host/experiments/runlog.py`, `host/coordinator/engine.py`, `host/coordinator/async_engine.py`,
  `host/serve.py` (the `done:` line)
- Test: `tests/host/test_runlog.py`, `tests/host/test_engine.py`, `tests/host/test_async.py`

**Interfaces:**
- Consumes: `_evaluate`, `decision` (Task 2).
- Produces:
  - `RunLog.best(self, rnd: int, weights: dict[str, Tensor], info: dict) -> None`: flushes, writes
    `checkpoints/best-{rnd:05d}.wgts`, then `checkpoints/best.json` (`{"round": rnd, **info}`) through a temporary file
    and `os.replace`, then deletes other `best-*.wgts`.
  - `RunLog.read_best(run_dir: Path) -> tuple[int, dict[str, Tensor], dict] | None` (static): `None` when
    `best.json` or the weights file it names is missing.
  - `better(loss: float, best: float | None) -> bool` in `engine.py`: false when `loss` is NaN; otherwise true when
    `best` is `None` or NaN or `loss < best`.
  - `Coordinator.best: dict | None`: the contents of `best.json`. Loaded from `read_best` on resume.
  - `Coordinator._note(self, metrics: dict) -> None`: when `self.best` is `None` (take it whatever the loss) or
    `better(decision(metrics)[0], decision(self.best)[0])`: sets `self.best = {"round": self.round, **metrics}`, calls
    `log.best`, logs `event("best", round=self.round, **metrics)`.
  - Called after the evaluation at the start of `_run`, once `run_start` is logged, so a `best` event never comes
    before `run_start` (a fresh run records round 0; a resumed run compares with the loaded best), after each round's evaluation (sync, before the periodic checkpoint), and after each evaluation in
    async `_apply`, forced ones included.
  - `RunSummary` gains `best_round: int = 0` and `best_loss: float = float("nan")` (the **test** loss at the best
    round). `run_end` events gain `best_round` and `best_loss`. `serve.py` prints them after the final numbers.

- [ ] **Step 1: Write the failing tests**

```python
# test_runlog.py
def test_best_round_files(tmp_path):
    log = RunLog(tmp_path, RunConfig(name="b"))
    assert RunLog.read_best(log.dir) is None
    log.best(3, {"w": torch.ones(2)}, {"loss": 0.5})
    log.best(7, {"w": torch.zeros(2)}, {"loss": 0.4})
    rnd, weights, info = RunLog.read_best(log.dir)
    assert rnd == 7 and info == {"round": 7, "loss": 0.4} and weights["w"].tolist() == [0.0, 0.0]
    assert sorted(p.name for p in (log.dir / "checkpoints").glob("best*")) == ["best-00007.wgts", "best.json"]
    assert RunLog.read_latest_checkpoint(log.dir) is None      # best files are not periodic checkpoints
    log.close()
```

```python
# test_engine.py
def test_better_ignores_nan():
    nan = float("nan")
    assert better(0.5, None) and better(0.5, nan) and better(0.4, 0.5)
    assert not better(nan, 0.5) and not better(nan, None) and not better(0.5, 0.5)


def test_best_tracks_the_lowest_validation_loss(tmp_path):
    cfg = replace(BASE, val_fraction=0.2, max_rounds=6, checkpoint_every=1)
    s = Coordinator(cfg, devices(), tmp_path / "b").run()
    ev = events(s)
    losses = {e["round"]: e["val_loss"] for e in ev if e["event"] in ("eval", "best")}   # round 0 comes from `best`
    lowest = min(losses, key=lambda r: (losses[r], r))
    rnd, weights, info = RunLog.read_best(s.run_dir)
    assert rnd == lowest == s.best_round and info["val_loss"] == losses[lowest] and s.best_loss == info["loss"]
    if rnd:
        assert all(torch.equal(weights[k], v) for k, v in checkpoint(s, rnd).items())
    seen, running = [], float("inf")
    for r in sorted(losses):
        if losses[r] < running:
            running = losses[r]
            seen.append(r)
    assert [e["round"] for e in ev if e["event"] == "best"] == seen
    assert next(e for e in ev if e["event"] == "run_end")["best_round"] == rnd


def test_without_a_validation_set_the_test_loss_picks_the_best(tmp_path):
    s = Coordinator(BASE, devices(), tmp_path / "t").run()
    assert RunLog.read_best(s.run_dir)[2]["loss"] == s.best_loss and "val_loss" not in RunLog.read_best(s.run_dir)[2]


def test_resume_keeps_the_best_so_far(tmp_path):
    cfg = replace(BASE, val_fraction=0.2, checkpoint_every=2, timing_override=True)   # resumed == uninterrupted
    full = Coordinator(replace(cfg, max_rounds=6), devices(), tmp_path / "full").run()
    part = Coordinator(replace(cfg, max_rounds=4), devices(), tmp_path / "part").run()
    resumed = Coordinator(replace(cfg, max_rounds=6), devices(), tmp_path / "part", resume_from=part.run_dir).run()
    assert RunLog.read_best(resumed.run_dir)[2] == RunLog.read_best(full.run_dir)[2]


def test_resume_from_a_checkpoint_older_than_the_best(tmp_path):                 # Review Focus 1
    cfg = replace(BASE, val_fraction=0.2, checkpoint_every=2, max_rounds=3, timing_override=True)
    s = Coordinator(cfg, devices(), tmp_path / "c").run()
    for p in (s.run_dir / "checkpoints").glob("round-00003.*"):                 # as if it crashed after round 3's best
        p.unlink()
    before = RunLog.read_best(s.run_dir)[2]
    r = Coordinator(replace(cfg, max_rounds=5), devices(), tmp_path / "c", resume_from=s.run_dir).run()
    after = RunLog.read_best(r.run_dir)[2]
    assert r.rounds == 5 and decision(after)[0] <= decision(before)[0]
```

```python
# test_async.py: the setup of test_stop_applies_partial_buffer, with a validation set
def test_async_stop_considers_the_forced_update_for_best(tmp_path):                  # Review Focus 5
    c, s, ev = run(replace(A, buffer=3, max_rounds=10, val_fraction=0.2), [dev("a"), dev("b", cls=Stopper)], tmp_path)
    forced = of(ev, "eval")[-1]                         # the evaluation after the forced apply
    best = RunLog.read_best(s.run_dir)[2]
    assert forced["round"] == 1 and best["val_loss"] <= forced["val_loss"] and s.best_round == best["round"]
    assert (best["round"] == 1) == (forced["val_loss"] < of(ev, "best")[0]["val_loss"])
```

- [ ] **Step 2: Run them; expect failures** (`RunLog.best`, `better`, `best_round` don't exist).
- [ ] **Step 3: Implement the interfaces above.**
- [ ] **Step 4: Run the whole Python suite; expect all passing.**
- [ ] **Step 5: Commit** `feat(host): the best round's weights are kept (checkpoints/best.json)`

---

### Task 4: Patience

**Files:**
- Modify: `host/experiments/config.py`, `host/coordinator/engine.py`, `host/coordinator/async_engine.py`
- Test: `tests/host/test_experiments.py`, `tests/host/test_engine.py`, `tests/host/test_async.py`

**Interfaces:**
- Consumes: `Coordinator.best`, `decision` (Tasks 2-3).
- Produces:
  - `RunConfig.patience: int = 0`, in `SECTIONS["rounds"]` and in `STOP_FIELDS` (so a resume may change it). Config
    check: an integer `>= 0`.
  - `Coordinator._target_reached(self, metrics: dict) -> str | None`: `"target_accuracy"`, `"target_loss"`,
    `"patience"` or `None`, checked in that order; patience when `cfg.patience > 0` and
    `self.round - self.best["round"] >= cfg.patience`. Both engines use it in place of their inline target checks
    (sync `_run`, async `_check_end`). `RunSummary.stopped_by`'s comment lists `"patience"`.

- [ ] **Step 1: Write the failing tests**

```python
# test_experiments.py
def test_patience_is_checked(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text("[rounds]\npatience = 5\n")
    assert load_config(p).patience == 5
    for bad in ("-1", "1.5"):
        p.write_text(f"[rounds]\npatience = {bad}\n")
        with pytest.raises(ValueError, match="patience"):
            load_config(p)
```

```python
# test_engine.py: a constant loss, so no round beats round 0. lr = 0 is not enough: FedAvg sums w * n_i / total,
# which changes the last bits of the weights unless the devices trained equal sample counts.
def flat(monkeypatch):
    import host.coordinator.engine as engine
    monkeypatch.setattr(engine, "evaluate", lambda *a: {"loss": 1.0, "accuracy": 0.5})


def test_patience_stops_after_rounds_without_improvement(tmp_path, monkeypatch):
    flat(monkeypatch)
    cfg = replace(BASE, val_fraction=0.2, patience=2, max_rounds=10)
    s = Coordinator(cfg, devices(), tmp_path / "p").run()
    assert (s.stopped_by, s.rounds, s.best_round) == ("patience", 2, 0)
    off = Coordinator(replace(cfg, patience=0, max_rounds=4), devices(), tmp_path / "o").run()
    assert (off.stopped_by, off.rounds) == ("max_rounds", 4)


def test_resume_may_change_patience(tmp_path, monkeypatch):
    flat(monkeypatch)
    cfg = replace(BASE, checkpoint_every=1, max_rounds=2)
    s = Coordinator(cfg, devices(), tmp_path / "r").run()
    r = Coordinator(replace(cfg, max_rounds=10, patience=3), devices(), tmp_path / "r", resume_from=s.run_dir).run()
    assert (r.stopped_by, r.rounds) == ("patience", 3)
```

```python
# test_async.py: lr = 0 is exact here (async adds weighted deltas, and every delta is 0)
def test_async_patience(tmp_path):
    c, s, ev = run(replace(A, val_fraction=0.2, lr=0.0, patience=2, max_rounds=20), [dev("a"), dev("b")], tmp_path)
    assert (s.stopped_by, s.rounds, s.best_round) == ("patience", 2, 0)
```

- [ ] **Step 2: Run them; expect failures** (unknown key `patience`).
- [ ] **Step 3: Implement the interfaces above.**
- [ ] **Step 4: Run the whole Python suite; expect all passing.**
- [ ] **Step 5: Commit** `feat(host): [rounds] patience stops a run whose validation loss stopped improving`

---

### Task 5: `sample` uses the best weights

**Files:**
- Modify: `host/experiments/sample.py`
- Test: `tests/host/test_gpt_run.py` (where `sample` is tested today; if it is tested elsewhere, put the test there)

**Interfaces:**
- Consumes: `RunLog.read_best` (Task 3).
- Produces: `sample(run_dir, chars=500, seed=0, temperature=1.0, final: bool = False) -> str`: the best weights
  unless `final` is true or the run has none, then the latest checkpoint as today. CLI flag `--final`. The module
  docstring says so.

- [ ] **Step 1: Write the failing test**

```python
def test_sample_uses_the_best_weights_unless_final(tmp_path):
    # run gpt-tiny for 2 rounds as this file's existing sample test does, giving summary `s`
    rnd, best, info = RunLog.read_best(s.run_dir)
    zero = {k: torch.zeros_like(v) for k, v in best.items()}
    (s.run_dir / "checkpoints" / f"best-{rnd:05d}.wgts").write_bytes(encode_tensor_set(zero))
    assert sample(s.run_dir, chars=20) != sample(s.run_dir, chars=20, final=True)
    for p in (s.run_dir / "checkpoints").glob("best*"):                       # Review Focus 4: an older run folder
        p.unlink()
    assert sample(s.run_dir, chars=20) == sample(s.run_dir, chars=20, final=True)
```

- [ ] **Step 2: Run it; expect a failure** (`final` is not a parameter).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the whole Python suite; expect all passing.**
- [ ] **Step 5: Commit** `feat(host): sample reads the best round's weights (--final for the last)`

---

### Task 6: Dashboard: validation line and best-round marker

**Files:**
- Modify: `dashboard/state.js`, `dashboard/charts.js`, `dashboard/app.js`
- Test: `device/tests/dashboard.test.js`

**Interfaces:**
- Consumes: `eval` events with optional `val_loss`, `val_accuracy`; `best` events `{round, loss, accuracy, ...}`.
- Produces:
  - `state.js`: each round entry and `state.run` gain `valLoss` and `valAccuracy` (`null` until an `eval` carries
    them); `state.run.best` is `null` or `{round, loss, valLoss}` from the latest `best` event. A `best` event with
    round 0 arrives before any round exists and must not throw. `run_resumed` keeps `run.best`.
  - `charts.js`: `lineChart(svg, series, { yLabel, yMin, yMax, markX })`: `markX` (a round, optional) draws a dashed
    vertical line at that x with the `<title>` "best round N"; ignored outside the x range.
  - `app.js`: the loss chart draws `test` and, when any round has `valLoss`, `validation`; both charts pass
    `markX: run.best?.round`. Axis labels become "Loss" and "Accuracy" when two series are drawn.

- [ ] **Step 1: Write the failing tests**

```js
test('eval events carry validation metrics and best events mark the best round', () => {
  const round1 = oneRound(1);
  round1[round1.length - 1] = ev('eval', { round: 1, accuracy: 0.5, loss: 1, val_loss: 1.2, val_accuracy: 0.4 });
  const h = [ev('run_start', { round: 0, devices: [] }), ev('best', { round: 0, loss: 2, accuracy: 0.1, val_loss: 2.1 }),
    ...round1, ev('best', { round: 1, loss: 1, accuracy: 0.5, val_loss: 1.2 })];
  const s = initialState({ run: RUN, devices: [], history: h });
  assert.equal(s.rounds.at(-1).valLoss, 1.2);
  assert.equal(s.rounds.at(-1).valAccuracy, 0.4);
  assert.deepEqual(s.run.best, { round: 1, loss: 1, valLoss: 1.2 });
});

test('events from a host without validation leave the new fields empty', () => { // Review Focus 4
  const s = initialState({ run: RUN, devices: [], history: history() });
  assert.equal(s.rounds.at(-1).valLoss, null);
  assert.equal(s.run.best, null);
});
```

- [ ] **Step 2: Run** `node --test device/tests/dashboard.test.js`; expect the two new tests to fail.
- [ ] **Step 3: Implement the interfaces above.**
- [ ] **Step 4: Run the dashboard tests; expect all passing.**
- [ ] **Step 5: Look at it.** `python -m host.serve configs/spiral-sim.toml` with `val_fraction = 0.2` added to a
  scratch copy of the config; open the dashboard; screenshot the loss chart in light and dark. Expect two lines, a
  legend, and the dashed marker on the best round.
- [ ] **Step 6: Commit** `feat(dashboard): validation loss and the best round on the charts`

---

### Task 7: `compare` reports the best round; Baby GPT baseline

**Files:**
- Modify: `host/experiments/compare.py`, `configs/nanogpt-baby-lan.toml`, `configs/nanogpt-baby-lan-async.toml`,
  `docs/benchmarks.md`, `docs/assumptions.md`, `docs/future.md`, `docs/plans.md`, `CLAUDE.md`
- Test: `tests/host/test_compare.py`

**Interfaces:**
- Consumes: `RunSummary.best_round`, `best_loss` (Task 3).
- Produces:
  - `compare_modes(cfg, profile, runs_root, buffers=(1, 2, None), base_seconds=None, modes=("sync", "async"))`: runs
    only the listed modes. Each row gains `best_round` and `best_loss`.
  - CLI: `--modes sync,async` (default both), `--seed N`, `--max-rounds N`, `--devices a,b,c` (keep only these
    names from the profile; an unknown name is an error). The printed table gains the two columns.

- [ ] **Step 1: Write the failing test**

```python
def test_compare_can_run_sync_only_and_reports_the_best_round(tmp_path):
    rows = compare_modes(CFG, "lan", tmp_path, modes=("sync",), base_seconds=1e-3)   # CFG as this file defines it
    assert [r["mode"] for r in rows] == ["sync"]
    assert 0 <= rows[0]["best_round"] <= rows[0]["versions"] and rows[0]["best_loss"] <= rows[0]["loss"] + 1e-9
```

`best_loss <= loss` holds here because `CFG` has no validation set, so the best round is the lowest test loss.

- [ ] **Step 2: Run it; expect a failure** (`modes` is not a parameter).
- [ ] **Step 3: Implement the interfaces above.**
- [ ] **Step 4: Run the whole Python suite; expect all passing. Commit**
  `feat(host): compare runs chosen modes and reports the best round`

- [ ] **Step 5: Update both Baby GPT configs' `[data]` and `[rounds]`:** `test_fraction = 0.05`,
  `val_fraction = 0.05`, `patience = 15`, and remove `target_loss = 2.0` (the model passes 2.0 within a few rounds;
  the stop is now patience). Fix the comments beside them, and add one beside the commented `lr_schedule`: cosine
  decays over `max_rounds`, so with `patience` stopping early it ends near the peak rate; leave it off.

- [ ] **Step 6: Time one short run, then run the baseline.**

```bash
time .venv/bin/python -m host.experiments.compare configs/nanogpt-baby-lan.toml --modes sync \
  --devices rtx5080,m4,iphone --target-seconds 2 --max-rounds 5 --runs runs/compare/baseline-timing
for s in 0 1 2; do .venv/bin/python -m host.experiments.compare configs/nanogpt-baby-lan.toml --modes sync \
  --devices rtx5080,m4,iphone --target-seconds 2 --max-rounds 100 --seed $s --runs runs/compare/baseline-$s; done
```

Expected: each run stops on `patience` or at round 100 and prints `best_round` and `best_loss`. If 100 rounds would
take over two hours in total, say so and ask before running.

- [ ] **Step 7: Record it.**
  - `docs/benchmarks.md`: a new section "Baseline on the 90 / 5 / 5 split (2026-11-12)": per seed, the best round, its
    validation loss and test loss, and the final-round test loss; the mean and the spread of the best test loss. This
    number is what dropout has to beat.
  - `docs/assumptions.md`, Decided: validation and test sets (`val_fraction`); validation drives best round and
    stops; best weights kept; `patience`.
  - `docs/future.md`: remove "Patience / early stopping" (built).
  - `docs/issues.md`, the item on evaluation and checkpoints on the event loop: best weights are written there too
    (3.3 MB per improvement for Baby GPT, 43 MB for `nanogpt-char`, nearly every early round).
  - Reading the baseline: a 5% validation set is noisy (about ±0.005-0.01 per round), so a plateau still gives an
    occasional chance "best"; say so beside the stopping rounds.
  - `docs/plans.md` status checklist and `CLAUDE.md` "Training options": one line each.

- [ ] **Step 8: Commit** `docs: validation split, best round and patience; Baby GPT baseline on 90 / 5 / 5`
