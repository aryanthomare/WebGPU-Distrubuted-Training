# Asynchronous training: design

Date: 2026-11-10. Status: confirmed; amended by the plan (docs/superpowers/plans/2026-11-10-async.md), 2026-11-10. Branch: `async` (synchronous rounds stay the default on it, so
both modes can be compared as the work goes).

## Goal
Take each device's result as it arrives instead of waiting for every device in a round, so fast devices never idle
behind slow or stalled ones.

**Done when:** for the same model, devices and config, async mode's **wall-clock time to the target** is measured
against synchronous rounds, in simulation (two device profiles) and on the LAN, for `nanogpt-baby` (test loss 2.0)
and LeNet-5 (98% accuracy), and recorded in `docs/benchmarks.md`. Time to target is the headline; rows trained and
versions are context. Async doesn't have to win every case: the measurement is the deliverable.

## Method: buffered asynchronous aggregation (FedBuff)
Chosen over applying each result alone (FedAsync) and over partial rounds:
- FedBuff (Nguyen et al., 2022, arXiv 2106.06639) reports up to 2.5x faster convergence than FedAsync and 3.8x than
  synchronous FedAvgM, and is robust to staleness.
- Asynchronous Local-SGD for language models (Liu et al., 2024, arXiv 2401.09135) is our setting (local AdamW, a
  server optimizer on top). It finds server momentum breaks when results are applied one at a time; its fixes are
  momentum applied only every N updates ("delayed Nesterov") and local work sized to each worker's speed. A buffer
  of K results with `fedopt` momentum stepping once per buffer is the first fix in spirit; sizing jobs to
  `target_seconds` is the second.
- FedAsync is the special case `buffer = 1`, so it is compared for free. Partial rounds keep the probe barrier.

## 1. Config
In `[rounds]`:
- `mode = "sync" | "async"`, default `"sync"` (today's behaviour, unchanged).
- `buffer = K` (async only): results per host update, integer ≥ 1, default `min_devices`. Refused in sync mode.
- In async mode `max_rounds` counts host updates ("versions"). `target_seconds`, `deadline_factor`, `min_devices`,
  `target_loss`, `target_accuracy`, `checkpoint_every` and `verify_every` keep their meaning, per version where a
  round was meant.

## 2. Engine (`host/coordinator/async_engine.py`)
A new coordinator with the same constructor and public methods as the synchronous one (`run`, `run_async`, `stop`,
`join`, `leave`, `state`, `round` = current version, `checkpoint_round`), so the server and the in-process callers
pick one by `mode`. It reuses `build_run`, `SamplePool`, the sizing functions, strategies, `verify`, `evaluate` and
`RunLog`. The synchronous engine does not change.

**Each active device runs its own loop**, independent of the others:
1. Take the current global weights (version v) and a new job number j (unique per run, increasing).
2. Probe: one step on `batch_size` samples from the pool, exactly as today (it also delivers the weights).
3. Size the chunk to `target_seconds` with today's sizing code and that device's own history (`last_chunk`), and
   take it from the pool.
4. Train; on the result, run the quick check and put the result in the buffer; start again at 1 with the newest
   weights.

Samples are taken from the pool in the order jobs ask for them. The host times each phase as today.

**Applying results.** For a result from version v when the host is at version V:
- staleness s = V − v; weight f(s) = 1 / √(1 + s);
- the scaled result is `global + f(s) · (result − start_v)`, where start_v is version v's weights.

When the buffer holds K results, the host passes the scaled results with their sample counts to the strategy's
`combine` unchanged: `fedavg` then adds the sample-weighted mean of the scaled changes, and `fedopt` takes it as its
pseudo-gradient (its momentum steps once per K results). The version becomes V + 1. Stale changes shrink; weights are
not renormalized (as in FedBuff). The buffer is applied in arrival order (deterministic under the virtual clock).

**After each update:** evaluate (off the event loop), stop on `target_loss` / `target_accuracy` / `max_rounds`,
checkpoint every `checkpoint_every` versions.

**Keeping start weights:** the host keeps version v's weights while any job that started from it is unfinished
(staleness, checks and replay need them) and drops them when the last one reports or is dropped.

**Drops:** a job past its deadline (`deadline_factor × target_seconds` per phase, as today), a disconnect, or a
device error drops that job: its samples return to the pool and that device's loop ends. A still-connected device
starts a new loop after a deadline drop; a rejoining device starts a new loop. Fewer than `min_devices` active
devices pauses new jobs (running ones finish and are buffered), as sync pauses rounds.

**Stop** (dashboard or host): no new jobs; running jobs finish (or hit their deadline); a non-empty buffer is applied
even if it has fewer than K results; final checkpoint; `run_end`. A force stop abandons running jobs.

**Resume** from a checkpoint restarts at its version with an empty buffer; jobs that were running are not counted
(their samples were taken after the checkpoint's pool state, so they are served again).

## 3. Run log, replay and verification
**Events** (`events.jsonl`), in async mode. Fields named `round` in `run_start`, `run_end`, `paused`, `eval`,
`checkpoint` and `apply` carry the **version** (the dashboard, checkpoints and the console already key on `round`):
- `job_start {job, device, round}` (`round` = the job's start version); then `probe`, `job` and `result` as today
  plus `job` (the job number); the sample indices stay in the binary sample files.
- `apply {round, jobs: [{job, device, version, staleness, weight}]}` when an update is applied (`round` is the new
  version, `version` each job's start version).
- `eval {round, ...}`, `checkpoint {round}`, `dropped {job, ...}`, `verify {job, ...}`, `discarded {job, device, reason}`.
- `run_start` / `run_end` carry `mode: "async"` and `buffer`.

**End of a run:** stopped by `max_rounds` or a target, no new jobs start; jobs in flight finish (or hit their
deadline) and their results, with any still in the buffer, are logged `discarded` and not applied. Stopped by
`stop()`, in-flight results join the buffer and a non-empty buffer is applied once (section 2).

**Replay** (`python -m host.experiments.replay`) re-runs every applied job with M3 from its start version's weights
and applies them in the logged `apply` order with the logged staleness. For a simulated run it reproduces the final
weights exactly (error 0); for a GPU run it measures drift as today. `per_round` becomes per version: version r is replayed where checkpoints exist for r − 1 and for every
start version of the jobs applied at r (with `checkpoint_every = 1`, every version), from those checkpoints and the
optimizer state at r − 1, with the full-check measure against checkpoint r − 1.

**Verification:** the same levels, keyed by job: a quick check on every result (against its start version), a join
check on each device's first job, a periodic full check every `verify_every` versions on the next device in
rotation. Tolerances unchanged (`verify_tolerance`, `round_tolerance`).

## 4. Protocol (spec change, confirmed 2026-11-10)
Messages, endpoints and the device agent stay the same. In async mode the `round` field of `probe`, `job` and
`result`, and the `/upload/<round>` path, carry the **job number** (unique per run, increasing per device, not
shared between devices). The server accepts an upload for the uploading device's current job instead of "the
current round". `run_state.round` carries the current version. `spec/protocol.md` gets an "Async mode" section.

## 5. Simulation clock and the comparison
**Virtual time:** in-process runs (simulated devices) can run on an event loop whose clock jumps to the next timer
instead of sleeping. `SimDevice` waits its simulated seconds (`fixed_s + per_sample_s × rows`, plus optional stalls)
on that clock, so devices finish in the order real ones would, and the run's simulated duration is its time to
target. Host work (M3 checks, evaluation) runs inline under virtual time so simulated runs are deterministic. Sync
runs use the same clock (a round takes as long as its slowest device), so both modes are timed the same way.

**`python -m host.experiments.compare <config> --profile <name>`** runs sync and async with `buffer` = 1, 2 and the
device count on one profile and prints, per run: simulated time to target (or "not reached" at `max_rounds`), rows
trained, versions or rounds, final loss/accuracy. Profiles from our measurements:
- `lan`: RTX 5080, Apple M4, an Intel PC, iPhone (about 1/7 of the M4), per-sample times from `docs/benchmarks.md`
  per model, plus a per-job fixed cost (transfer).
- `lan-stalls`: `lan`, plus the iPhone stalls (a paused app) before 1 job in 10 for 3 × `target_seconds`, from a
  seeded random generator; a stall past the deadline is a drop, as on the LAN.

**LAN:** the same config with `mode = "sync"` and `mode = "async"` on the real devices, timed by the run log.

## 6. Dashboard
Shows the version where it shows the round; the loss chart plots per version; device rows and the live map work from
the per-device `probe` / `job` / `result` events as today. A small "async, buffer K" label in the header.

## 7. Testing
- Engine (sim devices, virtual clock): K results make one version; staleness and weights are logged and applied as
  specified (a hand-computed two-device case); `buffer = 1`; a fast device does more jobs than a slow one in the same
  time; drops return samples and the device continues; pause below `min_devices`; stop with jobs in flight applies a
  partial buffer; resume; target stops; start weights are freed.
- Replay of a simulated async run is exact; verification events per job.
- Config: `mode`, `buffer` validated (unknown mode, `buffer` < 1, `buffer` in sync mode).
- Server: uploads keyed by job number; an upload for another device's job is refused.
- Virtual clock: sync runs time rounds by the slowest device; runs are deterministic.
- End-to-end: two headless Chrome clients train the spiral in async mode through the real host; all checks pass and
  replay matches.

## Not in this step (parked in `docs/future.md`)
Job lengths learned per device; other staleness functions or dropping too-stale results; delayed Nesterov as its own
server optimizer; keeping optimizer state between jobs; overlapping a device's next probe with its upload.
