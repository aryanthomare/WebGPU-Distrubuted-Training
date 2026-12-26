# Streaming DiLoCo, stage 1: the host engine on simulated devices (design, approved in chat 2026-11-17)

Streaming DiLoCo (Douillard et al. 2025): sync one part of the model each round, and keep training while the
transfer and the averaging happen. Parked in docs/future.md until now ("Syncing part of the model each round").

Built in two stages, each with its own spec and plan:
- **Stage 1 (this spec):** a third engine, `mode = "streaming"`, on simulated devices, and the experiment that says
  whether it costs quality.
- **Stage 2 (a later spec, only if stage 1 meets the bar):** protocol 6, the browser agent, a LAN run on Mac + PC.

Built after verification on join (docs/superpowers/specs/2026-11-16-verification-on-join-design.md): streaming
relies on its join check.

## Problem
- **Devices idle while the host works.** A sync round is probe, train, upload, then wait for the host to average
  and evaluate before the next download. `nanogpt-char` on the LAN (2026-11-16): ~28 s of training in a ~55 s
  round; ~40 s once checks stop holding up rounds, so up to ~40% more training time is there to win. Baby GPT:
  15 s of training in a 16.4 s round (~9%). Updated 2026-12-25: with checks and evaluation off the round,
  `nanogpt-char` rounds take 34.3 s for 30 s of training (~12% left to win), Baby GPT 15.6 s for 15 s
  (docs/benchmarks.md, "Evaluation off the round").
- **Two devices lose to the faster one alone** (2026-12-25, LAN, `nanogpt-char`, one run each; docs/benchmarks.md,
  "Does the Mac help the RTX?"): the RTX 5080 alone reached every validation loss sooner than the RTX with the M4
  (8x slower), and its best loss was as good. The point of more devices is to beat the fastest one alone; sync
  averaging doesn't today.
- **Every round moves the whole model both ways,** all at the round boundary.

## Success
- A streaming run on simulated devices trains to the same stopping rules as sync (max_rounds, target, patience,
  best round, checkpoints), with no device waiting between jobs.
- The experiment below gives a pass or fail against the bar, written up in docs/benchmarks.md. **The goal (user's
  choice, 2026-12-25): the RTX 5080 and the M4 together, streaming, beat the RTX 5080 alone**, not only sync on the
  same two devices.

## Must hold
- `spec/protocol.md`, `device/` and real-device runs are unchanged. `host.serve` and `scripts.lan_series` refuse
  `mode = "streaming"` with a message that it runs on simulated devices only for now.
- Sync and async runs are unchanged, bit for bit.
- Nothing below float16: float16 runs send the group as float16 and the change as scaled float16, as today.
- A streaming run on the virtual clock is repeatable: the same seed gives the same event log.

## Design

### Settings, `[rounds]`
| Setting | Meaning | Default (streaming) |
|---|---|---|
| `mode = "streaming"` | this engine | - |
| `fragments` | F, the number of groups; an int >= 1 (1 = the whole model each round, overlap only) | 2 |
| `merge_alpha` | α, how much of its own weights a device keeps on a merge; 0 <= α < 1 (0 = overwrite) | 0 (was 0.5, the paper's; changed 2026-12-26 after the LAN runs, docs/benchmarks.md) |

Config errors: `fragments` or `merge_alpha` outside streaming; `verify_every > 0` or `quick_checks = true` with
streaming (only the join check can work, see below); `lr_schedule = "cosine"` and `buffer` (existing rules: sync
only, async only). `fragments` above the number of weight tensors is refused when the run starts. The defaults are
revisited after the experiment.

### Groups
Walk the model's weight tensors in order; each tensor goes to the group with the fewest values so far (ties: the
lowest group index). Constants are in no group (downloaded once, never synced). Measured:

| Model | Tensors, values | F = 2 | F = 4 |
|---|---|---|---|
| Baby GPT | 27, 804,096 | 402,048 / 402,048 | 221,568 / 188,544 / 180,608 / 213,376 |
| `nanogpt-char` | 39, 10,745,088 | 5,336,064 / 5,409,024 | 2,975,232 / 2,458,752 / 2,803,200 / 2,507,904 |

LeNet-5 is unbalanced under any rule (one tensor is ~78% of it). Round `r` syncs group `r mod F`.

### A device's life
1. **Join:** download the full global model (float16 runs: rounded through float16) and run the probe step, as
   today. The device remembers, per group, the last global values it was sent (its *reference*).
2. **Jobs:** one job per round, trained from the device's own weights with its own AdamW state. Neither is reset
   between jobs. Only a device's first job has a probe.
3. **Upload and carry on:** at the end of job `r` the device uploads the change of group `g = r mod F`
   (its value now minus its reference for `g`; float16 runs: through the per-tensor scale and float16), and starts
   job `r+1` at once.
4. **Merge:** when the averaged group `g` reaches the device, before its next step:
   `local = α·local + (1−α)·global` for that group's tensors only; the reference for `g` becomes the global values
   received; AdamW state is untouched. The device reports, with its next result, each merge it applied and the
   step it was applied before.

A device gets every merge made after its download, in round order. Merges that arrive during its first job are
held until that job ends, so the first job stays a plain run from weights the host knows (the join check).

### The host
**Per device, a loop:** job after job, never waiting for a round to close. Each job takes its samples from the pool
when it is issued.

**Per round, one collector** (rounds close in order):
1. Wait until every device that was issued job `r` has uploaded, dropped, or passed the cut-off.
2. Average the group: each upload becomes `base + change` for the group's tensors, where `base` is the float32 master
   the change was measured from: the one behind the last merge of the group the device reported applying, or its
   download. Not always the newest master: a device can upload before the last merge reaches it, and its change then
   still holds movement already averaged (2026-12-26). The uploads are combined by the run's
   strategy over those tensors only, weighted by the samples trained in job `r`. `fedavg` and `fedopt` both work
   (`fedopt` keeps its state per tensor). The other groups' master values do not change.
3. Checkpoint when due, and evaluate the global model in the background (2026-12-26): one evaluation at a time, always of
   the newest closed round, so rounds shorter than an evaluation are skipped, not queued. The final round is always
   evaluated. Targets and patience stop the run when their evaluation is done, a few rounds late if rounds are short.
4. Send group `g` (float16 runs: rounded through float16) to every active device, not awaited: a slow delivery
   holds up nothing.

A round with no upload takes no averaging step and sends no merge, as an empty round does today.

**Round clock.** `T_0` is when the first jobs are issued. Job `r` aims to end at `T_0 + (r+1) × target_seconds`:
its rows fill the time left until then, from the device's measured seconds per row (the first job: from its probe,
as today), with today's floor of 2 batches and growth cap. A device that falls behind gets shorter jobs until it is
back on the clock, so unequal devices do not drift apart.

**Cut-off.** A job for round `r` still running `deadline_factor × target_seconds` after the round's start
(`T_0 + r × target_seconds`) is cancelled as today (`dropped`, reason `deadline`, its samples back to the pool).
The round is averaged without it. The device keeps what it trained, gets its next job and still receives merges.

**Merge delay** is not a setting: it is what upload, averaging and download take. The `merge` event
logs it per device.

### Edge cases
- **A device drops:** its unsynced training is lost and its unfinished job's samples go back to the pool; the
  others keep training. Below `min_devices` the run pauses as today (no new jobs; devices keep their weights).
- **A device joins or reconnects mid-run:** a full download and a probe, then a first job for the earliest round
  whose end is at least half of `target_seconds` away.
- **Resume from a checkpoint:** checkpoints hold the global model, as today; device weights and AdamW state are
  not saved, so a resumed run starts every device from the global model. `fragments`, `merge_alpha` and `mode`
  must match on resume.
- **Stop:** the run's result is the global model. Training that was never uploaded (the job in progress, and the
  other groups' changes since their last sync) is dropped.
- **Checks:** a device's first job is the only one that starts from weights the host knows, so only the join check
  runs. It compares losses only (the probe and the first `verify_steps − 1` job steps); the device uploads one
  group, so there are no full final weights to compare.

### Log
Sync mode's events, each device event carrying its `round`: `round_start`, `probe` (first job), `job`, `result`
(plus `group`), `eval`, `best`, `checkpoint`, `dropped`, `verify`. New: `merge` `{round, group, device, step,
delay_s}`, logged when the device reports it (`delay_s`: from the round's last upload to the device applying it).
`compare` counts rows from `result` events as today.

### Code
- `host/coordinator/groups.py`: the group rule (tensor sizes, F -> F lists of names).
- `host/coordinator/streaming_engine.py`: `StreamingCoordinator(Coordinator)`, beside the sync and async engines;
  shares setup, evaluation, best round, checkpoints, the log and the join check. `make_coordinator` picks it for
  `mode = "streaming"`.
- `host/coordinator/sim.py`, `SimDevice`: the first job uses `probe` as today. New: a streaming job (trains from
  the device's kept weights and AdamW state, one step at a time on the virtual clock, applying merges that have
  arrived before each step; returns the group's change and the merges applied) and
  `merge(round, tensors, alpha)`. A new field `merge_delay_s`: simulated seconds a merge takes to arrive, so the
  engine has no simulation-only waits. Jobs after the first have no fixed time (transfers overlap training; the
  merge delay stands in for them). `TrainResult` gains `merges`.
- `host/experiments/config.py`: the settings and checks.
- `host/experiments/compare.py`: `streaming` in `--modes`; `--fragments`, `--merge-alpha`, `--merge-delay`;
  `--seconds-to LOSS` (simulated seconds from the run's start until validation loss first reaches LOSS, interpolated
  linearly between the two evaluations around the crossing), printed with the rows trained by then.
- `host/serve.py`, `scripts/lan_series.py`, `host/experiments/replay.py`: refuse streaming.

## Tests
- **Groups:** the sizes in the table above for Baby GPT; every tensor in exactly one group; same answer every
  call; F = 1 is one group; F above the tensor count is refused.
- **Simulated device:** two jobs of n steps with no merge equal one M3 run of 2n steps from the same start
  (weights and AdamW state kept); a merge changes only its group, by the α formula, at the first step after it
  arrives, and leaves AdamW state alone; the reported merge step is that step; the change covers only the group
  and is relative to the last reference; float16 runs return it through float16; a merge during the first job
  waits for the job's end.
- **Engine** (virtual clock, small model):
  - round `r` changes only group `r mod F` of the global model; the other tensors are bit-identical;
  - one device, float32, F = 1: after each round the global model equals the device's weights at its upload;
  - two devices: the average is weighted by samples;
  - no waiting: job `r+1` starts at the virtual time job `r` ended, also with a merge delay longer than a round;
  - round clock: jobs of a fast and a slow device end within one step of the due times; a late device's next job
    is shorter;
  - a device stalled past the cut-off is left out of that round, keeps its weights, gets later jobs and merges;
  - a drop mid-run: the others carry on; below `min_devices` the run pauses;
  - a join mid-run: full download, probe, exactly one join check, merges held during the first job;
  - max_rounds, target_loss and patience stop on the global model; the best checkpoint is the best round's;
  - resume continues the round numbering with devices restarted from the global model;
  - the same seed twice gives identical event logs.
- **Config:** defaults; each error above.
- **`compare`:** a streaming row; `--merge-delay` reaches the devices; `--seconds-to` on a known curve.
- **Refusals:** `host.serve`, `lan_series`, `replay`.
- The existing suites pass unchanged (sync and async untouched).

## Measurement: do the two devices, streaming, beat the RTX alone?
Baby GPT (`configs/nanogpt-baby-lan.toml`), simulated RTX 5080 + M4 (`--devices rtx5080,m4`), seeds 0, 1, 2,
360 simulated seconds of training per run (patience and targets off, so every arm gets the same budget). Arm 0 is
the RTX 5080 alone (`--devices rtx5080 --set min_devices=1`).

| Arm | F | α | Merge delay | `target_seconds` | Rounds |
|---|---|---|---|---|---|
| 0 Sync, RTX 5080 alone (baseline) | - | - | - | 15 | 24 |
| 1 Sync, both devices | - | - | - | 15 | 24 |
| 2 Overlap only | 1 | 0.5 | 1 s | 15 | 24 |
| 3 Streaming | 2 | 0.5 | 1 s | 15 | 24 |
| 4 Streaming | 4 | 0.5 | 1 s | 15 | 24 |
| 5 Streaming, same sync period per group | 2 | 0.5 | 1 s | 7.5 | 48 |
| 6 Streaming, same sync period per group | 4 | 0.5 | 1 s | 3.75 | 96 |
| 7 Slow host | 4 | 0.5 | 7.5 s | 15 | 24 |
| 8 Overwrite on merge | 4 | 0 | 1 s | 15 | 24 |

Arms 5 and 6 were added while writing this spec (not in the chat design). At 15 s rounds a group of arm 4 is
averaged every 60 s, and sync reaches validation 1.45 after about 5 rounds (75 s on the LAN), so arms 3 and 4
measure fewer bytes and less frequent syncing together. Arms 5 and 6 sync each group every 15 s, as the baseline
does: the bytes per second of sync, in transfers F times smaller, with no idle time. They cost the same compute
(the steps per simulated second are the same).

**Read per run:** simulated seconds, and rows trained, to reach validation 1.45 (`--seconds-to 1.45`), best validation loss, validation loss
after 120, 240 and 360 s of rounds (rounds 8, 16 and 24 at 15 s), values synced per round (group sizes).

**Bar for stage 2 (changed 2026-12-25; was: at most 10% more rows than sync on both devices):** a streaming arm
with F = 2 or 4, α = 0.5 and a 1 s merge delay (arms 3 to 6) must reach validation 1.45 at least 10% sooner, in
simulated seconds, than the RTX 5080 alone (arm 0; medians of the seeds), with a median best validation loss no
higher than arm 0's. Time, not rows: two devices train more rows per second, so the question is whether those rows
are worth having. The 10% margin keeps seed noise from deciding it. Arms 1, 2, 7 and 8 explain the result; they do
not decide it. Of the arms that pass, the one with the fewest bytes per second becomes stage 2's starting config.

**If no arm passes:** the numbers go in docs/benchmarks.md, the idea goes back to docs/future.md with what was
learned, and stage 2 is not built. The engine stays, as `compare`'s third mode.

**Order and cost.** Arms 0 and 1 run first, on today's code (their crossings are read from the event logs). Stop and
talk with the user before the streaming arms run if a seed of arm 0 does not reach 1.45 within the budget (pick a
new target), or if arm 1 reaches 1.45 sooner than arm 0: the LAN showed the opposite, so the simulation would be
missing the effect this stage is meant to beat. M3 takes 23 ms per Baby
GPT step on the Mac (measured 2026-11-17; 24 ms when called one step at a time), and a 15 s round is ~3,800 steps
(RTX 3,268 + M4 536), so a run is ~35 minutes and the 27 runs are ~15 hours of compute: an overnight job with a
few runs side by side.

`nanogpt-char` is too slow to simulate (4-5 s per M3 step); it is measured on the LAN in stage 2.

## Not in this stage
- Real devices: protocol 6 (a job that names a group, a merge message, results that report merges), the browser
  agent, the dashboard, a LAN run. Stage 2; `spec/protocol.md` changes need the user's confirmation.
- `replay` of streaming runs (it would need the merge steps replayed; stage 2 if wanted).
- Streaming without a barrier (apply each device's group as it arrives, as async mode does): docs/future.md.
- Saving device weights and AdamW state in checkpoints.
- Checks after a device's first job (they would need the device to report its full weights).

## Docs
`docs/plans.md` (status checklist, M7), `docs/assumptions.md` (Decided: the barrier, the group rule, α on merge,
the bar), `docs/issues.md` (risks: the global model lags the devices by up to F rounds; a resume loses device
state; only the join check runs), `docs/future.md` (the Streaming DiLoCo entry; streaming without a barrier),
`docs/benchmarks.md` (the experiment), CLAUDE.md (overview).
