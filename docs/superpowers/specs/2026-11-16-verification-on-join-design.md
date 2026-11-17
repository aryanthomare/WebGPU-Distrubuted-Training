# Verification on join, more on request (design, approved in chat 2026-11-16)

Replaces the live verification policy decided 2026-11-10 (docs/assumptions.md, "Live verification").

## Problem
Two findings from the 2026-11-16 LAN runs (docs/benchmarks.md, "Lossless coding of float16 transfers"; docs/issues.md):
- **Checks hold up rounds.** Every device's quick check (2 M3 steps) runs inline, one device after another, after
  the uploads: 6.6-8.3 s each on `nanogpt-char`, ~15 s of a ~55 s round with 2 devices.
- **Full checks of long jobs can't give an answer on a chaotic model.** M3 against M3 from start weights nudged by
  one float32 rounding step reproduces the devices' failures with no GPU: ~1e-4 up to step 24 of a `nanogpt-char`
  first round, a loss spike at step 27, 0.49 by step 55 (limit 0.05). The join check, which compares final weights
  after the device's whole first round, fails on every `nanogpt-char` run.

The user's direction (2026-11-16): routine per-round checking is needless computation once a setup is known to work.
Check each device once when it joins, by default; check more when testing a change, through rules the host applies
to request a check of a device whenever it wants.

## Success
- With default settings, no check delays a round: the round ends when its results are combined and evaluated, not
  when its checks finish. `nanogpt-char` on the Mac + PC LAN loses the ~15 s of quick checks per round.
- A join check of a `nanogpt-char` device passes on a correct GPU (today: fails on every run) and costs `verify_steps`
  M3 steps (~1 min at 16) instead of the device's whole first round (up to ~15 min).
- A broken kernel on a newly joined device still fails its join check, and the logged step shows where it went wrong.
- Every check passes on the Mac + PC LAN for Baby GPT and `nanogpt-char` with default settings.

## Must hold
- Devices and the protocol are unchanged (protocol 5): the check uses only what a device already reports (its probe
  loss and every job step's loss).
- Training, combining, replay and run results are unchanged; checks only read.
- A failed or crashed check never ends a run (as now).

## Design
**One check.** `check(device, round, steps)` replays the first `steps` steps of that device's round in M3: the probe
step, then the first `steps - 1` job steps, continuing the optimizer state as the device did. It compares each step's
loss with the device's: `loss_error = max over the steps of |gpu - ref| / (1 + |ref|)`, passing at
`verify_tolerance` (1e-4, as today). If the whole round (probe + job) has no more than `steps` steps, M3 replays all
of it and also compares final weights as today's full check does (`||gpu - ref|| / ||ref - start||`, float16 runs
through `sim_change`), passing at `round_tolerance` (0.05). The check passes when every comparison it made passes.
On a failure it reports the first step whose loss was out of tolerance (none if only the weights failed).
Why losses and the first H steps: before a chaotic model's horizon the device's losses agree with M3's to ~1e-5
(nanogpt-char, 2026-11-16); a wrong kernel shows from the first steps (the iPhone's reg8 race: 0.067-1.06).

**Rules.** A rule decides, as a round's results come in, which devices to check and for how many steps:

| Rule | Fires | Steps | Level (event) | Config, `[rounds]` | Default |
|---|---|---|---|---|---|
| Join | a device's first round in the run (a resumed run checks every device again) | `verify_steps` | `join` | always on | on |
| Periodic | in rounds divisible by K, one device with a result, `sorted(ids)[(round // K) % n]` (as today); not a device that gets a join check that round | `verify_steps` | `periodic` | `verify_every = K` | 0 (off) |
| Every round | every device with a result, every round | 2 | `quick` | `quick_checks = true` | false |

A device picked by several rules in a round is checked once, at the most steps any of them asks for, with the first
level in the table's order. `verify_steps` (H) is new: an int >= 2, default 16 (the measured horizon of the first
`nanogpt-char` round was ~24 steps; every check up to 17 steps passed on both devices). In async mode the same rules
apply per job: join on a device's first job, periodic on the applied job count as today, every-round on every job.

**Execution.** Every check, the 2-step ones included, is queued on the one verify worker thread, off the event loop,
and run one at a time in request order; nothing awaits it before the round ends. A queued check holds references to
its round's start weights, samples and the device's losses and final weights until it runs. A normal stop waits for
queued checks before `run_end`; a force stop drops them (as now).

**Event.** `verify` keeps its fields `{round, device, level, steps, error, ok}` (async: plus `job`), with `steps` the
number of steps replayed and `error` the loss error; it gains `weights_error` when weights were compared (null when
not finite) and `first_bad_step` (0 = the probe step) when a loss comparison failed. Dashboards and run logs need no
change to keep working.

**Config.** `verify_steps` (new), `quick_checks` (new), `verify_every` (default 10 -> 0), `verify_tolerance`,
`round_tolerance`, all in `[rounds]`. These five may differ on resume (added to `RESUME_FREE`): they don't change
training. Bad values are config errors: `verify_steps` not an int >= 2, `quick_checks` not a bool, `verify_every` a
negative int (as now). Every config that sets `verify_every` drops the line (the default is now off), with its
comment.

## Tests
- `check`: correct losses pass; a loss perturbed at step k fails with `first_bad_step = k` (k = 0 and a later step);
  weights compared only when the round fits in `steps`, and a wrong final weight fails then; a non-finite device loss
  fails; `steps` larger than the round replays the whole round.
- Sync engine (simulated devices): with defaults, exactly one `join` check per device and no other checks; with
  `quick_checks`, a `quick` check (2 steps) per device per round; with `verify_every`, the periodic device in rotation;
  a device picked by two rules is checked once; a check that blocks does not delay the next `round_start`; a normal
  stop logs every queued check before `run_end`.
- Async engine: the same rules per job.
- Config: defaults; bad values refused; the five fields may change on resume.
- End-to-end (headless Chrome): the existing runs pass with their join checks, now loss-based.

## Measurement
A LAN run of Baby GPT and `nanogpt-char` on the Mac + PC with defaults: every check passes; `nanogpt-char` round
length against the 55 s of 2026-11-16; join check time.

## Not in this stage
- A "check next round" button on the dashboard, random sampling of rounds (ruled out for the first build; the rule
  mechanism allows them later).
- Checks of later chunk parts or the upload of long rounds (a check at a random step K would need the device to
  report its weights at K: a protocol change).
- Moving evaluation off the round's critical path (~6 s per `nanogpt-char` round; a separate change).
- An lr warm-up (may move the chaotic horizon; an experiment of its own).

## Docs
`docs/assumptions.md` "Live verification" and its build choices (5b) rewritten; `docs/issues.md`: the full-check
entries under "Live verification" and the M7 items on check cost and host time after uploads updated; CLAUDE.md if its
overview mentions the check policy; `docs/benchmarks.md`: the measurement.
