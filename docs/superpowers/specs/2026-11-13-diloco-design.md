# DiLoCo-style outer optimizer and longer rounds (design, approved in chat 2026-11-13)

First project of the "shorter rounds, more useful compute" line agreed 2026-11-13. It runs before the round-anatomy
measurement because it is host only and cheap, and its answer (how long a round should be) changes the projects
after it (idle time, smaller transfers).

## Problem
Baby GPT on the LAN uses `fedavg`: each round's new weights are the plain average of the devices'. DiLoCo (Douillard
et al. 2023) does the same local training (AdamW for many steps), then treats `average - global` as a gradient and
applies SGD with Nesterov momentum (lr 0.7, momentum 0.9) to the global weights. It matched fully synchronous
training while communicating every 500 steps, and plain averaging did clearly worse. Our rounds are 2-5 s, and every
round pays fixed costs (probe wait, transfers, averaging, evaluation). If DiLoCo's result carries over, a better outer
step and longer rounds reach a given loss sooner and move fewer bytes.

`fedopt` already computes `delta = average - global` and has `momentum` (FedAvgM), but no Nesterov variant, and no
`fedopt` optimizer has been tried on Baby GPT.

## Success
Answer, on the LAN: does Nesterov as the outer optimizer, longer rounds, or both, make Baby GPT reach a validation
loss of 1.45 sooner than today's `fedavg` with 5 s rounds? A variant wins only if both of its runs beat both
baseline runs; a winner's settings become `configs/nanogpt-baby-lan.toml`'s. No winner is a result too, recorded as
such.

## Must hold
- Host only: devices, `spec/protocol.md`, `spec/ir.md`, live verification and replay unchanged.
- `fedavg` stays the default; existing configs behave as now.

## What we build
**`nesterov` server optimizer** in `fedopt` (`host/coordinator/strategy.py`), next to `sgd`, `momentum`, `adam`,
`yogi`. Each round, with `delta = average - global`:
`m = momentum * m + delta`, then `w = w + lr * (momentum * m + delta)`.
Defaults lr 0.7, momentum 0.9 (DiLoCo's). Config: `server_optimizer = "nesterov"` with `server_lr`,
`server_momentum`, checked like the other optimizers' keys. Its state (`m`, the step count) is saved, resumed and
replayed exactly like `momentum`'s.

**Variants with any setting changed.** `scripts/lan_series.py` variants are `mode[:buffer]` followed by optional
comma-separated `key=value` overrides of `RunConfig` fields, e.g.
`sync,strategy=fedopt,server_optimizer=nesterov,target_seconds=15`. A value that reads as a TOML number or boolean
(`15`, `0.7`, `true`) is one; anything else is a string, so names need no quotes. Each value must match the
field's declared type (`server_lr: float | None` takes a number; `target_seconds=fast` and `server_lr=yes` are
refused). An unknown key, a value of the wrong type or a value the config checks refuse is an error before any run
starts (the same checks as a config file). The
variant's name in the series table is the spec as given. `host.experiments.compare` takes the same overrides
(`--set key=value`, repeatable), so a variant can be tried in simulation.

**Validation loss in the comparison.** `lan_series` reads the validation loss (`val_loss`) when the run has a
validation set, the test loss otherwise, and says which in the table. Fixed times follow the run length (every 30 s up
to `--seconds`); loss thresholds become 1.60, 1.50, 1.47, 1.45, 1.44. The table also gives the best validation loss,
the test loss at that round, and rounds completed. A run that ends with an error (a diverged loss stops a run) is
reported as failed, and the series continues with the next run.

## Experiment
LAN: Windows (RTX 5080), Mac (M4), iPhone; sync; `configs/nanogpt-baby-lan.toml` (validation and test 5% each,
patience off in the series). 8 minutes of training per run, each variant twice, alternating order (revised
2026-11-13 from 5 minutes: the last 3-device run first reached validation 1.45 at 245 s and was back at 1.466 at
300 s, so 5 minutes could leave the baseline at the threshold by luck):

| | Outer optimizer | Round length | Isolates |
|---|---|---|---|
| A | `fedavg` | 5 s | today (baseline) |
| B | `nesterov` (0.7, 0.9) | 5 s | the outer optimizer |
| C | `fedavg` | 15 s | round length |
| D | `nesterov` | 15 s | both |
| E | `nesterov` | 30 s | how long rounds can go |

Before the LAN series, each variant runs once in simulation for a few rounds, only to catch errors (the simulator's
device speeds predate the kernel work, so its timings aren't the result).

Recorded in `docs/benchmarks.md`: per run, validation loss at each fixed time, time to each threshold, best
validation loss and its round's test loss, rounds, bytes moved, probe wait, checks passed.

## Not in this project
- The RTX-alone baseline and the per-round time breakdown (the round-anatomy measurement, next).
- Training while the host averages (Streaming DiLoCo; the idle-time project).
- Inner AdamW state kept between rounds (simulated 2026-11-11, no gain: docs/future.md).
- int8 weight changes (the network project).
- Async mode: `nesterov` works there too (it is a server optimizer), but only sync is compared here.

## Docs
Results in `docs/benchmarks.md`; the decision under Decided in `docs/assumptions.md` (if a variant wins, Baby GPT's
config changes); the `nesterov` optimizer next to the others in the "Server-side optimizers" entry; CLAUDE.md's
training options line.
