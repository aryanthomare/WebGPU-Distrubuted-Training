# Evaluate while the next round trains (design, approved in chat 2026-12-25)

Goes with `2026-11-16-verification-on-join-design.md`, which left this out ("Moving evaluation off the round's critical
path"). Together they take the host's work after the uploads off the round.

## Problem
After averaging, a sync round waits for the host to evaluate the new weights before the next round starts. On
`nanogpt-char` that is ~6 s of a ~55 s round (docs/benchmarks.md) with every device idle. The devices don't need the
result: only stopping and the best-round record do.

## Success
- In sync mode the next `round_start` doesn't wait for the evaluation of the round before it.
- With the checks also off the round, `nanogpt-char` rounds on the Mac + PC LAN drop from ~55 s to ~34 s (an estimate).
- Simulated comparisons (`host.experiments.compare`, virtual time) give the same results as before.

## Must hold
- Devices, the protocol, training, averaging and replay are unchanged.
- Every finished round gets exactly one `eval` event, in round order, with the metrics of that round's weights. The run
  ends only after its last round is evaluated, so `run_end` and the run's summary describe the final weights.
- `best.json` names the round that was evaluated and holds that round's weights.

## Design
After averaging (and the checkpoint, when one is due) the round's weights are evaluated in a background task, and the
next round starts at once. When it finishes, the task logs `eval` and records the best round.

**One at a time.** At the end of round r + 1 the host waits for round r's evaluation, if it is still running, before it
starts evaluating r + 1.

**Stopping one round late** (accepted by the user, 2026-12-25). `target_loss`, `target_accuracy` and `patience` are read
at the end of round r + 1 from round r's evaluation. If they say stop, round r + 1 is kept: it is averaged, evaluated
and checkpointed, and `run_end` carries its round and metrics. `patience` counts evaluated rounds. Not late:
- the run's last round (`max_rounds`, Stop, too few devices): its evaluation is read before the run ends, and a target
  it meets is the reason reported, as now;
- before a run pauses for devices: the pending evaluation is read first, so a run that has met its target ends;
- an evaluation already finished when the next round would start (always so in virtual time) is read at once.

**Checkpoints** are written right after averaging, so before that round's `eval`. A crash in between loses no best
round: a resumed run evaluates the checkpoint's weights first, as now.

**A force stop** cancels a running evaluation: nothing is logged or written after the log closes. **An evaluation that
fails** ends the run with its error, as now, at the point where its result is read.

**Dashboard.** An `eval` can arrive after the next `round_start`: it goes to its own round in the charts and doesn't
change the host's phase, unless it is the current round's.

## Not in this change
- Async mode: a device whose result triggers an update still waits for the evaluation. Other devices don't, and sync is
  the mode in use for text models.
- Starting each device as soon as its own probe is back; a shorter wait for stalled devices.
