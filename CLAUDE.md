# CLAUDE.md

Federated training of PyTorch models on browser GPUs (WebGPU) over the local network.
A Python host exports a training step as a graph plus weights, devices run N steps on their GPU, then send weights back for averaging.

## Current phase: building (build steps 1–3 done)
Done: M2 Exporter + M3 Reference interpreter (Python), M4 Kernels + M5 Runtime (`device/`, verified on an RTX 5080
and an Apple M4), build step 3: M7 Coordinator (round engine + HTTPS/WebSocket server), M10 host half, M11 run logs,
and a thin M8 device agent (`device/agent/`). The PC hosts and the Mac trains as a client over the LAN.
Also done: the M9 live dashboard (build step 5a), live verification against M3 (5b), restart from the
dashboard (5c), the dashboard's live map (5d), the compact run log (5e) and server-side optimizers
(`strategy = "fedopt"`), an MNIST MLP (`configs/mnist-lan.toml`; MNIST downloads once into `data/`), and gzip + chunk
parts prefetched while training (protocol 2), CNNs (graph version 2; `configs/mnist-cnn-lan.toml`, `configs/lenet5-lan.toml`), and the device-side performance
work (tiled matmul, fused element-wise kernels, shared GPU buffers; `docs/benchmarks.md`), and transformers (graph
version 3: constants and optimizer state; AdamW and Muon in the graph; nanoGPT on tiny-Shakespeare:
`configs/nanogpt-baby-lan.toml`, `configs/nanogpt-char-lan.toml`; text from a run: `python -m host.experiments.sample <run dir>`).
Benchmark: 6,811 GFLOP/s on the RTX 5080, 1,114 on the M4 (target 400: met); `nanogpt-char` 120 ms/step on the RTX 5080.
Async mode (`mode = "async"` in `[rounds]`, branch `async`): results applied as they arrive, every `buffer`
of them, scaled by staleness; `configs/lenet5-lan-async.toml`, `configs/nanogpt-baby-lan-async.toml`. Simulated
comparison: `python -m host.experiments.compare <config> --profile lan`.
Network (protocol 5): byte-shuffled float tensors (float16 too, as 2 byte planes) and zstd on downloads, a weights cache within the memory
budget a device reports, and in async mode the next job's data fetched while the current job trains
(`python -m scripts.measure_network nanogpt-baby 12 200`; docs/benchmarks.md, "Network"). Float16 transfers
(`[network] weights = "float16"`: weights down and changes up as float16, training stays float32; 52-55% of the bytes
per job; docs/benchmarks.md, "Float16 transfers"); Baby GPT and nanogpt-char use it. `[network] compress_uploads = true`
(float16 runs): devices gzip their change uploads, -12 to -14% of a job's bytes with the planes (docs/benchmarks.md,
"Lossless coding of float16 transfers"); off in every config until the iPhone's gzip time is measured.
Matmul kernel per device: `tiled`, `reg8` or `reg8x4`, chosen from warmed-up timing of whole steps in rounds when a graph loads (`device/autotune.js`;
the iPhone picks `reg8`, 16-29% faster there (`reg8x4` unmeasured on it); the RTX keeps `tiled` on Baby GPT and picks `reg8x4` on the bigger models (4-8%
faster); the Mac picks `reg8x4` on Baby GPT and `mnist-resnet`, `reg8` on the big MLP and `nanogpt-char`; docs/benchmarks.md, "A third matmul kernel"). Each device reports its kernel in
`probe_result` (in the run log's `probe` events) and remembers the choice per graph and GPU (IndexedDB).
LAN, 2026-11-11: sync vs async for LeNet-5 and Baby GPT on Windows + Mac + iPhone (docs/benchmarks.md); devices
needed can be set from the dashboard.
Training options: `[train] dropout` (nanoGPT models; didn't help Baby GPT on the LAN), `server_optimizer = "nesterov"` (DiLoCo's outer step;
slower on Baby GPT over the LAN, so Baby GPT keeps `fedavg`, now with 15 s rounds: 1.45 validation ~25% sooner than 5 s), `[train] lr_schedule = "cosine"` (sync), `[data] window_stride = 8` for text models (overlapping
training windows, last 10% of the text held out); Baby GPT's best is ~1.50 test loss at round ~40, then it overfits.
`[data] val_fraction` (a validation set that picks the best round, kept as `checkpoints/best.json` and used by
`sample`; `--final` for the last) and `[rounds] patience` (stop after N rounds without a better validation loss).
Variants and `compare` take `key=value` overrides (`lan_series --variants "sync,target_seconds=15"`, `compare --set`).
Host work off the round: each device is checked against M3 once, when it joins (`[rounds] verify_steps = 16`; `verify_every = K`
and `quick_checks = true` check more), in the background, and a sync round is evaluated while the next one trains, so
targets and `patience` stop a run one round late. `nanogpt-char` rounds on PC + Mac: 59.9 -> 34.3 s
(docs/benchmarks.md, "Evaluation off the round"). A device gets its chunk right after its own probe, and the evaluation starts once
the next round's weights are out: +18% steps per second on the PC with 15 s rounds (docs/benchmarks.md, "Time between rounds").
Streaming DiLoCo (`mode = "streaming"` in `[rounds]`, protocol 6, branch `streaming-diloco`): devices keep their own
weights and AdamW state and train job after job; each round averages one of `fragments` weight groups and devices
merge it in mid-job (`merge_alpha`, default 0: take the average). Baby GPT on PC + Mac with `fragments=2`: validation 1.45 in ~90 s,
which the PC alone never reached in 10 min (docs/benchmarks.md, "Streaming DiLoCo on the LAN").
Model coverage: all 62 PyTorch models, layers and losses in `tests/host/coverage_cases.py` and 288 of the 299 single
operations in `host/models/op_cases.py` can train (`UNSUPPORTED` there lists the rest: mostly linear algebra; docs/future.md).
An operation without a kernel is rewritten at export into ones that have one (`host/exporter/rewrites*.py`; functions PyTorch
runs as one piece in `replaced.py`, FFT in `complexes.py`); try that before writing WGSL. A new operation needs a case in
`op_cases.py`: M3 is checked against PyTorch, and the family graphs built from the cases (`python -m scripts.make_fixtures`, then `scripts.make_kernel_cases`)
check every node on the GPU. Older layer families have test models in `host/models/zoo.py`. BatchNorm's running statistics are untrained
`param` entries, averaged with the weights (`mnist-resnet`, `configs/mnist-resnet-lan.toml`); frozen parameters are `const`
inputs; noise in a model comes from the dropout-mask op (`configs/mnist-vae-lan.toml`; top-k routing: `configs/mnist-moe-lan.toml`).
What a graph still lacks on a device: `node device/coverage.js < graph.json`.
A kernel generator may return several parts that share scratch values (`device/gpu.js`, `generateNode`): index writes, long running
sums and reductions with few outputs run that way (docs/benchmarks.md, "Index writes, running sums and reductions"). Convolutions with 16 or more
channels run on the matmul kernels (`tiles` in `matrix.js`: any WGSL expression as a load; docs/benchmarks.md, "Convolutions as matmuls"). Entries
aimed at one target are added in their own order, so the same job on the same device gives the same bits; keep it that way.
Next: a bigger model (`nanogpt-char` over the LAN).
Each step is planned in `docs/superpowers/plans/`, built test-first, reviewed, then tested on the Mac.
**Adding a new feature** (a kernel change, a new option, anything beyond a one-file fix): once the design is approved,
write the plan with the `superpowers:writing-plans` skill (saved in `docs/superpowers/plans/`), then build it with the
`superpowers:executing-plans` skill. Don't implement straight from an in-chat design.
Run: `python -m host.serve configs/spiral-lan.toml`, then open the printed join URL in Chrome on each device and
the printed dashboard URL to watch, restart (New run / Continue) or stop. The host stays up between runs
(`--once` exits after one); Ctrl+C quits
(or `node device/join.js <url>` for a headless client). Compare a run with M3: `python -m host.experiments.replay <run dir>`.
Tests: `python -m pytest -q -p no:logging` at the root (12 in parallel, pytest-xdist: `pip install -e ".[dev]"`;
`-n 0` for one at a time); `npm test` in `device/` (headless Chrome: kernels, runtime, agent; ~40 s), and before a
merge `npm run test:all` (adds `device/e2e/`: the real host with Chrome clients, which needs the host's Python environment).
Benchmark: `python -m scripts.make_bench bench_mlp 16384`, then `npm run bench` in `device/` (prints time by op); on a
phone, start the host and open `/device/bench/agent.html` once, then queue jobs from this PC
(`curl -sk -X POST https://localhost:8443/bench/queue -d '[{"graph": "nanogpt-baby_b12.json", "steps": 200, "device": "iphone"}]'`;
results in `runs/bench/<date>.jsonl`). A job can also run a kernel check from `device/tests/cases.js` on the
device against M3's fixtures: `[{"graph": "check reg8", "device": "iphone", "call": {"fn": "runtimeScenario", "args":
["probe+chunk", "gpt_tiny_adamw", {"matmul": "reg8"}]}}]` (`value.mismatches` is empty when it matches M3); run one
on the phone after a kernel change, not just timings. The Mac M4 is
reached over SSH (`git push <ssh host>:<repo path> <branch>`; bench graphs are not in git, `scp` them to `fixtures/bench/`).

## Specs (the contracts modules implement)
- `spec/encoding.md`: tensor sets as bytes (dtypes, layout, deterministic encoding).
- `spec/ir.md`: the graph format the exporter writes and the runtimes run.
- `spec/protocol.md`: WebSocket messages, bulk endpoints, round flow, errors, timeouts.
A change to a spec is a design change: confirm it with the user and update the spec before the code.

## Docs (the source of truth for the project)
- `docs/plans.md`: vision, contracts, modules (M1–M11), build order, sub-projects, status checklist.
- `docs/assumptions.md`: **Decided** (user confirmed) vs **Assumed** (Claude's default, unconfirmed), plus research facts.
- `docs/issues.md`: open questions and risks.
- `docs/future.md`: ideas deliberately parked for later, each with why it was parked and what would bring it back.
  When the user sets an idea aside for later, add it here instead of dropping it.
- `docs/concepts.md`: plain explanations of core ideas (what a graph is, federated vs gradient averaging). Reference, not decisions.

Keep them in sync:
- When a question is answered, record it under Decided in assumptions.md and remove it from issues.md.
- When a new question or risk comes up, add it to issues.md.
- Never move an Assumed item to Decided without the user confirming it.
- Update the status checklist in plans.md when a milestone lands.
- The module list is open. A new module gets a row in plans.md (inputs → outputs, how it's tested alone)
  and a section in issues.md. Modules talk only through the contracts (IR, protocol, tensor encoding).

## Hard constraints (decided)
- Chrome only for now (laptops/desktops; phones later).
- Training runs on the GPU only. No CPU fallback; refuse devices that only have Chrome's software fallback adapter.
- PyTorch is the source of truth for the model. Direction is a general PyTorch → WebGPU path, not hand-written models.
- WebGPU needs a secure context: `localhost` works, `http://<LAN IP>` doesn't, so the LAN host serves HTTPS.


## Environment
Windows 11 dev machine (PowerShell + Git Bash), Node 20, Python 3.14. 
