# Native iPhone device app (M12): design

Date: 2026-12-31. Status: draft for the user's review.

## Intent

A native iPhone app that joins training runs as a device, next to the browser devices, and runs its matrix
multiplies on the GPU's neural accelerators (the matrix units in each A20 Pro GPU core, reached only through Metal 4
tensor ops, MetalPerformancePrimitives `matmul2d`). The browser can't reach them. On the iPhone 18 Pro Max the
accelerators ran our four test matmuls 3.6-7.6x faster than the browser's `reg8` kernel (docs/benchmarks.md, "iPhone 18
Pro Max: GPU neural accelerators"). Matmuls are 71% of a Baby GPT step there, so a step should go from 5.9 ms in the
browser to about 2.4 ms (an estimate).

The user decided (2026-12-31): build it, for **their own phones only** for now. This lifts the Chrome-only rule for this
app; the browser devices stay as they are.

## What the user will see and do

- Open the app on the iPhone, scan the join QR code the dashboard shows (`/join-qr.svg`), or type or paste the join URL.
- The app shows: joined or not (and why not), the run, the round, ms per step, and "matmuls: bf16 on the accelerators"
  (or "float32" when forced, or when the phone has no Metal 4 tensor ops). It keeps the screen awake while joined.
- A switch forces float32 matmuls (our own kernels), for comparisons. It takes effect at the next join.
- On the dashboard the phone appears like any other device, labelled as the iPhone app with its matmul inputs (bf16 or
  float32), and it trains in the same runs as the browsers, in every mode the browser devices support.
- A second mode, **Test**, works like the browser's bench page (`device/bench/agent.html`): the app waits for jobs this PC
  queues (`POST /bench/queue` with `"device": "wgdt-ios"`), runs them and sends the results back
  (`runs/bench/<date>.jsonl`). Kernel checks, step timings and kernel experiments run this way **without reinstalling
  the app** (below, "Testing without reinstalling").
- It's installed from Xcode on the Mac, signed with the user's Apple ID (a free one: reinstall every 7 days).

## Goals

1. The app is a full device: everything a browser device does under spec/protocol.md (protocol 6: sync, async and
   streaming rounds, float16 transfers, compressed uploads, the weights cache, prefetch, merges, errors and
   reconnects), so a run can mix it with browsers freely.
2. Every graph a browser device can train, the app can train, with the **same kernels** for every operation except
   matmuls. No operation gets a hand-written second implementation.
3. `mm`, `addmm` and `bmm` nodes (and the partial matmuls of split-K) run on tensor ops with bfloat16 inputs, float32
   sums and float32 outputs. Everything else stays float32.
4. The host checks the app against M3 as tightly as it checks browsers (below, "Checking against M3").
5. Tests run on the phone from this PC without reinstalling the app, for any change to the JavaScript, the Metal
   kernels or the test graphs (the user's requirement, 2026-12-31). Only a change to the app's Swift code needs a
   reinstall, and the Swift code is kept generic so that's rare.
6. Success: Baby GPT (`configs/nanogpt-baby-lan.toml`) trains over the LAN with the app on the iPhone plus the PC in
   Chrome; the app passes the M3 check; its step time is at most half the phone's browser step (5.9 ms), measured by
   the probe's `gpu_ms` in the run log; and validation loss per round matches a float32 run within seed noise.

## Non-goals

- App Store, TestFlight, other people's phones, polish beyond a working status screen.
- Training in the background or with the screen locked (iOS stops GPU work there; the browser has the same limit).
- The Neural Engine, Core ML, float16 matmul inputs, 16-bit anywhere outside matmuls.
- Convolutions on tensor ops (they stay on our float32 matmul kernels: their tiles load through WGSL expressions,
  `tiles` in device/kernels/matrix.js, which tensor ops can't read). A later step if convolution models matter here.
- iPads and Macs as app devices (the code builds for macOS for testing; joining from a Mac is not a goal).
- Android.

## Anti-goals (a failure even if it trains)

- An operation that gives different results in the app than in the browser, other than matmul input rounding.
- A second copy of the kernel generators, lowering or buffer planning that can drift from the browser's.
- Anything that changes what browser devices send, receive or compute.
- A device that fails silently: a graph with an operation the app can't run is refused with `unsupported_ops`, as in
  the browser; a GPU error is reported as one.
- The same job on the same phone giving different bits from run to run (the project's determinism rule:
  CLAUDE.md, "Entries aimed at one target are added in their own order").

## Constraints

- Specs change before code, and only with the user's confirmation (below, "Spec changes").
- WebGPU's secure-context rule doesn't apply, but the host's HTTPS certificate is self-signed (`ensure_cert`).
- No JIT in iOS apps: JavaScriptCore runs interpreted there, so JavaScript may only run at load time and per message,
  never per step or per byte of a tensor set.
- The Mac is the only machine that builds the app. This PC drives it over SSH. The Mac's clone of the repo belongs to
  another session: build from a separate checkout or a copy (as the spike did).
- Installing on the phone needs the user (Xcode signing; it failed from SSH with errSecInternalComponent).

## Approaches considered

1. **A Swift app that reuses the kernel generators (chosen by the user).** The JavaScript that lowers a graph, plans its
   buffers and generates every kernel's WGSL runs unchanged inside the app in JavaScriptCore, at load time. naga (the
   WGSL compiler wgpu uses on Apple devices) translates each kernel to Metal Shading Language. Matmul nodes get
   tensor-ops kernels instead. Swift does the GPU work per step, the network and the tensor encoding. Reuses every
   operation's kernel; costs a Swift port of the runtime's step loop and the agent (~1,000 lines of JavaScript today),
   a Rust toolchain on the Mac to build naga, and a dependency on naga translating our WGSL faithfully.
2. **The whole browser device code unchanged in the app**, on a native WebGPU library (wgpu) with JavaScript bindings,
   plus shims for WebSocket, fetch, IndexedDB and compression streams. Most reuse, but a large binding layer, and wgpu
   would need patching to compile tensor-ops kernels (Metal 4 compiler settings). Also, interpreted JavaScript issuing
   ~1,300 GPU calls per step would cost milliseconds per step. Not chosen.
3. Ruled out: the browser page in an app with native matmuls (every matmul's data would cross between the browser's
   GPU memory and the app's), and hand-writing ~300 operations in Metal (a second implementation that drifts).

## Design

### Split between JavaScript and Swift

**JavaScript (unchanged browser code, run in JavaScriptCore at load time):** `lower.js`, `plan.js`, the kernel
generators (`gpu.js` `generateNode`, `kernels/`), and the pure parts of `autotune.js` (`pickMatmul`, `median`). The
runtime's `#build` does more than generate: it works out views, pinned values, the buffer plan and which nodes are
matmuls. That pure part moves into one exported function (in `runtime.js` or a new `device/prepare.js`) that both
the browser runtime and the app call, so the app never re-implements it:

`prepareGraph(ir, options) -> { nodes, parts: [{ node, code, refs, out, numel, workgroups, scratch? }], metas,
pinned, viewOf, plan: { slotBytes, slotOf }, matmulNodes }`, with `options.matmul` in `tiled | reg8` per variant.

The browser runtime keeps its behaviour exactly (its tests prove it); it only calls the new function.

**Swift (native, `ios/` in the repo):**
- *Runtime:* allocates the planned buffers (`MTLBuffer`, shared storage), compiles each part's WGSL through naga into a
  `MTLComputePipelineState`, and records the step as a list of dispatches (pipeline, buffers, threadgroups, workgroup
  size from the WGSL). It runs chunks, sets and reads weights, computes changes and merges, with the same contract as
  the browser runtime's `setWeights`, `runChunk`, `readWeights`, `readChanges`, `merge`, `destroy` (runtime.js).
  Steps per command buffer as `stepsPerSubmit`. Chunk upload as `data.js` `uploadChunk`; float16 decode and the
  change encoding (transfer.js) either as their WGSL through naga, or natively on the CPU. Results must be the same
  bits as the browser's kernels would give.
- *Matmuls:* for each `mm`, `addmm`, `bmm` node (and `_splitk` parts), a conversion kernel writes each operand as
  bfloat16 (round to nearest even, as `torch.Tensor.to(torch.bfloat16)`) into a scratch buffer, and a `matmul2d`
  kernel (64x64 tiles, `execution_simdgroups<4>`, the spike's fastest) computes the float32 output, adding `addmm`'s
  bias and honouring transposed operands (`{ ref, t: true }`, lower.js) and split-K's K ranges. The scratch buffers
  join the buffer plan (they are short-lived values), so memory grows by at most the 16-bit copies of live operands.
  Graphs with no matmuls are unaffected.
- *Float32 kernels:* our `tiled` and `reg8` matmuls still run every convolution that runs as a matmul, and all matmuls
  when forced to float32. The app picks between them as the browser does (paired whole-step timing, `pickMatmul`,
  remembered per graph and GPU, here in a file instead of IndexedDB).
- *Agent:* a Swift port of `agent/agent.js` and `agent/worker.js` (protocol logic, prefetch, the weights cache, merges,
  reconnects every 2 s, the out-of-memory retry), and of `encoding.js` (tensor sets, byte planes, float16 with
  `scale_exp`, gzip, the SHA-256 content ID). Downloads ask for gzip (no zstd: `Accept-Encoding: gzip`), which the
  host already serves. The Swift agent is tested against the same cases as `tests/agent.test.js`.
- *App:* a SwiftUI screen (status, the float32 switch, Join or Test mode, QR scan or URL entry), the idle timer off
  while joined or testing.

The Metal source of the app's own kernels (the tensor-ops matmuls and the bfloat16 conversion) is **not compiled into
the app**: it lives in the repo as `.metal` files (`ios/shaders/`), the host serves them (`/ios/shaders/`, a static route
next to `/device/`), and the app compiles them at load with `makeLibrary(source:)`, as the spike did. So the app runs
whatever kernels the host has, like the browser.

Where the JavaScript comes from: the app fetches the device JavaScript from the host it joins (`/device/...`, as the
browser does), so app and host can't run different generators. JavaScriptCore loads it as ES modules through its
module loader. (Builder's call to bundle it instead if the module loader fights back; then the build step bundles
the same files.)

### Testing without reinstalling

Everything a test exercises, other than the Swift machinery, comes from the host when the job runs: the device
JavaScript (lowering, planning, every kernel generator), the app's Metal kernels (`/ios/shaders/`), the bench graphs
(`/fixtures/bench/`) and M3's fixtures (`/fixtures/ir/`, `/fixtures/kernels/`, `/fixtures/transfer/`, already served for
the browser's checks). Each job fetches them again, so a change on this PC is on the phone at the next job.

Test mode polls `GET /bench/next` (its `User-Agent` holds `wgdt-ios`, so jobs say `"device": "wgdt-ios"`), runs the
job and posts `POST /bench/result`, as `device/bench/agent.html` does; the queue (host/coordinator/bench_queue.py) is
unchanged. Jobs are data, not code. The kinds:

| `kind` | Job | Result |
|---|---|---|
| `bench` (default) | `graph` (a bench graph), `steps`, `matmul` (`bf16`, `tiled`, `reg8` or `auto`) | as the browser's bench (page.js `bench`): ms per step, GFLOP/s, kernels, load time, time by op, the matmul choice |
| `check` | `fixture` (an M3 fixture graph or op family), `matmul` | the nodes whose outputs differ from M3's, with their errors (empty when it matches) |
| `matmul` | `M`, `K`, `N`, `kernel` (`bf16`, `tiled`, `reg8`), `split` | as `matmulTiming` (device/tests/cases.js): ms, TFLOP/s, error against float64 |
| `msl` | Metal source, entry point, function constants, buffers (sizes, fill), grid and threadgroup size, `reps` | GPU ms per dispatch and a checksum of each output buffer: for kernel experiments like the spike, from this PC |

A job's failure (a compile error, a GPU error) comes back as `{ error }` with the full message, never a crash. New
kinds need a reinstall, so the four above are meant to cover kernel work: `msl` runs any kernel, `matmul` and `bench`
time ours, `check` proves them correct.

### Checking against M3

A bfloat16 device can't pass today's check against M3 (verify.py), which compares float32 losses. Instead of a looser
tolerance, M3 computes what the device computes: for a device whose matmul inputs are bfloat16, M3 rounds the inputs
of every `mm`, `addmm` (not the bias) and `bmm` to bfloat16 before multiplying in float32. The products of two
bfloat16 numbers are exact in float32, so what's left is float32 summation order, the same kind of difference a
browser device has. The check keeps `verify_tolerance` and `round_tolerance` as they are. If the first measurements
show tensor ops summing differently enough to fail, a separate tolerance for bfloat16 devices is the fallback, chosen
from those measurements and confirmed with the user. **Outcome (2026-12-31):** they did (Baby GPT on the Mac: 4.3e-4 and
1.9e-3 and 4.9e-2; M3 against itself in bfloat16 with only the summation order changed: up to 6.6e-2 in 16 steps,
4.4e-5 in the first 4), so a bfloat16 device's first 4 steps are checked, against 1e-3 (`bf16_verify_steps`,
`bf16_verify_tolerance`; user's choice; docs/assumptions.md, "Live verification").

Training itself was checked: Baby GPT with every matmul's inputs rounded to bfloat16 trained as well as float32
(docs/benchmarks.md, "Mixed precision"). Mixing such devices with float32 ones in one run is new, so success goal 6
measures it.

### Spec changes (to confirm with the user, then update spec/protocol.md before code)

1. `hello` gains `matmul_inputs`: `"bfloat16"` or `"float32"`; absent means `"float32"` (every browser). The host
   records it per device, shows it on the dashboard, writes it to the run log's device events, and M3 uses it for that
   device's checks. Unknown values are refused (`welcome.reason: "matmul_inputs"`), since M3 couldn't check them.
2. `hello.machine.platform` is `"iOS"`, `user_agent` `"wgdt-ios/<app version>"`; `gpu` comes from `MTLDevice` (vendor
   `apple`, description its name, `is_fallback` false), `limits` from `maxBufferLength`. No change to the format.
3. `probe_result.matmul` is unchanged: it reports the float32 kernel (`tiled` or `reg8`) the app chose for the
   matmuls that stay float32; absent when none do.
No protocol version change: fields are added, and the protocol already ignores unknown fields.

### Trusting the host

The host's certificate is self-signed. The app accepts it only for a private-network address (as `is_local` decides on
the host) and pins its SHA-256 on first use, showing the fingerprint; a different certificate for that address later
is refused until the user clears it. (My call: the simplest rule that doesn't accept any certificate from anywhere.)

### Testing

- **JavaScript:** `prepareGraph` gets node tests, and the browser suite proves the runtime is unchanged.
- **naga and kernels, on the Mac (no phone):** the Swift package builds for macOS. A command-line check runs every
  node of the kernel fixtures (`fixtures/kernels/`, from `scripts.make_fixtures` and `scripts.make_kernel_cases`) through
  naga and Metal and compares with M3's tensors, as `device/tests/ops-families.test.js` does in Chrome, with float32
  matmuls and then with bfloat16 matmuls against M3's bfloat16 rounding. The M4 has Metal 4 tensor ops (without the
  accelerators), so the bfloat16 path runs there too.
- **Matmul kernels:** odd sizes, transposed operands, bias, split-K, as `device/tests/kernels.test.js` checks ours;
  the same job twice gives the same bits.
- **Agent:** the cases of `tests/agent.test.js`, ported, against a fake host.
- **Host:** `matmul_inputs` in hello, refusal of unknown values, M3's bfloat16 rounding (pytest).
- **End to end, on the Mac:** the real host on the PC, the app's macOS build as a client, a spiral run and a Baby GPT
  run, checked against M3.
- **On the phone (the user installs it once):** Test-mode jobs from this PC: `check` over every fixture, `matmul` over
  the comparison shapes, `bench` of every bench graph; then the success run (goal 6).

### Project layout (builder's call within this)

`ios/` in the repo: a Swift package (the runtime, matmuls, agent, encoding, the test runner, naga bridge; a macOS
check tool that runs the same test jobs), `ios/shaders/` (the app's Metal kernels, served by the host), the Xcode app
project, and `ios/naga/`: a small Rust crate wrapping naga's WGSL-to-MSL translation behind one C function,
built as a static library for iOS and macOS. naga's version is pinned. Rust is installed on the Mac with `rustup`
(user approval needed). New module M12 in docs/plans.md and a section in docs/issues.md.

## Risks

- naga's translation of our WGSL: atomics (index writes), workgroup memory, large arrays. The fixture check finds it.
  Fallback for one kernel: a small rewrite of its WGSL that both browsers and naga accept.
- Tensor-ops results that differ between runs (determinism) or from M3's rounding more than expected.
- The bfloat16 conversion pass eats part of the gain (the spike timed matmuls on inputs already in 16 bits).
- JavaScriptCore load time for large graphs (interpreted): `nanogpt-char` generation might take seconds.
- iOS killing the app for memory: `cache_bytes` from `os_proc_available_memory()` / 4 (my call), and the planned
  buffers' size is reported at load.
- A free Apple ID's 7-day signing: the app stops opening until it's reinstalled from Xcode.

## Left to the builder

The Swift structure inside `ios/`, how dispatches are recorded, CPU or GPU for the float16 and change encoding (same
bits either way), the conversion kernel's design, the tensor-ops tile (64x64 bfloat16 was fastest), naga's version,
and the exact fields of each test job.
