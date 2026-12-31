# Native iPhone Device App (M12) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A native iPhone app that trains in the same runs as browser devices, with bfloat16-input matmuls on the GPU's
neural accelerators, and a Test mode this PC drives without reinstalling the app.

**Architecture:** The browser's load-time JavaScript (lowering, buffer planning, every kernel generator) runs unchanged
in JavaScriptCore inside the app; naga translates each generated WGSL kernel to Metal; matmuls run on Metal 4 tensor
ops from `.metal` files the host serves. Swift does the per-step GPU work, the protocol, and the tensor encoding.

**Tech Stack:** Swift 6.4 / SwiftUI / Metal 4 (MetalPerformancePrimitives), JavaScriptCore, Rust + naga (static
library), Xcode 27.3 on the Mac M4; Python host (aiohttp, torch), device JavaScript (node tests, headless Chrome).

**Spec:** `docs/superpowers/specs/2026-12-31-iphone-app-design.md`

## Global Constraints

- Branch `iphone-app`, created from `matmul-tuning` (which holds the design and `matmulTiming`). Never commit on main.
- Browser devices must not change in what they send, receive or compute; the browser suites stay green unchanged.
- `hello.matmul_inputs`: `"bfloat16"` or `"float32"`; absent = `"float32"`; anything else is refused with
  `welcome.reason: "matmul_inputs"`. No protocol version change (stays 6).
- bfloat16 matmuls: inputs of `aten.mm.default`, `aten.addmm.default` (not its bias, arg 0) and `aten.bmm.default`,
  including split-K partials, rounded to bfloat16 round-to-nearest-even (as `torch.Tensor.to(torch.bfloat16)`); float32
  sums and outputs. Convolutions stay float32 on `tiled`/`reg8`.
- Determinism: the same job on the same device gives the same bits.
- JavaScript in the app runs only at load time and per message, never per step or per tensor byte.
- App identity: `User-Agent` and `hello.machine.user_agent` = `wgdt-ios/<CFBundleShortVersionString>`;
  `hello.machine.platform` = `"iOS"` (`"macOS"` for the Mac build); Test-mode jobs are addressed `"device": "wgdt-ios"`.
- Deployment targets: iOS 26.0, macOS 26.0 (Metal 4 tensor ops).
- All Swift builds and tests run on the Mac over `ssh mac`, in `~/wgdt-ios` (a copy synced from this PC with
  `ios/sync-to-mac.sh`). Never touch `~/WebGPU-Distrubuted-Inference` or `~/matmul-bench-ios` on the Mac.
- Installing on the phone needs the user (Xcode signing); everything else is checked on the Mac first.
- Keep the Mac's SSH details, IP addresses and network names out of committed files.
- Swift test command (on the Mac): `cd ~/wgdt-ios/ios/WGDT && swift test 2>&1 | tail -20`.
- Host tests: `python -m pytest -q -p no:logging`; device tests: `npm test` in `device/`.

## Review Focus

1. The host's certificate changes (a new `certs/` after a reinstall): the app must refuse with a clear message naming
   both fingerprints and offer to forget the old one, not fail silently or accept it. Test in Task 11.
2. A graph bigger than the phone's memory (`nanogpt-char` b64): the app reports `limit_exceeded` / a `RangeError`-style
   out-of-memory error as the browser does (the agent's retry), never crashes. Test in Task 8.
3. A graph with an operation no generator covers: `unsupported ops: ...` reaches the host as `unsupported_ops`.
   Test in Task 11.
4. The app goes to the background mid-job (screen lock): the command buffer fails; the job ends with `gpu_error`, the
   app reconnects when it comes back. Test in Task 11 (a runtime that throws the Metal error).
5. A bad Test-mode job (Metal source that doesn't compile, a missing graph): the result is `{ error }` with the full
   message and the app keeps polling. Test in Task 12.

---

### Task 1: Spec, module and docs

**Files:**
- Modify: `spec/protocol.md` ("Joining": `hello` example and text, `welcome` refusal reasons)
- Modify: `docs/plans.md` (module list: M12 row; status checklist: build steps for M12)
- Modify: `docs/issues.md` (new section "M12 iPhone app": naga fidelity, tensor-ops determinism, bf16 conversion cost, JSC load time, memory, 7-day signing)

- [ ] **Step 1:** In `spec/protocol.md`, add `"matmul_inputs": "bfloat16"` to the `hello` example and a paragraph:
  values `"bfloat16"` (the device rounds the inputs of every mm, addmm (not the bias) and bmm to bfloat16, sums and
  outputs float32) or `"float32"`; absent means `"float32"`; the host checks such a device against M3 with the same
  rounding; any other value is refused with `"reason": "matmul_inputs"`. Add `"matmul_inputs"` to the `welcome`
  refusal list. State that the iPhone app reports `machine.platform: "iOS"` and `user_agent: "wgdt-ios/<version>"`.
- [ ] **Step 2:** `docs/plans.md`: an M12 row "iPhone app (Swift + device JS)": graph + weights + jobs (protocol) →
  results; the browser's kernels via naga, tensor-ops matmuls; tested alone with the macOS build against M3 fixtures.
  Add unchecked status lines for Tasks 2-14 grouped as "M12: host + M3", "M12: Swift runtime", "M12: agent + app",
  "M12: on the phone".
- [ ] **Step 3:** Commit: `git commit -m "spec: hello.matmul_inputs (bfloat16 devices); docs: M12 iPhone app module" -- spec/protocol.md docs/plans.md docs/issues.md`

### Task 2: Host accepts `matmul_inputs`

**Files:**
- Modify: `host/coordinator/server.py` (`_hello`), `host/coordinator/netdevice.py` (`NetDevice.__init__`), the
  `joined` event (wherever `gpu` is logged for a device), `dashboard/state.js`, `dashboard/app.js`
- Test: `tests/host/test_server.py` (or the file that tests `_hello` refusals), `device/tests/dashboard.test.js`

**Interfaces:**
- Produces: `NetDevice.matmul_inputs: str` (`"bfloat16"` | `"float32"`); `MATMUL_INPUTS = {"bfloat16", "float32"}` in
  server.py; the device's joined event carries `matmul_inputs`; dashboard device state `matmulInputs`.

- [ ] **Step 1: Write the failing tests**
  - `test_hello_matmul_inputs_bfloat16_is_accepted_and_recorded`: hello with `"matmul_inputs": "bfloat16"` → welcome
    `accepted: True`, the NetDevice's `matmul_inputs == "bfloat16"`, the joined event has `matmul_inputs: "bfloat16"`.
  - `test_hello_without_matmul_inputs_is_float32`: → `matmul_inputs == "float32"`.
  - `test_hello_unknown_matmul_inputs_is_refused`: `"float16"` and `7` → `accepted: False, reason: "matmul_inputs"`,
    socket closed, a `refused` event with that reason.
  - dashboard: a joined event with `matmul_inputs: "bfloat16"` and `machine.platform: "iOS"` makes the device row
    read `iPhone app · bf16` after the GPU description; a browser device's row is unchanged.
- [ ] **Step 2:** Run `python -m pytest -q -p no:logging -k matmul_inputs -n 0` → FAIL; `npm test -- tests/dashboard.test.js` in `device/` → FAIL.
- [ ] **Step 3:** Implement: in `_hello`, after the refusal check, `elif msg.get("matmul_inputs", "float32") not in MATMUL_INPUTS: reason = "matmul_inputs"`; NetDevice reads it; event and dashboard as tested.
- [ ] **Step 4:** Run the same commands → PASS; then the full host suite and `npm test` → all pass.
- [ ] **Step 5:** Commit: `git commit -m "host: hello.matmul_inputs, refused when unknown, shown on the dashboard" -- <files>`

### Task 3: M3 rounds matmul inputs for bfloat16 devices

**Files:**
- Modify: `host/interp/run.py` (`_execute`, `run_step`, `run_chunk`), `host/coordinator/verify.py` (`_round`, `check`),
  `host/coordinator/engine.py` (`_check` passes the device's value), `scripts/make_fixtures.py` (`--matmul-inputs`)
- Test: `tests/host/test_interp_bf16.py`, `tests/host/test_verify.py`

**Interfaces:**
- Produces: `run_step(..., matmul_inputs: str = "float32")`, `run_chunk(..., matmul_inputs: str = "float32")`,
  `check(..., matmul_inputs: str = "float32")`; fixtures `fixtures/kernels/spiral_probe_bf16/` and
  `fixtures/kernels/gpt_tiny_adamw_probe_bf16/` in the same layout as their float32 twins (Task 8 and 9 consume them).

- [ ] **Step 1: Write the failing tests**
  - `test_mm_bfloat16_rounds_both_inputs`: an IR with one `aten.mm.default` on a = [[1 + 2**-10]], b = [[3.0]] →
    float32 gives `3 + 3*2**-10`, bfloat16 gives exactly `3.0`.
  - `test_addmm_bias_is_not_rounded`: bias `1 + 2**-10`, a, b exact in bf16 → the bias's low bits survive.
  - `test_bmm_rounds` and `test_split_k_shape_irrelevant` (an mm with K = 512: equals `(a.bfloat16().float() @ b.bfloat16().float())`).
  - `test_default_is_float32_unchanged`: `run_chunk` on the spiral fixture with and without `matmul_inputs="float32"` is bitwise equal to today's.
  - `test_check_uses_matmul_inputs`: `check()` with device losses from a bfloat16 M3 run passes with
    `matmul_inputs="bfloat16"` and fails (error > tolerance) with `"float32"` on gpt_tiny_adamw.
  - engine: two devices in one round, one `bfloat16` one `float32`: each verify call gets its own device's value.
- [ ] **Step 2:** Run `python -m pytest -q -p no:logging tests/host/test_interp_bf16.py tests/host/test_verify.py -n 0` → FAIL.
- [ ] **Step 3:** In `_execute`, for those three ops when `matmul_inputs == "bfloat16"`, replace the matrix operands
  (mm, bmm: args 0 and 1; addmm: args 1 and 2) with `x.to(torch.bfloat16).to(torch.float32)` before the call.
  Thread the parameter through `run_step`, `run_chunk`, `_round`, `check`, `engine._check` (the device's
  `matmul_inputs`), and `scripts/make_fixtures.py` (`--matmul-inputs bfloat16` writes the two `_bf16` dirs).
  Generate the fixtures.
- [ ] **Step 4:** Run the Step 2 command → PASS; full host suite → pass.
- [ ] **Step 5:** Commit (code, tests, the two fixture dirs): `"M3: bfloat16 matmul inputs for bfloat16 devices; their fixtures"`.

### Task 4: `prepareGraph`, the runtime's pure load step, shared with the app

**Files:**
- Create: `device/prepare.js`
- Modify: `device/runtime.js` (`#build` calls `prepareGraph`)
- Test: `device/tests/prepare.test.js` (node, no browser)

**Interfaces:**
- Produces: `export function prepareGraph(ir, { matmul = 'tiled', fuse, views, splitK } = {})` →
  `{ nodes, metas: Map, parts: [{ node: name, op, code, refs, out, numel, workgroups, scratch? , matmul? }], pinned: string[], viewOf: [[view, source]], plan: { slotBytes: number[], slotOf: [[name, slot]] }, matmulNodes: string[] }`
  — plain arrays (no Maps) in what crosses to Swift: `parts`, `pinned`, `viewOf`, `plan`, `matmulNodes`. Must import
  nothing that touches WebGPU globals at module load.

- [ ] **Step 1: Write the failing tests** (node): for `fixtures/ir/spiral_mlp` and `fixtures/ir/gpt_tiny_adamw`,
  `prepareGraph(ir, { matmul: 'tiled' })` returns parts whose `code` equals `generateNode` of the lowered nodes, the
  same plan `planBuffers` gives, `matmulNodes` lists every mm/addmm/bmm and conv-as-matmul; `{ matmul: 'reg8' }`
  changes only matmul parts' code; importing `device/prepare.js` in node (no `navigator`, no `GPUBufferUsage`) works.
- [ ] **Step 2:** `node --test tests/prepare.test.js` in `device/` → FAIL (no module).
- [ ] **Step 3:** Move the pure part of `Runtime#build` into `prepareGraph`; `#build` keeps buffer creation,
  compiling, timing and the matmul cache, consuming `prepareGraph`'s result.
- [ ] **Step 4:** `node --test tests/prepare.test.js` → PASS; `npm test` → all pass (runtime unchanged).
- [ ] **Step 5:** Commit: `"device: prepareGraph, the runtime's pure load step (for the iPhone app)"`.

### Task 5: naga as a static library, and the Swift package skeleton

**Files:**
- Create: `ios/naga/Cargo.toml`, `ios/naga/src/lib.rs`, `ios/naga/include/wgdt_naga.h`, `ios/naga/build.sh`
- Create: `ios/WGDT/Package.swift`, `ios/WGDT/Sources/WGDTCore/Naga.swift`, `ios/WGDT/Tests/WGDTCoreTests/NagaTests.swift`
- Create: `ios/sync-to-mac.sh`, `ios/README.md`, `.gitignore` entries (`ios/naga/target/`, `ios/naga/lib/`, `ios/WGDT/.build/`)

**Interfaces:**
- Produces: C `WgdtMsl wgdt_wgsl_to_msl(const char *wgsl, uint32_t n_buffers); void wgdt_free(WgdtMsl);` with
  `typedef struct { char *msl; char *error; char *entry; uint32_t workgroup[3]; } WgdtMsl;`. Binding rule: WGSL
  `@group(0) @binding(i)` → MSL `[[buffer(i)]]`; buffer sizes for bounds checks at `[[buffer(n_buffers)]]`
  (naga `BoundsCheckPolicy::ReadZeroSkipWrite`, the sizes buffer naga asks for); MSL language 3.0.
  Swift: `struct MSLKernel { let source: String; let entry: String; let workgroup: MTLSize }`,
  `enum Naga { static func translate(_ wgsl: String, buffers: Int) throws -> MSLKernel }` (throws `NagaError(message)`).
- `ios/sync-to-mac.sh`: tars the repo minus `.git`, `node_modules`, `runs/`, `ios/**/target`, `.build` into `~/wgdt-ios`
  on `mac` (rsync-like: extract over, delete removed files under `ios/` and `device/`).

- [ ] **Step 1:** On the Mac (approved): `curl https://sh.rustup.rs -sSf | sh -s -- -y`, then
  `rustup target add aarch64-apple-ios aarch64-apple-darwin`. Expected: `rustc --version` prints a version.
- [ ] **Step 2: Write the failing test** `NagaTests.testMulKernelTranslatesAndRuns`: the WGSL `generateNode` makes for
  `aten.mul.Tensor(x, 2)` over 1,000 floats (saved as a test resource by a node one-liner in the test's README step)
  translates, compiles with `MTLDevice.makeLibrary(source:)`, runs on 0..999 and gives `2x` exactly; and
  `testBadWGSLThrowsWithMessage`: `"fn main( {"` throws `NagaError` whose message contains `expected`.
- [ ] **Step 3:** `ios/sync-to-mac.sh && ssh mac 'cd ~/wgdt-ios/ios/WGDT && swift test'` → FAIL (no library).
- [ ] **Step 4:** Implement `lib.rs` (naga pinned with `=` in Cargo.toml, features `wgsl-in`, `msl-out`; validator
  with all capabilities our kernels need), `build.sh` (static libs for both targets into `ios/naga/lib/`, an
  xcframework), `Package.swift` (binary target from the xcframework; `WGDTCore` library; platforms iOS 26, macOS 26).
- [ ] **Step 5:** Same command → PASS.
- [ ] **Step 6:** Commit: `"ios: naga WGSL-to-Metal bridge and the Swift package"`.

### Task 6: Device JavaScript in JavaScriptCore

**Files:**
- Create: `ios/WGDT/Sources/WGDTCore/Kernels.swift` (`JSKernels`), `ios/WGDT/Tests/WGDTCoreTests/KernelsTests.swift`

**Interfaces:**
- Consumes: `prepareGraph` (Task 4).
- Produces: `final class JSKernels { init(source: ModuleSource) throws; func prepare(irJSON: Data, matmul: String) throws -> PreparedGraph }`,
  `enum ModuleSource { case directory(URL); case host(URL) }` (host: fetches `<host>/device/<path>` with the pinned
  session of Task 11; tests use the directory), `struct PreparedGraph: Decodable` mirroring `prepareGraph`'s plain
  result. JS exceptions become `JSError(message)` (`unsupported ops: ...` passes through verbatim).

- [ ] **Step 1: Probe (decides the loader):** load `device/prepare.js` as an ES module through JSContext's module
  loader (`JSScript` of type module, `moduleLoaderDelegate`). If either isn't available from Swift, use the fallback:
  a module flattener in Swift that rewrites the device code's `import { a, b } from './x.js'`, `export function|const|class`,
  and `export { a }` forms into one script with per-module scopes. Ledger the result as a ruling.
- [ ] **Step 2: Write the failing test** `testPrepareMatchesNode`: for `spiral_mlp` and `gpt_tiny_adamw`,
  `prepare(...)` equals the JSON the node one-liner `node -e "import('./prepare.js').then(m => console.log(JSON.stringify(m.prepareGraph(ir, {matmul:'tiled'}))))"`
  prints on the Mac (run by the test via `Process`); `testUnsupportedOpMessage`: an IR with op `aten.fake.default`
  throws `JSError` starting `unsupported ops` (or the generator's `no kernel for aten.fake.default`, mapped to it as
  the browser runtime does); `testLoadTimeReported`: `nanogpt-char_b64` prepares in under 30 s (log the time).
- [ ] **Step 3:** sync + `swift test --filter KernelsTests` → FAIL.
- [ ] **Step 4:** Implement `JSKernels` per the probe's ruling.
- [ ] **Step 5:** Same → PASS. **Step 6:** Commit `"ios: run the device's kernel generators in JavaScriptCore"`.

### Task 7: Swift runtime, float32, node by node

**Files:**
- Create: `ios/WGDT/Sources/WGDTCore/GPU.swift` (buffers, pipelines from `MSLKernel`, dispatch lists),
  `ios/WGDT/Sources/WGDTCore/NodeCheck.swift`, `ios/WGDT/Sources/WGDTCore/Encoding.swift` (decode only here),
  `ios/WGDT/Sources/wgdt-check/main.swift`, tests `NodeCheckTests.swift`

**Interfaces:**
- Produces: `final class GPU { init() throws; func compile(_ k: MSLKernel) throws -> MTLComputePipelineState; func buffer(bytes: Int) throws -> MTLBuffer }`;
  `struct Dispatch { pipeline; buffers: [MTLBuffer]; sizes: MTLBuffer; grid: MTLSize; group: MTLSize; label: String; op: String }`;
  `func checkFamily(fixtureDir: URL, kernels: JSKernels, matmul: String) throws -> [Mismatch]` with
  `struct Mismatch: Codable { node: String; error: Double; message: String }`, comparing as
  `device/tests/compare.js` `compareTensors` does (same tolerances). `TensorSet.decode(Data) throws -> [String: Tensor]`
  per `spec/encoding.md` (byte planes, float16 with `scale_exp`). CLI: `wgdt-check family <dir> [--matmul tiled|reg8]`
  prints mismatches as JSON lines and exits 1 if any.

- [ ] **Step 1: Write the failing tests:** `testEncodingVectors`: every vector in `fixtures/transfer/` decodes to the
  values `device/tests/cases.js` `transferVectors` expects; `testFamiliesMatchM3`: `checkFamily` over each of
  `FAMILIES` (cases.js: `ops_maths`, `ops_reductions`, `ops_indexing`, `ops_images`, `ops_noise`, `ops_layers`,
  `ops_losses`, `ops_fourier`) and the zoo fixtures returns `[]`, with `tiled` and with `reg8`.
- [ ] **Step 2:** → FAIL. **Step 3:** Implement: each part's WGSL → `Naga.translate` → pipeline; each node runs
  on the fixture's recorded inputs (as `runRealNodes` / the family checks do in cases.js), outputs compared.
- [ ] **Step 4:** → PASS. A kernel naga mistranslates: rewrite its WGSL generator so both Chrome and naga accept it,
  with the browser suite green; ledger each. **Step 5:** Commit `"ios: every kernel family runs through naga and matches M3 on the Mac"`.

### Task 8: Swift runtime, whole graphs (float32)

**Files:**
- Create: `ios/WGDT/Sources/WGDTCore/Runtime.swift`, `ios/WGDT/Sources/WGDTCore/MatmulChoice.swift`, tests `RuntimeTests.swift`

**Interfaces:**
- Consumes: `JSKernels.prepare`, `GPU`, `TensorSet`.
- Produces: `final class Runtime { static func load(ir: Data, kernels: JSKernels, gpu: GPU, options: RuntimeOptions) async throws -> Runtime; func setWeights(_ w: [String: Tensor]) async throws; func runChunk(_ chunk: [String: Tensor], hyper: [String: Double]) async throws -> ChunkResult; func readWeights(_ names: [String]?) async throws -> [String: Tensor]; func readChanges(_ names: [String]?) async throws -> [String: Tensor]; func merge(_ t: [String: Tensor], alpha: Double) async throws; func destroy(); var matmulChoice: MatmulChoice?; var plannedBytes: Int }`
  with `struct ChunkResult { steps: Int; losses: [Float]; gpuMs: Double }`,
  `struct RuntimeOptions { matmul: String = "auto"; matmulInputs: MatmulInputs = .float32; cacheDir: URL? }`,
  `enum MatmulInputs: String { case bfloat16, float32 }`, errors `RuntimeError.outOfMemory(String)`,
  `.limitExceeded(String)`, `.gpu(String)`, `.unsupportedOps(String)` (messages as the browser's). Same contract as
  `device/runtime.js` (its doc comments are the spec): float16 sets decoded, `start` buffers for changes, errors
  sticky until a later `setWeights` succeeds. `MatmulChoice` = `{ kernel, tiledMs?, reg8Ms?, remembered }`, timed by
  paired whole steps as `autotune.js` (`timePairs` ported, `pickMatmul` and `median` called in JS), remembered in
  `<cacheDir>/matmul.json` keyed as `matmulKey`.

- [ ] **Step 1: Write the failing tests**, the scenarios of `device/tests/runtime*.test.js` against the same fixtures:
  `probe`, `probe+chunk`, `probe+parts` for `spiral_mlp`, `mnist_mlp`, `mnist_cnn`, `gpt_tiny_adamw`,
  `gpt_tiny_muon`, `gpt_tiny_dropout`, with `matmul` `tiled`, `reg8`, `auto`; `readChanges` and `merge` as
  `runtimeChangeScenario` / `runtimeMergeScenario`; `testSameBitsTwice` (one job twice → identical weights);
  `testTooBigIsLimitExceeded` (a graph whose plan exceeds `maxBufferLength` or the memory budget → `.limitExceeded`
  / `.outOfMemory`, no crash) — Review Focus 2.
- [ ] **Step 2:** → FAIL. **Step 3:** Implement (steps per command buffer as `stepsPerSubmit`; chunk upload as
  `data.js`; float16 decode and change encoding either via their WGSL through naga or on the CPU, with the same bits).
- [ ] **Step 4:** → PASS. **Step 5:** Commit `"ios: Swift runtime trains whole graphs, matches M3 and the browser"`.

### Task 9: bfloat16 matmuls on tensor ops

**Files:**
- Create: `ios/shaders/matmul.metal` (conversion and `matmul2d` kernels), `ios/WGDT/Sources/WGDTCore/TensorMatmul.swift`, tests `TensorMatmulTests.swift`
- Modify: `host/coordinator/server.py` (static route `/ios/shaders/` → `ios/shaders/`), `Runtime.swift`
- Test: `tests/host/test_server.py` (`/ios/shaders/matmul.metal` served)

**Interfaces:**
- Consumes: Task 3's `_bf16` fixtures, Task 8's `Runtime`.
- Produces: `struct ShaderSource { static func load(from: ModuleSource) throws -> String }` (fetches
  `/ios/shaders/matmul.metal`, compiled with MTL language 4.0); with `RuntimeOptions.matmulInputs == .bfloat16`
  every mm/addmm/bmm node and `_splitk` part runs as conversion (float32 → bfloat16 RNE into a planned scratch value)
  + `matmul2d` (64x64 tile, `execution_simdgroups<4>`, float32 out, bias added for addmm, transposes from `{t: true}`,
  split-K's K range); others unchanged. If tensor ops don't compile on the device, `matmulInputs` falls back to
  `.float32` and reports it (hello says `float32`).

- [ ] **Step 1: Write the failing tests:** `testOddSizes`: (M, K, N) in `[1,1,1], [3,5,7], [64,16,64], [65,17,130], [8,1,10], [130,300,65]`
  × every transpose combination × bias on/off × split 1/2/6: equal to a float64 reference on bf16-rounded inputs
  within `1e-5 * (1 + |want|)`; `testConversionIsRNE`: values at ties (`1 + 2**-8`, `1 + 3 * 2**-8`) round to even;
  `testSameBitsTwice`; `testBf16FixturesMatchM3`: `probe+chunk` on `spiral_probe_bf16` and `gpt_tiny_adamw_probe_bf16`
  passes with today's tolerances; host test: GET `/ios/shaders/matmul.metal` → 200.
- [ ] **Step 2:** → FAIL. **Step 3:** Implement. **Step 4:** → PASS (Mac M4: tensor ops compile, no accelerators).
- [ ] **Step 5:** Commit `"ios: bfloat16 matmuls on Metal 4 tensor ops, from host-served shaders"`.

### Task 10: Encoding for the wire (encode, gzip, content ID)

**Files:** Modify `Encoding.swift`; tests `EncodingTests.swift`

**Interfaces:**
- Produces: `TensorSet.encode([String: Tensor], shuffle: Bool) -> Data`, `TensorSet.encodeChange(...)` (float16
  planes with per-tensor `scale_exp`, as `encodeChanges`/`encode_change`), `gzip(Data) -> Data` (one member, as
  `CompressionStream("gzip")`), `contentId(Data) -> String` (SHA-256 hex, CryptoKit).
- [ ] **Step 1:** Tests: round trip of every `fixtures/transfer/` vector; `encode` of the spiral weights is
  byte-identical to `encodeTensorSet` (node one-liner output); `encodeChange` equals `host/transfer.py`'s
  `encode_change` on the same inputs; `gzip` output inflates with Python's `gzip.decompress`; `contentId` of a known
  set equals the host's `content_id`. **Step 2:** FAIL → **Step 3:** implement → **Step 4:** PASS → **Step 5:** commit
  `"ios: tensor sets for the wire: encode, float16 changes, gzip, content ID"`.

### Task 11: The Swift agent and a headless macOS client

**Files:**
- Create: `ios/WGDT/Sources/WGDTCore/Agent.swift`, `HostConnection.swift` (WebSocket, GET /obj, POST /upload, cert pinning), `Hello.swift`
- Create: `ios/WGDT/Sources/wgdt-join/main.swift`; tests `AgentTests.swift`, `PinningTests.swift`

**Interfaces:**
- Consumes: Runtime (8, 9), TensorSet (7, 10), JSKernels (6).
- Produces: `final class Agent` with the behaviour of `device/agent/agent.js` + `worker.js` (message order one at a
  time, `prefetch` and `merge` handled on arrival, the weights cache under `cacheBytes`, streaming merges, the
  out-of-memory retry, error codes `unsupported_ops` / `limit_exceeded` / `gpu_error` as `codeFor`, reconnect every
  2 s keeping the compiled graph). `struct Hello` builds the spec's hello: `gpu` from `MTLDevice`
  (`vendor: "apple"`, `description: device.name`, `is_fallback: false`), `limits.max_buffer_size = maxBufferLength`,
  `machine = { platform, cores, memory_gb, user_agent }`, `cache_bytes = os_proc_available_memory() / 4` on iOS
  (`ProcessInfo.physicalMemory / 8` on macOS), `matmul_inputs`. `device_id` persisted (UserDefaults).
  `final class HostConnection { init(joinURL: URL, pins: PinStore) }`: accepts a self-signed certificate only when the
  host is a private address (10/8, 172.16/12, 192.168/16, 169.254/16, fc00::/7, localhost), pins its SHA-256 on first
  use; a different one later throws `PinError.changed(old: String, new: String)`; `PinStore.forget(host:)`.
  Downloads send `Accept-Encoding: gzip`. `wgdt-join <join url> [--float32]`: the agent on the Mac, logging status lines.

- [ ] **Step 1: Write the failing tests:** each case of `device/tests/agent.test.js`, ported against a fake host
  (send/getObject/upload/loadRuntime injected as in agent.js); `testHelloFields` (the spec's fields and types, including
  `matmul_inputs`); `testUnsupportedOpsReported` (Review Focus 3); `testBackgroundedJobIsGpuError` (a runtime that throws
  the Metal "background execution" error → `error` message code `gpu_error`, then a new hello after reconnect —
  Review Focus 4); `PinningTests`: public address refused, private accepted and pinned, changed cert →
  `PinError.changed` naming both fingerprints, `forget` then accepted (Review Focus 1).
- [ ] **Step 2:** FAIL → **Step 3:** implement → **Step 4:** PASS.
- [ ] **Step 5: End to end on the Mac:** on this PC `python -m host.serve configs/spiral-lan.toml --once`, then on the
  Mac `wgdt-join <join url>` (float32) alongside Chrome on this PC; then `configs/nanogpt-baby-lan.toml` with
  `wgdt-join` (bfloat16) + this PC's Chrome, and `configs/nanogpt-baby-lan-async.toml` the same way. Expected: the runs finish, every `verify` event for the Mac says `ok: true`,
  the dashboard shows the Mac device with `bf16`.
- [ ] **Step 6:** Commit `"ios: the device agent in Swift; wgdt-join, a headless macOS client"`.

### Task 12: Test mode (jobs from the bench queue)

**Files:** Create `ios/WGDT/Sources/WGDTCore/TestJobs.swift`, tests `TestJobsTests.swift`; extend `wgdt-join` with `--test`

**Interfaces:**
- Produces: `final class TestAgent { init(host: HostConnection, kernels: ModuleSource) ; func run() async }` polling
  `GET /bench/next` every 2 s (204 = none), running, `POST /bench/result` with `{ job, ...result }` or
  `{ job, error }`. Fresh JS, shaders and fixtures fetched for every job. Job kinds (field `kind`, default `bench`):
  - `bench`: `{ graph, steps = 4, matmul = "auto" | "bfloat16" | "tiled" | "reg8" }` → `{ stepMs, gflops, flops, kernels,
    loadMs, plannedBytes, byOp, matmulChoice, losses }` (fields as `device/bench/page.js` `bench`).
  - `check`: `{ fixture, matmul }` → `{ mismatches }` (a family name runs `checkFamily`; a runtime fixture runs `probe+chunk`).
  - `matmul`: `{ M, K, N, kernel = "bfloat16" | "tiled" | "reg8", split = 1 }` → `{ ms, tflops, off }` as `matmulTiming`.
  - `msl`: `{ source, entry, constants: [{index, type: "uint"|"float", value}], buffers: [{bytes, fill: "zero"|"random"|"index"}], grid: [x,y,z], group: [x,y,z], reps = 20 }`
    → `{ ms, checksums: [hex SHA-256 of each buffer after one dispatch] }`.
- [ ] **Step 1: Write the failing tests:** each kind against a fake queue; `testBadMSLIsAnError` and
  `testMissingGraphIsAnError` (result `{ error }` containing the compiler's / HTTP message, and the next job still
  runs — Review Focus 5); `testFreshCodeEachJob` (a JS file changed between two jobs is seen by the second).
- [ ] **Step 2:** FAIL → **Step 3:** implement → **Step 4:** PASS; then from this PC queue one job of each kind for
  `"device": "wgdt-ios"` with `wgdt-join --test` on the Mac; results appear in `runs/bench/<date>.jsonl`.
- [ ] **Step 5:** Commit `"ios: Test mode: bench, check, matmul and msl jobs from this PC"`.

### Task 13: The iPhone app

**Files:** Create `ios/App/WGDTApp.xcodeproj` (or an XcodeGen-free hand-made project), `ios/App/Sources/WGDTApp.swift`,
`ContentView.swift`, `Scanner.swift`; `Info.plist` with the camera usage string and local-network usage string.

**Interfaces:** Consumes `Agent`, `TestAgent`, `HostConnection`, `PinStore`.
- Screen: join URL field + "Scan QR" (VisionKit `DataScannerViewController`, QR only), mode picker Join | Test,
  switch "Force float32 matmuls" (applies at next join), Start/Stop, a status block: connection, run, round,
  ms per step, "matmuls: bf16 on the accelerators" | "float32 (forced)" | "float32 (no tensor ops)", last error; a
  pin-changed alert with both fingerprints and "Forget old certificate". `UIApplication.shared.isIdleTimerDisabled`
  true while started.
- [ ] **Step 1:** `xcodebuild -project ios/App/WGDTApp.xcodeproj -scheme WGDTApp -configuration Release -destination generic/platform=iOS CODE_SIGNING_ALLOWED=NO build` on the Mac → `BUILD SUCCEEDED`.
- [ ] **Step 2:** Commit `"ios: the iPhone app (Join and Test modes)"`.

### Task 14: On the phone (with the user), and docs

**Files:** Modify `docs/benchmarks.md` (new section "iPhone app"), `docs/plans.md` (status), `docs/issues.md`,
`docs/assumptions.md` (what the runs decided or assumed), `CLAUDE.md` (Chrome-only line, how to run the app and its
Test mode), `ios/README.md`.

- [ ] **Step 1 (user):** open `ios/App/WGDTApp.xcodeproj` on the Mac, pick the iPhone, Run (signs and installs).
- [ ] **Step 2:** Test mode on the phone; from this PC queue: `check` for every family and both `_bf16` fixtures,
  `matmul` for the four comparison shapes × `bfloat16`/`tiled`/`reg8`, `bench` for every graph in `fixtures/bench/`
  with `bfloat16` and `auto`. Expected: no mismatches; matmul bf16 within 20% of the spike's tensor-ops times (conversion included).
- [ ] **Step 3:** Join mode: `configs/nanogpt-baby-lan.toml` with the phone (bf16) + this PC's Chrome; a float32 run
  of the same config for comparison. Success (design goal 6): finishes; the phone's `verify` events `ok: true`; its
  probe `gpu_ms` ≤ 2.95 ms (half the browser's 5.9 ms); validation loss per round within the two float32 seeds' spread.
- [ ] **Step 4:** Write the results and docs; commit `"docs: the iPhone app on the phone: checks, speed, Baby GPT with bfloat16 matmuls"`.
