// Runs inside the headless Chrome test page: executes kernels on the real GPU and compares with M3's tensors.
// Results cross back to Node via page.evaluate, so everything returned is plain JSON.
import { decodeTensorSet, DTYPES } from '../encoding.js';
import { getDevice, runNode } from '../gpu.js';
import { compareTensors } from './compare.js';

const cases = {};
// fixtures/ir/<name>/ -> its recorded probe step in fixtures/kernels/<dir>/env.wgts
const PROBE = { spiral_mlp: 'spiral_probe', mnist_mlp: 'mnist_probe', mnist_cnn: 'mnist_cnn_probe', cnn_zoo: 'cnn_zoo_probe',
  bench_mlp: 'bench_mlp_probe', gpt_tiny: 'gpt_tiny_probe', gpt_tiny_adamw: 'gpt_tiny_adamw_probe',
  gpt_tiny_muon: 'gpt_tiny_muon_probe', transformer_zoo: 'transformer_zoo_probe', gpt_tiny_dropout: 'gpt_tiny_dropout_probe' };

/** Every value a node writes: [name, meta] for a single output, or each non-null `outs` entry (graph version 2). */
export const nodeValues = (n) => (n.outs ? n.outs.filter(Boolean).map((o) => [o.name, o]) : [[n.name, n.out]]);

/** A fixture's graph plus every input/node tensor of one probe step, as recorded by M3. */
function loadCases(fixture = 'spiral_mlp') {
  cases[fixture] ??= (async () => {
    const ir = await (await fetch(`/fixtures/ir/${fixture}/graph.json`)).json();
    const env = decodeTensorSet(await (await fetch(`/fixtures/kernels/${PROBE[fixture]}/env.wgts`)).arrayBuffer());
    const metas = new Map();
    for (const i of ir.inputs) metas.set(i.name, { dtype: i.dtype, shape: i.shape });
    for (const n of ir.nodes) for (const [name, meta] of nodeValues(n)) metas.set(name, meta);
    return { ir, env, metaOf: (name) => metas.get(name) };
  })();
  return cases[fixture];
}

const plain = (t) => ({ dtype: t.dtype, shape: t.shape, data: Array.from(t.data) });

/** Run every real graph node whose op is in `ops`; returns { count, failures }. */
export async function runRealNodes(ops, fixture = 'spiral_mlp') {
  const { ir, env, metaOf } = await loadCases(fixture);
  const device = await getDevice();
  const failures = [];
  let count = 0;
  for (const node of ir.nodes.filter((n) => ops.includes(n.op))) {
    count++;
    try {
      const got = await runNode(device, node, env, metaOf);
      const outs = node.outs ? node.outs.map((o, k) => o && [o.name, got[k]]).filter(Boolean) : [[node.name, got]];
      for (const [name, t] of outs) {
        const msg = compareTensors(t, env.get(name), `${name} (${node.op})`);
        if (msg) failures.push(msg);
      }
    } catch (e) {
      failures.push(`${node.name} (${node.op}): ${e.message.split('\n')[0]}`);
    }
  }
  return { count, failures };
}

/** The graph's op list. */
export async function graphOps(fixture = 'spiral_mlp') {
  return (await loadCases(fixture)).ir.ops;
}

// ---- M5 runtime scenarios (compared with M3's fixtures at the verification tolerance) ----

const fixtures = {};
const IMAGE_SETS = ['weights', 'probe', 'chunk', 'after_probe', 'after_chunk'];
const SETS = { spiral_mlp: ['weights', 'probe', 'chunk', 'epoch', 'after_probe', 'after_chunk', 'after_epoch'],
  mnist_mlp: IMAGE_SETS, mnist_cnn: IMAGE_SETS, cnn_zoo: IMAGE_SETS, bench_mlp: IMAGE_SETS };
for (const name of ['gpt_tiny', 'gpt_tiny_adamw', 'gpt_tiny_muon', 'transformer_zoo', 'gpt_tiny_dropout']) SETS[name] = [...IMAGE_SETS, 'consts'];
/** What setWeights takes: the weights, plus the graph's constants (model buffers) when it has any. */
const weightsSet = (sets) => (sets.consts ? new Map([...sets.weights, ...sets.consts]) : sets.weights);

/** Graph, every tensor set and expected.json of fixtures/ir/<fixture>_mlp. */
export function loadSpiralFixture(fixture = 'spiral_mlp') {
  fixtures[fixture] ??= (async () => {
    const base = `/fixtures/ir/${fixture}/`;
    const ir = await (await fetch(base + 'graph.json')).json();
    const expected = await (await fetch(base + 'expected.json')).json();
    const sets = {};
    for (const name of SETS[fixture]) {
      sets[name] = decodeTensorSet(await (await fetch(`${base}${name}.wgts`)).arrayBuffer());
    }
    return { ir, expected, sets };
  })();
  return fixtures[fixture];
}

/** |got - want| <= 1e-4 * (1 + |want|): the decided verification tolerance. */
function verifyClose(got, want, label, out) {
  if (got.length !== want.length) { out.push(`${label}: length ${got.length} != ${want.length}`); return; }
  for (let i = 0; i < want.length; i++) {
    if (!(Math.abs(got[i] - want[i]) <= 1e-4 * (1 + Math.abs(want[i])))) {
      out.push(`${label}[${i}]: got ${got[i]}, want ${want[i]}`);
      return;
    }
  }
}

function verifyWeights(got, want, label, out) {
  const names = [...want.keys()];
  if (JSON.stringify([...got.keys()]) !== JSON.stringify(names)) out.push(`${label}: keys ${[...got.keys()]} != ${names}`);
  for (const n of names) if (got.has(n)) verifyClose(got.get(n).data, want.get(n).data, `${label} ${n}`, out);
}

/** Run a named training scenario on a fresh runtime (`options`: loadGraph's); returns plain JSON for Node. */
export async function runtimeScenario(name, fixture = 'spiral_mlp', options = {}) {
  const { loadGraph } = await import('../runtime.js');
  const { ir, expected, sets } = await loadSpiralFixture(fixture);
  const rt = await loadGraph(await getDevice(), ir, options);
  const MATMULS = ['aten.mm.default', 'aten.addmm.default', 'aten.bmm.default'];
  const matmul = { choice: rt.matmulChoice, steps: rt.steps.filter((s) => MATMULS.includes(s.op)).length };
  const splitSteps = rt.steps.filter((s) => s.label.endsWith('_splitk')).length; // split-K partial matmuls (lower.js)
  const lr = { lr: expected.lr, ...(expected.seed !== undefined && { seed: expected.seed }) }; // seed: graph version 4
  const mismatches = [], steps = [], gpuMs = [];
  try {
    rt.setWeights(weightsSet(sets));
    const run = async (chunk, hyper = lr) => {
      const r = await rt.runChunk(chunk, hyper);
      steps.push(r.steps);
      gpuMs.push(r.gpuMs);
      return r.losses;
    };
    if (name === 'probe') {
      verifyClose(await run(sets.probe), [expected.probe_loss], 'probe loss', mismatches);
      verifyWeights(await rt.readWeights(), sets.after_probe, 'after_probe', mismatches);
    } else if (name === 'probe+chunk') {
      const losses = [...await run(sets.probe), ...await run(sets.chunk)];
      verifyClose(losses, [expected.probe_loss, ...expected.chunk_losses], 'probe+chunk losses', mismatches);
      verifyWeights(await rt.readWeights(), sets.after_chunk, 'after_chunk', mismatches);
    } else if (name === 'probe+parts') { // the chunk as two parts on one runtime (protocol 2): same as one chunk
      const part = (from, to) => {
        const out = new Map();
        for (const [n, t] of sets.chunk) {
          const per = t.shape.slice(1).reduce((x, y) => x * y, 1);
          out.set(n, { dtype: t.dtype, shape: [to - from, ...t.shape.slice(1)], data: t.data.slice(from * per, to * per) });
        }
        return out;
      };
      const rowsN = sets.chunk.get('x').shape[0], cut = 2 * ir.batch_size; // two batches, then the rest
      const losses = [...await run(sets.probe), ...await run(part(0, cut)), ...await run(part(cut, rowsN))];
      verifyClose(losses, [expected.probe_loss, ...expected.chunk_losses], 'probe+parts losses', mismatches);
      verifyWeights(await rt.readWeights(), sets.after_chunk, 'after_chunk', mismatches);
    } else if (name === 'reset') { // setWeights again: optimizer state starts from zero, so the round repeats exactly
      const first = [...await run(sets.probe), ...await run(sets.chunk)];
      rt.setWeights(weightsSet(sets));
      const again = [...await run(sets.probe), ...await run(sets.chunk)];
      if (JSON.stringify(first) !== JSON.stringify(again)) mismatches.push(`second round ${again} != first ${first}`);
      verifyClose(first, [expected.probe_loss, ...expected.chunk_losses], 'losses', mismatches);
      const keys = [...(await rt.readWeights()).keys()];
      if (JSON.stringify(keys) !== JSON.stringify([...sets.weights.keys()])) mismatches.push(`readWeights keys ${keys}`);
    } else if (name === 'epoch') {
      verifyClose(await run(sets.epoch), expected.epoch_losses, 'epoch losses', mismatches);
      verifyWeights(await rt.readWeights(), sets.after_epoch, 'after_epoch', mismatches);
    } else if (name === 'train') {
      const epochMeans = [];
      for (let e = 0; e < 10; e++) {
        const losses = await run(sets.epoch, { lr: 0.5 });
        epochMeans.push(losses.reduce((a, b) => a + b, 0) / losses.length);
      }
      return { steps, gpuMs, mismatches, epochMeans, matmul, splitSteps };
    } else {
      throw new Error(`unknown scenario ${name}`);
    }
  } finally {
    rt.destroy();
  }
  return { steps, gpuMs, mismatches, matmul, splitSteps };
}

/** The error message loadGraph gives for a graph whose ops include `fakeOps`. */
export async function unsupportedOpsMessage(fakeOps) {
  const { loadGraph } = await import('../runtime.js');
  const ir = structuredClone((await loadSpiralFixture()).ir);
  fakeOps.forEach((op, k) => { ir.nodes[k].op = op; });
  ir.ops = [...new Set(ir.nodes.map((n) => n.op))].sort();
  try { (await loadGraph(await getDevice(), ir)).destroy(); return 'no error'; } catch (e) { return e.message; }
}

/** The error setWeights gives for a deliberately wrong weights set. */
export async function setWeightsError(change) {
  const { loadGraph } = await import('../runtime.js');
  const { ir, sets } = await loadSpiralFixture();
  const w = new Map(sets.weights);
  if (change === 'drop 0.bias') w.delete('0.bias');
  if (change === 'add extra') w.set('extra', { dtype: 'float32', shape: [1], data: new Float32Array(1) });
  if (change === 'reshape 0.weight') w.set('0.weight', { dtype: 'float32', shape: [2, 16], data: new Float32Array(32) });
  const rt = await loadGraph(await getDevice(), ir);
  try { rt.setWeights(w); return 'no error'; } catch (e) { return e.message; } finally { rt.destroy(); }
}

/** Destroy the GPU device under a loaded runtime, then check the errors and that getDevice gives a fresh device. */
export async function deviceLostScenario() {
  const { loadGraph } = await import('../runtime.js');
  const { ir, expected, sets } = await loadSpiralFixture();
  const device = await getDevice();
  const rt = await loadGraph(device, ir);
  rt.setWeights(sets.weights);
  device.destroy();
  const message = async (fn) => { try { await fn(); return 'no error'; } catch (e) { return e.message; } };
  const result = {
    runChunk: await message(() => rt.runChunk(sets.probe, { lr: expected.lr })),
    readWeights: await message(() => rt.readWeights()),
  };
  const fresh = await getDevice();
  result.newDevice = fresh !== device;
  result.afterRecovery = await runtimeScenario('probe');
  return result;
}

/** Break one of the runtime's GPU buffers, then run: must throw, not return zeros. */
export async function validationErrorScenario() {
  const { loadGraph } = await import('../runtime.js');
  const { ir, expected, sets } = await loadSpiralFixture();
  const rt = await loadGraph(await getDevice(), ir);
  try {
    rt.setWeights(sets.weights);
    rt.buffers.get(rt.lossRef).destroy(); // any use of it in the submit is a validation error
    const r = await rt.runChunk(sets.chunk, { lr: expected.lr });
    return `no error; losses ${r.losses}`;
  } catch (e) { return e.message; } finally { rt.destroy(); }
}

/** A graph where 2.bias's output is its own input (frozen), and one where a param output points at another param. */
export async function passThroughScenario() {
  const { loadGraph } = await import('../runtime.js');
  const { ir, expected, sets } = await loadSpiralFixture();
  const frozen = structuredClone(ir);
  const biasIn = frozen.inputs.find((i) => i.state_dict === '2.bias').name;
  frozen.outputs.find((o) => o.replaces === biasIn).ref = biasIn;
  const rt = await loadGraph(await getDevice(), frozen);
  let result;
  try {
    rt.setWeights(sets.weights);
    const { losses } = await rt.runChunk(sets.chunk, { lr: expected.lr });
    const after = (await rt.readWeights()).get('2.bias').data;
    result = { losses, frozenUnchanged: Array.from(after).every((v, i) => v === sets.weights.get('2.bias').data[i]) };
  } finally { rt.destroy(); }
  const swapped = structuredClone(ir);
  const [p0, p1] = swapped.inputs.filter((i) => i.role === 'param');
  swapped.outputs.find((o) => o.replaces === p0.name).ref = p1.name;
  try { (await loadGraph(await getDevice(), swapped)).destroy(); result.swapError = 'no error'; } catch (e) { result.swapError = e.message; }
  return result;
}

/** The error loadGraph gives for a graph with a changed header field. */
export async function graphHeaderError(change) {
  const { loadGraph } = await import('../runtime.js');
  const ir = { ...structuredClone((await loadSpiralFixture()).ir), ...change };
  try { (await loadGraph(await getDevice(), ir)).destroy(); return 'no error'; } catch (e) { return e.message; }
}

/** The error runChunk gives for a deliberately bad chunk. */
export async function chunkError(kind) {
  const { loadGraph } = await import('../runtime.js');
  const { ir, sets } = await loadSpiralFixture();
  const rows = (t, n) => ({ dtype: t.dtype, shape: [n, ...t.shape.slice(1)], data: t.data.slice(0, n * (t.data.length / t.shape[0])) });
  const x = sets.chunk.get('x'), y = sets.chunk.get('y');
  const big = (t, n) => ({ dtype: t.dtype, shape: [n, ...t.shape.slice(1)], data: new t.data.constructor(n * (t.data.length / t.shape[0])) });
  const tooMany = 65537 * 8; // one more step than the runtime's limit
  const chunk = kind === 'rows 20' ? new Map([['x', rows(x, 20)], ['y', rows(y, 20)]])
    : kind === 'rows 0' ? new Map([['x', rows(x, 0)], ['y', rows(y, 0)]])
      : kind === 'too many steps' ? new Map([['x', big(x, tooMany)], ['y', big(y, tooMany)]])
        : new Map([['x', x]]);
  const rt = await loadGraph(await getDevice(), ir);
  try { rt.setWeights(sets.weights); await rt.runChunk(chunk, { lr: 0.1 }); return 'no error'; } catch (e) { return e.message; } finally { rt.destroy(); }
}

/**
 * Run a hand-built single node. `inputs` maps names to { dtype, shape, values } (values in wire form).
 * Returns the output as { dtype, shape, data: number[] }.
 */
export async function runSynthetic(op, args, out, inputs = {}, kwargs = {}) {
  const env = new Map(Object.entries(inputs).map(([k, t]) => [k, { dtype: t.dtype, shape: t.shape, data: DTYPES[t.dtype][1].from(t.values) }]));
  // `out` is one {dtype, shape}, or an array of {name, dtype, shape} for a multi-output op (graph version 2)
  const node = Array.isArray(out) ? { name: 'synthetic', op, args, kwargs, outs: out } : { name: 'synthetic', op, args, kwargs, out };
  const got = await runNode(await getDevice(), node, env, (r) => ({ dtype: env.get(r).dtype, shape: env.get(r).shape }));
  return Array.isArray(out) ? got.map((t) => t && plain(t)) : plain(got);
}

/** x * 2 over `n` elements (more than one row of a 2-D dispatch): the number of wrong elements, and the last one. */
export async function bigKernel(n) {
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) x[i] = i % 1000;
  const meta = { dtype: 'float32', shape: [n] };
  const node = { name: 'big', op: 'aten.mul.Tensor', args: [{ ref: 'x' }, 2], kwargs: {}, out: meta };
  const got = await runNode(await getDevice(), node, new Map([['x', { ...meta, data: x }]]), () => meta);
  let wrong = 0;
  for (let i = 0; i < n; i++) if (got.data[i] !== 2 * x[i]) wrong++;
  return { wrong, length: got.data.length, last: got.data[n - 1] };
}

/**
 * mm / addmm on random matrices against a float64 reference. `ta` / `tb`: the operand is stored transposed and
 * read in place (what lower.js does with a permute). Returns the largest |got - want| / (1 + |want|).
 */
export async function matmulCase({ M, K, N, ta = false, tb = false, bias = false, matmul = 'tiled', split = 1 }) {
  let seed = 12345; // a fixed sequence, so a failure repeats
  const rand = (n) => Float32Array.from({ length: n }, () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 2 ** 31 - 1; });
  const a = rand(M * K), b = rand(K * N), c = rand(N); // logical row-major a[M,K], b[K,N]
  const stored = (x, rows, cols, t) => {
    if (!t) return { dtype: 'float32', shape: [rows, cols], data: x };
    const out = new Float32Array(x.length);
    for (let r = 0; r < rows; r++) for (let q = 0; q < cols; q++) out[q * rows + r] = x[r * cols + q];
    return { dtype: 'float32', shape: [cols, rows], data: out };
  };
  const env = new Map([['a', stored(a, M, K, ta)], ['b', stored(b, K, N, tb)], ['c', { dtype: 'float32', shape: [N], data: c }]]);
  const operands = [{ ref: 'a', ...(ta && { t: true }) }, { ref: 'b', ...(tb && { t: true }) }];
  const node = { name: 'mat', op: bias ? 'aten.addmm.default' : 'aten.mm.default', args: bias ? [{ ref: 'c' }, ...operands] : operands,
    kwargs: {}, out: { dtype: 'float32', shape: split > 1 ? [split, M, N] : [M, N] }, matmul, ...(split > 1 && { split }) };
  const got = await runNode(await getDevice(), node, env, (r) => env.get(r));
  const total = (i) => { let v = 0; for (let p = 0; p < split; p++) v += got.data[p * M * N + i]; return v; }; // split-K partials
  let worst = 0;
  for (let m = 0; m < M; m++) {
    for (let n = 0; n < N; n++) {
      let want = bias ? c[n] : 0;
      for (let k = 0; k < K; k++) want += a[m * K + k] * b[k * N + n];
      worst = Math.max(worst, Math.abs(total(m * N + n) - want) / (1 + Math.abs(want)));
    }
  }
  return got.data.length === split * M * N ? worst : Infinity;
}

/** The same probe + chunk on a fused and an unfused runtime: kernel counts, and where losses or weights differ. */
export async function fuseCompare(fixture) {
  const { loadGraph } = await import('../runtime.js');
  const { ir, expected, sets } = await loadSpiralFixture(fixture);
  const run = async (options) => {
    const rt = await loadGraph(await getDevice(), ir, options);
    try {
      rt.setWeights(weightsSet(sets)); // params and the graph's constants
      const losses = [...(await rt.runChunk(sets.probe, { lr: expected.lr })).losses, ...(await rt.runChunk(sets.chunk, { lr: expected.lr })).losses];
      return { losses, weights: await rt.readWeights(), kernels: rt.steps.length };
    } finally { rt.destroy(); }
  };
  const fused = await run({}), plain = await run({ fuse: false });
  const mismatches = [];
  const close = (got, want, label) => {
    for (let i = 0; i < want.length; i++) {
      if (!(Math.abs(got[i] - want[i]) <= 1e-6 * (1 + Math.abs(want[i])))) { mismatches.push(`${label}[${i}]: fused ${got[i]}, unfused ${want[i]}`); return; }
    }
  };
  close(fused.losses, plain.losses, 'losses');
  for (const [name, t] of plain.weights) close(fused.weights.get(name).data, t.data, name);
  return { kernels: { fused: fused.kernels, unfused: plain.kernels }, mismatches };
}

/** Zero-copy views: the runtime with free views against one that copies them (lower.js `views: false`). */
export async function viewCompare(fixture) {
  const { loadGraph } = await import('../runtime.js');
  const { ir, expected, sets } = await loadSpiralFixture(fixture);
  const VIEWS = ['aten.view.default', 'aten.squeeze.dims', 'aten.unsqueeze.default'];
  const outputs = new Set(ir.outputs.map((o) => o.ref));
  const run = async (options) => {
    const rt = await loadGraph(await getDevice(), ir, options);
    try {
      rt.setWeights(weightsSet(sets));
      const losses = [...(await rt.runChunk(sets.probe, { lr: expected.lr })).losses,
        ...(await rt.runChunk(sets.chunk, { lr: expected.lr })).losses];
      const viewKernels = rt.steps.filter((s) => VIEWS.includes(s.op) && !outputs.has(s.label)).map((s) => s.label);
      return { losses, weights: await rt.readWeights(), kernels: rt.steps.length, viewKernels };
    } finally { rt.destroy(); }
  };
  const free = await run({}), copied = await run({ views: false });
  const mismatches = [];
  const same = (got, want, label) => { // the same kernels on the same bytes: bit-identical
    for (let i = 0; i < want.length; i++) {
      if (!Object.is(got[i], want[i])) { mismatches.push(`${label}[${i}]: free ${got[i]}, copied ${want[i]}`); return; }
    }
  };
  same(free.losses, copied.losses, 'losses');
  for (const [name, t] of copied.weights) same(free.weights.get(name).data, t.data, name);
  return { kernels: { free: free.kernels, copied: copied.kernels }, viewKernels: free.viewKernels, mismatches };
}

/**
 * _softmax / _log_softmax (`log`) of random values along `dim` against a float64 reference. Returns the largest
 * |got - want| / (1 + |want|).
 */
export async function softmaxCase({ shape, dim, log = false }) {
  let seed = 4242;
  const n = shape.reduce((a, b) => a * b, 1);
  const x = Float32Array.from({ length: n }, () => { seed = (seed * 1664525 + 1013904223) >>> 0; return (seed / 2 ** 31 - 1) * 8; });
  const d = dim < 0 ? dim + shape.length : dim, len = shape[d];
  const stride = shape.slice(d + 1).reduce((a, b) => a * b, 1);
  const want = new Float64Array(n);
  for (let row = 0; row < n / len; row++) {
    const base = Math.floor(row / stride) * len * stride + (row % stride);
    let m = -Infinity, total = 0;
    for (let j = 0; j < len; j++) m = Math.max(m, x[base + j * stride]);
    for (let j = 0; j < len; j++) total += Math.exp(x[base + j * stride] - m);
    for (let j = 0; j < len; j++) {
      const v = x[base + j * stride];
      want[base + j * stride] = log ? v - m - Math.log(total) : Math.exp(v - m) / total;
    }
  }
  const env = new Map([['x', { dtype: 'float32', shape, data: x }]]);
  const node = { name: 'sm', op: log ? 'aten._log_softmax.default' : 'aten._softmax.default', args: [{ ref: 'x' }, dim, false],
    kwargs: {}, out: { dtype: 'float32', shape } };
  const got = await runNode(await getDevice(), node, env, (r) => env.get(r));
  let worst = 0;
  for (let i = 0; i < n; i++) worst = Math.max(worst, Math.abs(got.data[i] - want[i]) / (1 + Math.abs(want[i])));
  return got.data.length === n ? worst : Infinity;
}

/**
 * bmm on random [B,M,K] x [B,K,N] against a float64 reference. `ta` / `tb`: the operand is stored with its last two
 * dims swapped and read in place (what lower.js does with a permute). Returns the largest |got - want| / (1 + |want|).
 */
export async function bmmCase({ B, M, K, N, ta = false, tb = false, matmul = 'tiled', split = 1 }) {
  let seed = 777;
  const rand = (n) => Float32Array.from({ length: n }, () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 2 ** 31 - 1; });
  const a = rand(B * M * K), b = rand(B * K * N);
  const stored = (x, rows, cols, t) => {
    if (!t) return { dtype: 'float32', shape: [B, rows, cols], data: x };
    const out = new Float32Array(x.length);
    for (let q = 0; q < B; q++) for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) out[q * rows * cols + c * rows + r] = x[q * rows * cols + r * cols + c];
    return { dtype: 'float32', shape: [B, cols, rows], data: out };
  };
  const env = new Map([['a', stored(a, M, K, ta)], ['b', stored(b, K, N, tb)]]);
  const node = { name: 'bmm', op: 'aten.bmm.default', args: [{ ref: 'a', ...(ta && { t: true }) }, { ref: 'b', ...(tb && { t: true }) }],
    kwargs: {}, out: { dtype: 'float32', shape: split > 1 ? [split, B, M, N] : [B, M, N] }, matmul, ...(split > 1 && { split }) };
  const got = await runNode(await getDevice(), node, env, (r) => env.get(r));
  const total = (i) => { let v = 0; for (let p = 0; p < split; p++) v += got.data[p * B * M * N + i]; return v; }; // split-K partials
  let worst = 0;
  for (let q = 0; q < B; q++) for (let m = 0; m < M; m++) for (let n = 0; n < N; n++) {
    let want = 0;
    for (let k = 0; k < K; k++) want += a[q * M * K + m * K + k] * b[q * K * N + k * N + n];
    worst = Math.max(worst, Math.abs(total(q * M * N + m * N + n) - want) / (1 + Math.abs(want)));
  }
  return got.data.length === split * B * M * N ? worst : Infinity;
}

/** y = x * (neg(lr) + 3) with the one-element operand fused into the [3, 4] kernel (lower.js): the largest error. */
export async function fusedScalarCase() {
  const f32 = (shape) => ({ dtype: 'float32', shape });
  const x = Float32Array.from({ length: 12 }, (_, i) => i + 1);
  const env = new Map([['x', { ...f32([3, 4]), data: x }], ['lr', { ...f32([1, 1]), data: Float32Array.of(0.5) }]]);
  const neg = { name: 'n', op: 'aten.neg.default', args: [{ ref: 'lr' }], kwargs: {}, out: f32([1, 1]) };
  const s = { name: 's', op: 'aten.add.Tensor', args: [{ fused: neg }, 3], kwargs: {}, out: f32([1, 1]) };
  const node = { name: 'y', op: 'aten.mul.Tensor', args: [{ ref: 'x' }, { fused: s }], kwargs: {}, out: f32([3, 4]) };
  const got = await runNode(await getDevice(), node, env, (r) => env.get(r));
  return got.data.length === 12 ? Math.max(...x.map((v, i) => Math.abs(got.data[i] - v * 2.5))) : Infinity;
}

/**
 * A one-sum graph lowered (split sums, lower.js) and run node by node; `viewInput` reads the sum's input through a
 * free view of an input. The number of lowered nodes, and the largest error against a float64 sum, relative to
 * 1 + sum |x| (an index bug is off by about one element, far above f32 rounding).
 */
export async function splitSumCase({ shape, dims, viewInput = false }) {
  const { lower } = await import('../lower.js');
  const f32 = (s) => ({ dtype: 'float32', shape: s });
  const n = shape.reduce((a, b) => a * b, 1);
  let seed = 99;
  const x = Float32Array.from({ length: n }, () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 2 ** 31 - 1; });
  const rank = shape.length, reduced = dims.length ? dims : [...Array(rank).keys()];
  const outShape = shape.filter((_, d) => !reduced.includes(d));
  const src = viewInput ? 'x0' : 'x';
  const nodes = [...(viewInput ? [{ name: 'x', op: 'aten.view.default', args: [{ ref: 'x0' }, shape], kwargs: {}, out: f32(shape) }] : []),
    { name: 's', op: 'aten.sum.dim_IntList', args: [{ ref: 'x' }, dims, false], kwargs: {}, out: f32(outShape) }];
  const ir = { inputs: [{ name: src, ...f32(viewInput ? [n] : shape) }], nodes, outputs: [{ ref: 's', role: 'loss' }] };
  const lowered = lower(ir);
  const env = new Map([[src, { ...f32(ir.inputs[0].shape), data: x }]]);
  const device = await getDevice();
  for (const node of lowered) env.set(node.name, await runNode(device, node, env, (r) => env.get(r)));
  const N = outShape.reduce((a, b) => a * b, 1), R = n / N, got = env.get('s').data;
  let err = got.length === N ? 0 : Infinity;
  for (let j = 0; j < N && err < Infinity; j++) {
    let want = 0, size = 0;
    for (let r = 0; r < R; r++) { want += x[r * N + j]; size += Math.abs(x[r * N + j]); }
    err = Math.max(err, Math.abs(got[j] - want) / (1 + size)); // f32 summation error scales with sum |x|
  }
  return { nodes: lowered.length, err };
}

/**
 * matmul 'auto' with a Map-backed matmulCache: `fixture` loaded twice and `other` once, then `fixture` with a cache that
 * remembers a kernel the runtime can't build. Each load's matmulChoice, the cache size, and that load's error.
 */
export async function rememberCase(fixture, other) {
  const { loadGraph } = await import('../runtime.js');
  const map = new Map();
  const cache = { get: async (k) => map.get(k) ?? null, set: async (k, v) => { map.set(k, v); } };
  const load = async (name, matmulCache) => {
    const { ir } = await loadSpiralFixture(name);
    const rt = await loadGraph(await getDevice(), ir, { matmulCache });
    const choice = rt.matmulChoice;
    rt.destroy();
    return choice;
  };
  const first = await load(fixture, cache), second = await load(fixture, cache), third = await load(other, cache);
  let error = null;
  const cleared = []; // what the failing load wrote back: the bad choice is forgotten, so the next load times again
  try {
    await load(fixture, { get: async () => ({ kernel: 'nope' }), set: async (k, v) => { cleared.push(v); } });
  } catch (e) { error = e.message; }
  return { first, second, third, size: map.size, error, cleared };
}

/** The device agent's IndexedDB store (agent/store.js): a missing key, a round trip, and a store with no IndexedDB. */
export async function idbStoreCase() {
  const { idbStore } = await import('../agent/store.js');
  const store = idbStore('wgdt-test', 'matmul');
  const missing = await store.get(`missing-${Math.random()}`);
  const key = `k-${Math.random()}`;
  await store.set(key, { kernel: 'reg8' });
  const back = await store.get(key);
  const none = idbStore('wgdt-test', 'matmul', { idb: undefined }); // private mode / blocked: get null, set a no-op
  await none.set('x', { kernel: 'reg8' });
  return { missing, back, blocked: await none.get('x') };
}
