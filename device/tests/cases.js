// Runs inside the headless Chrome test page: executes kernels on the real GPU and compares with M3's tensors.
// Results cross back to Node via page.evaluate, so everything returned is plain JSON.
import { decodeTensorSet, DTYPES } from '../encoding.js';
import { timeCandidates } from '../autotune.js';
import { compileNode, getDevice, runNode } from '../gpu.js';
import { compareTensors } from './compare.js';

const cases = {};
// fixtures/ir/<name>/ -> its recorded probe step in fixtures/kernels/<dir>/env.wgts
const PROBE = { spiral_mlp: 'spiral_probe', mnist_mlp: 'mnist_probe', mnist_cnn: 'mnist_cnn_probe', cnn_zoo: 'cnn_zoo_probe',
  bench_mlp: 'bench_mlp_probe', gpt_tiny: 'gpt_tiny_probe', gpt_tiny_adamw: 'gpt_tiny_adamw_probe',
  gpt_tiny_muon: 'gpt_tiny_muon_probe', transformer_zoo: 'transformer_zoo_probe', gpt_tiny_dropout: 'gpt_tiny_dropout_probe',
  ops_zoo: 'ops_zoo_probe', image_zoo: 'image_zoo_probe', sequence_zoo: 'sequence_zoo_probe' };
// one graph per family of host/models/op_cases.py
export const FAMILIES = ['maths', 'reductions', 'indexing', 'images', 'noise', 'layers', 'losses', 'fourier'].map((f) => `ops_${f}`);
for (const f of FAMILIES) PROBE[f] = `${f}_probe`;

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
for (const name of ['gpt_tiny', 'gpt_tiny_adamw', 'gpt_tiny_muon', 'transformer_zoo', 'gpt_tiny_dropout', 'ops_zoo', 'image_zoo', 'sequence_zoo', ...FAMILIES]) SETS[name] = [...IMAGE_SETS, 'consts'];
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
  const matmul = { choice: rt.matmulChoice, steps: rt.steps.filter((s) => MATMULS.includes(s.op)).length,
    convolutions: rt.steps.filter((s) => s.matmul && s.op.startsWith('aten.convolution')).map((s) => s.matmul) }; // the kernel of each that runs as a matmul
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

/**
 * Speed of one mm [M, K] @ [K, N] with kernel `matmul` and `split` K chunks (split-K's partial matmuls, without their sum),
 * for the bench agent's call jobs: the browser half of the native iPhone benchmark (not in git), with its shapes and its
 * check (256 outputs against float64, the largest error over the largest output). @returns { M, K, N, matmul, split, ms, tflops, off }
 */
export async function matmulTiming({ M, K, N, matmul = 'tiled', split = 1 }) {
  const device = await getDevice();
  let seed = 12345;
  const rand = (n) => Float32Array.from({ length: n }, () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 2 ** 32 - 0.5; });
  const a = rand(M * K), b = rand(K * N), metas = { a: { dtype: 'float32', shape: [M, K] }, b: { dtype: 'float32', shape: [K, N] } };
  const node = { name: 'mat', op: 'aten.mm.default', args: [{ ref: 'a' }, { ref: 'b' }], kwargs: {},
    out: { dtype: 'float32', shape: split > 1 ? [split, M, N] : [M, N] }, matmul, ...(split > 1 && { split }) };
  const parts = await compileNode(device, node, (r) => metas[r]);
  if (parts.length !== 1) throw new Error(`mm made ${parts.length} kernels`);
  const [{ pipeline, workgroups }] = parts, size = 4 * split * M * N, use = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
  const buffers = [a, b].map((x) => { const g = device.createBuffer({ size: x.byteLength, usage: use }); device.queue.writeBuffer(g, 0, x); return g; });
  const out = device.createBuffer({ size, usage: use }), read = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  try {
    const bindGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [...buffers, out].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const encode = (pass) => { pass.setPipeline(pipeline); pass.setBindGroup(0, bindGroup); pass.dispatchWorkgroups(...workgroups); };
    const { mm: ms } = await timeCandidates(device, { mm: encode }, 4096);
    const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
    encode(pass);
    pass.end();
    enc.copyBufferToBuffer(out, 0, read, 0, size);
    device.queue.submit([enc.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const got = new Float32Array(read.getMappedRange().slice(0));
    read.unmap();
    let worst = 0, top = 0;
    for (let i = 0; i < 256; i++) {
      const m = (i * 7919) % M, n = (i * 104729) % N;
      let want = 0, sum = 0;
      for (let k = 0; k < K; k++) want += a[m * K + k] * b[k * N + n];
      for (let p = 0; p < split; p++) sum += got[p * M * N + m * N + n];
      worst = Math.max(worst, Math.abs(sum - want));
      top = Math.max(top, Math.abs(want));
    }
    return { M, K, N, matmul, split, ms, tflops: (2 * M * K * N) / ms / 1e9, off: worst / top };
  } finally {
    for (const g of [...buffers, out, read]) g.destroy();
  }
}

/** The nodes of a convolution and of its backward, `shape`: { N, G, ICg, OCg, size, kernel, stride, pad, dilation } (pairs: height, width). */
export function convNodes({ N, G = 1, ICg, OCg, size: [H, W], kernel: [KH, KW], stride = [1, 1], pad = [0, 0], dilation = [1, 1] }, { matmul = 'tiled', mask = [true, true, true] } = {}) {
  const f = (...shape) => ({ dtype: 'float32', shape }), over = (n, k, d) => Math.floor((n + 2 * pad[d] - dilation[d] * (k - 1) - 1) / stride[d]) + 1;
  const metas = { x: f(N, G * ICg, H, W), w: f(G * OCg, ICg, KH, KW), b: f(G * OCg), y: f(N, G * OCg, over(H, KH, 0), over(W, KW, 1)) };
  const options = [stride, pad, dilation, false, [0, 0], G], outs = ['x', 'w', 'b'].map((k, i) => (mask[i] ? { name: `g${k}`, ...metas[k] } : null));
  return { metas,
    forward: { name: 'fw', op: 'aten.convolution.default', args: [{ ref: 'x' }, { ref: 'w' }, mask[2] ? { ref: 'b' } : null, ...options], kwargs: {}, out: metas.y, matmul },
    backward: { name: 'bw', op: 'aten.convolution_backward.default', args: [{ ref: 'y' }, { ref: 'x' }, { ref: 'w' }, mask[2] ? [G * OCg] : null, ...options, mask], kwargs: {}, outs, matmul } };
}

/** Both nodes on random values against float64 loops: per value written, the largest error over its largest value. */
export async function convCase(shape, options) {
  const { N, G = 1, ICg, OCg, size: [H, W], kernel: [KH, KW], stride = [1, 1], pad = [0, 0], dilation = [1, 1] } = shape;
  const { metas, forward, backward } = convNodes(shape, options), bias = backward.outs[2] !== null, [, , OH, OW] = metas.y.shape;
  let seed = 4321; // a fixed sequence, so a failure repeats
  const rand = (n) => Float32Array.from({ length: n }, () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 2 ** 31 - 1; });
  const size = (k) => metas[k].shape.reduce((a, b) => a * b, 1);
  const v = Object.fromEntries(Object.keys(metas).map((k) => [k, rand(size(k))])); // y: the output's gradient
  const want = { fw: new Float64Array(size('y')), gx: new Float64Array(size('x')), gw: new Float64Array(size('w')), gb: new Float64Array(size('b')) };
  for (let s = 0; s < N; s++) for (let oc = 0; oc < G * OCg; oc++) for (let oh = 0; oh < OH; oh++) for (let ow = 0; ow < OW; ow++) {
    const y = ((s * G * OCg + oc) * OH + oh) * OW + ow;
    want.gb[oc] += v.y[y];
    if (bias) want.fw[y] += v.b[oc];
    for (let ic = 0; ic < ICg; ic++) for (let kh = 0; kh < KH; kh++) for (let kw = 0; kw < KW; kw++) {
      const h = oh * stride[0] + kh * dilation[0] - pad[0], w = ow * stride[1] + kw * dilation[1] - pad[1];
      if (h < 0 || h >= H || w < 0 || w >= W) continue;
      const x = ((s * G * ICg + Math.floor(oc / OCg) * ICg + ic) * H + h) * W + w, k = ((oc * ICg + ic) * KH + kh) * KW + kw;
      want.fw[y] += v.x[x] * v.w[k];
      want.gx[x] += v.y[y] * v.w[k];
      want.gw[k] += v.y[y] * v.x[x];
    }
  }
  const env = new Map(Object.entries(metas).map(([k, m]) => [k, { ...m, data: v[k] }])), device = await getDevice();
  const out = await runNode(device, forward, env, (r) => metas[r]), grads = await runNode(device, backward, env, (r) => metas[r]);
  const errors = {};
  for (const [name, got] of [['fw', out], ...backward.outs.map((o, k) => [o?.name, grads[k]])]) {
    if (!got) continue;
    let worst = 0, scale = 0;
    want[name].forEach((x, k) => { const e = Math.abs(got.data[k] - x); worst = Number.isNaN(e) ? Infinity : Math.max(worst, e); scale = Math.max(scale, Math.abs(x)); });
    errors[name] = got.data.length === want[name].length ? worst / scale : Infinity;
  }
  return errors;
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

// ---- float16 transfers (device/transfer.js, spec/encoding.md "Float16") ----

const json = async (path) => (await fetch(path)).json();
const f32Bits = (values) => Array.from(new Uint32Array(Float32Array.from(values).buffer));

/** GPU buffers holding `data` (a typed array), STORAGE | COPY_SRC | COPY_DST, padded to whole words. */
function gpuBuffer(device, data) {
  const size = Math.max(4, Math.ceil(data.byteLength / 4) * 4);
  const buf = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  if (data.byteLength) {
    const padded = new Uint8Array(size);
    padded.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
    device.queue.writeBuffer(buf, 0, padded);
  }
  return buf;
}

async function readBuffer(device, buf, bytes) {
  const read = device.createBuffer({ size: Math.max(4, bytes), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buf, 0, read, 0, Math.max(4, bytes));
  device.queue.submit([enc.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const out = read.getMappedRange().slice(0, bytes);
  read.unmap();
  read.destroy();
  return out;
}

/** decodeF16 of float16 bits on the GPU: the float32 bits. */
async function gpuDecode(device, bits, planes = false) {
  const { decodeF16 } = await import('../transfer.js');
  const words = Uint16Array.from(bits), n = words.length;
  const bytes = new Uint8Array(words.buffer), data = new Uint8Array(2 * n); // planes: low bytes, then high bytes
  for (let i = 0; i < n; i++) { data[i] = bytes[2 * i]; data[n + i] = bytes[2 * i + 1]; }
  const src = gpuBuffer(device, planes ? data : words), dst = gpuBuffer(device, new Uint32Array(n));
  try {
    decodeF16(device, src, dst, n, { planes });
    return Array.from(new Uint32Array(await readBuffer(device, dst, bits.length * 4)));
  } finally { src.destroy(); dst.destroy(); }
}

/** encodeChanges of float32 (trained, start) given as bits: Map name -> { data, scaleExp }. */
async function gpuChanges(device, tensors) {
  const { encodeChanges } = await import('../transfer.js');
  const bufs = tensors.map((t) => [gpuBuffer(device, Uint32Array.from(t.trained)), gpuBuffer(device, Uint32Array.from(t.start))]);
  try {
    return await encodeChanges(device, tensors.map((t, k) => ({ name: t.name, trained: bufs[k][0], start: bufs[k][1], n: t.trained.length })));
  } finally { for (const [a, b] of bufs) { a.destroy(); b.destroy(); } }
}

function sameList(got, want, label, out) {
  if (got.length !== want.length) { out.push(`${label}: length ${got.length} != ${want.length}`); return; }
  const i = want.findIndex((w, k) => got[k] !== w);
  if (i >= 0) out.push(`${label}[${i}]: got ${got[i]}, want ${want[i]}`);
}

/**
 * fixtures/transfer/f16_vectors.json through the GPU: each case's rounding (raw float32 bits, its s), each scale
 * entry's s, and decoding each case's bits (against encoding.js float16Values, which is exact). For phones too
 * (a bench `call` job). Returns { checked, mismatches } (empty when every bit matches).
 */
export async function transferVectors() {
  const { roundF16 } = await import('../transfer.js');
  const { float16Values } = await import('../encoding.js');
  const device = await getDevice();
  const doc = await json('/fixtures/transfer/f16_vectors.json');
  const mismatches = [];
  let checked = 0;
  const rounded = await roundF16(device, doc.cases.map((c) => Uint32Array.from(c.x)), doc.cases.map((c) => c.s));
  doc.cases.forEach((c, k) => { sameList(Array.from(rounded.bits[k]), c.bits, `case ${k} (s = ${c.s}) bits`, mismatches); checked += c.bits.length; });
  const scaled = await roundF16(device, doc.scale.map((e) => Uint32Array.from(e.x)));
  doc.scale.forEach((e, k) => { if (scaled.scales[k] !== e.s) mismatches.push(`scale ${k}: got ${scaled.scales[k]}, want ${e.s}`); checked++; });
  for (const [k, c] of doc.cases.entries()) {
    sameList(await gpuDecode(device, c.bits), f32Bits(float16Values(Uint16Array.from(c.bits))), `case ${k} decoded`, mismatches);
    checked += c.bits.length;
  }
  return { checked, mismatches };
}

/**
 * Odd and even sizes (fixtures/transfer/sizes.json, written by the host): 'decode' (1, 2, 3, 1,025 values against
 * host f16_values), 'encode' (changes of 1, 3, 1,025 values and an unchanged tensor, in one encodeChanges call,
 * against host f16_bits and scale_exp), or 'big' (4,194,305 values, past one row of workgroups, against
 * float16Values and the JS reference rounding). Returns { sizes, mismatches }.
 */
export async function transferSizes(kind) {
  const device = await getDevice();
  const doc = await json('/fixtures/transfer/sizes.json');
  const mismatches = [];
  if (kind === 'decode') {
    for (const [k, d] of doc.decode.entries()) {
      sameList(await gpuDecode(device, d.bits), d.values, `decode ${k}`, mismatches);
      sameList(await gpuDecode(device, d.bits, true), d.values, `decode ${k} (planes)`, mismatches);
    }
    return { sizes: doc.decode.map((d) => d.bits.length), mismatches };
  }
  if (kind === 'encode') {
    const { float16Bits } = await import('../encoding.js');
    const got = await gpuChanges(device, doc.encode.map((e, k) => ({ ...e, name: `t${k}` })));
    doc.encode.forEach((e, k) => {
      const c = got.get(`t${k}`);
      if (c.scaleExp !== e.s) mismatches.push(`t${k}: scale ${c.scaleExp}, want ${e.s}`);
      if (c.shuffle !== 2) mismatches.push(`t${k}: shuffle ${c.shuffle}, want 2`);
      sameList(Array.from(float16Bits(c)), e.bits, `t${k} bits`, mismatches);
    });
    return { sizes: doc.encode.map((e) => e.bits.length), mismatches };
  }
  if (kind === 'big') {
    const { float16Bits, float16Values } = await import('../encoding.js');
    const { f16BitsRef } = await import('./compare.js');
    const n = 64 * 65535 + 1;
    let seed = 7;
    const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed; };
    const bits = Uint16Array.from({ length: n }, () => { const b = rand() >>> 16; return (b & 0x7c00) === 0x7c00 ? b & 0xbfff : b; });
    const want = f32Bits(float16Values(bits));
    for (const planes of [false, true]) {
      const got = await gpuDecode(device, bits, planes);
      if (got.length !== n || got.some((g, i) => g !== want[i])) mismatches.push(`big decode${planes ? ' (planes)' : ''}: first difference at ${got.findIndex((g, i) => g !== want[i])}`);
    }
    const start = Uint32Array.from(want), trained = new Uint32Array(n);
    const startF = new Float32Array(start.buffer), trainedF = new Float32Array(trained.buffer);
    for (let i = 0; i < n; i++) trainedF[i] = startF[i] + ((rand() / 2 ** 32) - 0.5) * 1e-3;
    const diff = new Float32Array(n);
    for (let i = 0; i < n; i++) diff[i] = trainedF[i] - startF[i]; // float32 subtraction, as on the GPU
    const c = (await gpuChanges(device, [{ name: 'big', trained, start }])).get('big');
    let top = 0;
    for (const v of diff) top = Math.max(top, Math.abs(v));
    const s = top ? 14 - Math.floor(Math.log2(top)) : 0;
    if (c.scaleExp !== s) mismatches.push(`big encode: scale ${c.scaleExp}, want ${s}`);
    const diffBits = new Uint32Array(diff.buffer);
    const cBits = float16Bits(c);
    const i = diffBits.findIndex((u, k) => f16BitsRef(u, s) !== cBits[k]);
    if (cBits.length !== n || i >= 0) mismatches.push(`big encode: first difference at ${i}`);
    return { sizes: [n], mismatches };
  }
  throw new Error(`unknown transferSizes kind ${kind}`);
}

/** encodeChanges on changes it must refuse: { kind: { code, message } }, plus `fine` for a finite one. */
export async function transferNonFinite() {
  const device = await getDevice();
  const bits = (values) => f32Bits(values);
  const tries = {
    // trained - start cannot overflow (start is a float16 value, at most 65,504): non-finite means a diverged device
    nan: { trained: bits([1, NaN, 2]), start: bits([1, 1, 1]) },
    inf: { trained: bits([Infinity, 0]), start: bits([0, 0]) },
    '-inf': { trained: bits([0.5, -Infinity]), start: bits([0.5, 65504]) },
    beyond: { trained: bits([3.4028234663852886e38, 1]), start: bits([0, 0]) }, // rounds to 2^15 at s = -113: 2^128
    fine: { trained: bits([3e38, 1]), start: bits([0, 0]) },
  };
  const out = {};
  for (const [kind, t] of Object.entries(tries)) {
    try { await gpuChanges(device, [{ name: 'other', trained: bits([1]), start: bits([0]) }, { name: 'w', ...t }]); out[kind] = 'no error'; } catch (e) { out[kind] = { code: e.code, message: e.message }; }
  }
  return out;
}

/**
 * Decode and encode time for a model's params (median of 5, ms): `fixture` is a fixtures/ir name or a graph path
 * (e.g. 'fixtures/bench/nanogpt-baby_b12.json'); random float16 weights of its param shapes. decodeMs: upload the
 * float16 words and decode them (as setWeights does); encodeMs: encodeChanges of every param (one readback);
 * jsDecodeMs: decodeTensorSet of the float16 set on the CPU (its checks); planesDecodeMs: decodeMs for the same words
 * as 2 byte planes (protocol 5's layout); gzipMs: gzip of the encoded change set (an upload with upload_encoding
 * "gzip"), with setBytes and gzipBytes. For bench `call` jobs on phones.
 */
export async function transferTiming(fixture) {
  const { decodeF16, encodeChanges } = await import('../transfer.js');
  const { decodeTensorSet: decode, encodeTensorSet, float16Values, gzip } = await import('../encoding.js');
  const { median } = await import('../autotune.js');
  const ir = await json(fixture.endsWith('.json') ? `/${fixture}` : `/fixtures/ir/${fixture}/graph.json`);
  const device = await getDevice();
  const params = ir.inputs.filter((i) => i.role === 'param');
  let seed = 3;
  const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed; };
  const sets = new Map(params.map((p) => {
    const n = p.shape.reduce((a, b) => a * b, 1);
    return [p.state_dict, { dtype: 'float32', wire: 'float16', shape: p.shape, data: Uint16Array.from({ length: n }, () => (rand() >>> 16) & 0xb7ff), scaleExp: 0 }];
  }));
  const bufs = params.map((p) => {
    const t = sets.get(p.state_dict), start = float16Values(t.data), trained = start.map((v) => v + ((rand() / 2 ** 32) - 0.5) * 1e-3);
    return { name: p.state_dict, n: t.data.length, words: t.data, start: gpuBuffer(device, start), trained: gpuBuffer(device, trained),
      scratch: gpuBuffer(device, new Uint32Array(t.data.length)) };
  });
  const bytes = encodeTensorSet(sets);
  const decodeRuns = [], encodeRuns = [], jsRuns = [], planesRuns = [], gzipRuns = [];
  let setBytes = 0, gzipBytes = 0;
  try {
    for (let rep = 0; rep < 5; rep++) {
      let t0 = performance.now();
      for (const b of bufs) {
        if (!b.n) continue;
        const src = gpuBuffer(device, b.words);
        decodeF16(device, src, b.start, b.n);
        src.destroy();
      }
      await device.queue.onSubmittedWorkDone();
      decodeRuns.push(performance.now() - t0);
      t0 = performance.now();
      for (const b of bufs) {
        if (!b.n) continue;
        const src = gpuBuffer(device, b.words); // the same words read as planes: the kernel's cost, not its values
        decodeF16(device, src, b.scratch, b.n, { planes: true }); // not into start: planes of these words aren't its values
        src.destroy();
      }
      await device.queue.onSubmittedWorkDone();
      planesRuns.push(performance.now() - t0);
      t0 = performance.now();
      const changes = await encodeChanges(device, bufs);
      encodeRuns.push(performance.now() - t0);
      const set = encodeTensorSet(new Map([...changes].map(([name, c]) => [name, { dtype: 'float32', wire: 'float16', shape: sets.get(name).shape, ...c }])));
      t0 = performance.now();
      const gz = await gzip(set);
      gzipRuns.push(performance.now() - t0);
      setBytes = set.length; gzipBytes = gz.length;
      t0 = performance.now();
      decode(bytes);
      jsRuns.push(performance.now() - t0);
    }
  } finally { for (const b of bufs) { b.start.destroy(); b.trained.destroy(); b.scratch.destroy(); } }
  return { params: params.length, values: bufs.reduce((a, b) => a + b.n, 0), decodeMs: median(decodeRuns), encodeMs: median(encodeRuns),
    jsDecodeMs: median(jsRuns), planesDecodeMs: median(planesRuns), gzipMs: median(gzipRuns), setBytes, gzipBytes,
    runs: { decode: decodeRuns, encode: encodeRuns, jsDecode: jsRuns, planesDecode: planesRuns, gzip: gzipRuns } };
}

/**
 * Fault injection on a shared GPU device (restore() undoes it): `oom` = how many coming out-of-memory error scopes
 * report an (injected) out-of-memory error; `badBuffer` = how many coming createBuffer calls make an invalid buffer
 * (a size beyond maxBufferSize: a real validation error).
 */
function injectFaults(device) {
  const push = device.pushErrorScope.bind(device), pop = device.popErrorScope.bind(device), create = device.createBuffer.bind(device);
  const scopes = [];
  const fault = { oom: 0, badBuffer: 0, restore: () => { for (const k of ['pushErrorScope', 'popErrorScope', 'createBuffer']) delete device[k]; } };
  device.pushErrorScope = (filter) => { scopes.push(filter); push(filter); };
  device.popErrorScope = async () => {
    const filter = scopes.pop(), error = await pop();
    if (filter === 'out-of-memory' && fault.oom > 0) { fault.oom--; return error ?? { message: 'injected out of memory' }; }
    return error;
  };
  device.createBuffer = (d) => {
    if (fault.badBuffer > 0) { fault.badBuffer--; return create({ ...d, size: device.limits.maxBufferSize + 4 }); }
    return create(d);
  };
  return fault;
}

/**
 * GPU errors in setWeights (final review, Important 2), on the spiral MLP with float16 weights: an out-of-memory
 * error on the first float16 set (start buffers and decodes) rejects with a RangeError and leaves no start buffers;
 * a clean retry sets the weights exactly and trains; an invalid decode source rejects with a validation error, and a
 * caller that did not await setWeights gets that error from runChunk instead of training on stale contents.
 */
export async function setWeightsGpuErrorScenario() {
  const { loadGraph } = await import('../runtime.js');
  const { float16Bits, float16Values } = await import('../encoding.js');
  const { ir, expected, sets } = await loadSpiralFixture();
  const start = decodeTensorSet(await (await fetch('/fixtures/transfer/spiral_start.wgts')).arrayBuffer());
  const device = await getDevice();
  const rt = await loadGraph(device, ir, { matmul: 'tiled' });
  const fault = injectFaults(device);
  const caught = async (fn) => { try { await fn(); return 'no error'; } catch (e) { return `${e.name}: ${e.message}`; } };
  const out = {};
  try {
    fault.oom = 1;
    out.oom = await caught(() => rt.setWeights(start));
    out.startAfterOom = rt.start === null;
    out.retry = await caught(() => rt.setWeights(start));
    out.mismatches = [];
    for (const [name, t] of await rt.readWeights()) {
      sameList(f32Bits(t.data), f32Bits(float16Values(float16Bits(start.get(name)))), `start ${name}`, out.mismatches);
    }
    await rt.runChunk(sets.probe, { lr: expected.lr });
    out.changes = (await rt.readChanges()).size;
    fault.badBuffer = 1;
    const set = rt.setWeights(start); // not awaited
    Promise.resolve(set).catch(() => {});
    out.staleRun = await caught(() => rt.runChunk(sets.probe, { lr: expected.lr }));
    out.validation = await caught(() => set);
  } finally { fault.restore(); rt.destroy(); }
  return out;
}

/**
 * The spiral MLP in a float16 run: set the host's float16 start weights (fixtures/transfer/spiral_start.wgts), check
 * readWeights gives them exactly, run probe + chunk, readChanges, and compare with M3's change from the same start
 * (spiral_change.wgts): err = ||gpu - m3|| / ||m3|| over all params (round_tolerance's measure on a change).
 * Also the errors for readChanges before any float16 set (noStart) and float16 weights with a scale (scaled).
 */
export async function runtimeChangeScenario() {
  const { loadGraph } = await import('../runtime.js');
  const { float16Bits, float16Values } = await import('../encoding.js');
  const { ir, expected, sets } = await loadSpiralFixture();
  const start = decodeTensorSet(await (await fetch('/fixtures/transfer/spiral_start.wgts')).arrayBuffer());
  const ref = decodeTensorSet(await (await fetch('/fixtures/transfer/spiral_change.wgts')).arrayBuffer());
  const mismatches = [];
  const rt = await loadGraph(await getDevice(), ir, { matmul: 'tiled' });
  let result;
  try {
    let noStart;
    rt.setWeights(sets.weights);
    try { await rt.readChanges(); noStart = 'no error'; } catch (e) { noStart = e.message; }
    let scaled;
    const w = new Map(start);
    w.set('2.bias', { ...start.get('2.bias'), scaleExp: 3 });
    try { rt.setWeights(w); scaled = 'no error'; } catch (e) { scaled = e.message; }
    rt.setWeights(start);
    for (const [name, t] of await rt.readWeights()) {
      sameList(f32Bits(t.data), f32Bits(float16Values(float16Bits(start.get(name)))), `start ${name}`, mismatches);
    }
    await rt.runChunk(sets.probe, { lr: expected.lr });
    await rt.runChunk(sets.chunk, { lr: expected.lr });
    const changes = await rt.readChanges();
    let num = 0, den = 0;
    for (const [name, c] of changes) {
      const got = float16Values(float16Bits(c), c.scaleExp), want = float16Values(float16Bits(ref.get(name)), ref.get(name).scaleExp);
      if (JSON.stringify(c.shape) !== JSON.stringify(ref.get(name).shape)) mismatches.push(`${name}: shape ${c.shape}`);
      for (let i = 0; i < want.length; i++) { num += (got[i] - want[i]) ** 2; den += want[i] ** 2; }
    }
    result = { mismatches, keys: [...changes.keys()], wires: [...changes.values()].map((c) => c.wire), err: Math.sqrt(num / den), noStart, scaled };
  } finally { rt.destroy(); }
  return result;
}

/** Streaming (protocol 6): reading or uploading one group of params, and merging one (runtime.js merge). */
export async function runtimeMergeScenario() {
  const { loadGraph } = await import('../runtime.js');
  const { float16Bits, float16Values } = await import('../encoding.js');
  const { ir, expected, sets } = await loadSpiralFixture();
  const start = decodeTensorSet(await (await fetch('/fixtures/transfer/spiral_start.wgts')).arrayBuffer());
  const hyper = { lr: expected.lr }, out = { mismatches: [] }, bad = out.mismatches;
  const message = async (work) => { try { await work(); return 'no error'; } catch (e) { return e.message; } };
  let rt = await loadGraph(await getDevice(), ir, { matmul: 'tiled' });
  try {
    rt.setWeights(sets.weights);
    await rt.runChunk(sets.chunk, hyper);
    const all = await rt.readWeights();
    const one = await rt.readWeights(['2.weight']);
    out.oneKeys = [...one.keys()];
    sameList(f32Bits(one.get('2.weight').data), f32Bits(all.get('2.weight').data), 'readWeights([2.weight])', bad);
    const own = all.get('0.bias'), g = Float32Array.from(own.data, (_, i) => i * 0.01 - 0.3);
    await rt.merge(new Map([['0.bias', { dtype: 'float32', shape: own.shape, data: g }]]), 0.25);
    const after = await rt.readWeights();
    sameList(f32Bits(after.get('0.bias').data), f32Bits(Array.from(own.data, (o, i) => 0.25 * o + 0.75 * g[i])), 'blend', bad);
    for (const k of ['0.weight', '2.weight', '2.bias']) sameList(f32Bits(after.get(k).data), f32Bits(all.get(k).data), `untouched ${k}`, bad);
    out.unknown = await message(() => rt.merge(new Map([['nope', { dtype: 'float32', shape: own.shape, data: g }]]), 0.5));
    out.shape = await message(() => rt.merge(new Map([['0.bias', { dtype: 'float32', shape: [g.length + 1], data: new Float32Array(g.length + 1) }]]), 0.5));
    for (const [k, t] of await rt.readWeights()) sameList(f32Bits(t.data), f32Bits(after.get(k).data), `after a refused merge ${k}`, bad);
    // float16 run: the merged values become the reference readChanges subtracts
    rt.setWeights(start);
    await rt.runChunk(sets.probe, hyper);
    await rt.runChunk(sets.chunk, hyper);
    const merged = new Map([['2.weight', start.get('2.weight')]]), gv = float16Values(float16Bits(start.get('2.weight')));
    await rt.merge(merged, 0.5);
    const now = (await rt.readWeights(['2.weight'])).get('2.weight').data;
    const ch = await rt.readChanges(['2.weight']);
    out.changeKeys = [...ch.keys()];
    const c = float16Values(float16Bits(ch.get('2.weight')), ch.get('2.weight').scaleExp);
    let worst = 0, top = 0;
    for (let i = 0; i < c.length; i++) { worst = Math.max(worst, Math.abs(c[i] - (now[i] - gv[i]))); top = Math.max(top, Math.abs(now[i] - gv[i])); }
    out.changeErr = worst / top; // float16 keeps ~3 significant digits of the largest
  } finally { rt.destroy(); }
  // optimizer state is untouched: a merge that changes nothing (alpha 1) leaves training exactly as without it
  const A = await loadSpiralFixture('gpt_tiny_adamw');
  const ah = { lr: A.expected.lr };
  const losses = async (withMerge) => {
    rt = await loadGraph(await getDevice(), A.ir, { matmul: 'tiled' });
    try {
      rt.setWeights(weightsSet(A.sets));
      const l = [...(await rt.runChunk(A.sets.chunk, ah)).losses];
      if (withMerge) {
        const w = await rt.readWeights();
        await rt.merge(new Map([...w].slice(0, 2)), 1);
      }
      return [...l, ...(await rt.runChunk(A.sets.chunk, ah)).losses];
    } finally { rt.destroy(); }
  };
  out.stateKept = JSON.stringify(await losses(false)) === JSON.stringify(await losses(true));
  return out;
}
