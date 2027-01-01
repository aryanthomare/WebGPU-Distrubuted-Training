// Page side of `npm run bench`: load a benchmark graph (fixtures/bench/, from scripts/make_bench.py), train a few
// steps on random weights and batches, and report speed. Nothing is downloaded: speed depends only on where index values point
// (indexedRows), not on the other values.
import { KERNEL_NAMES, timeCandidates } from '../autotune.js';
import { DTYPES } from '../encoding.js';
import { getDevice } from '../gpu.js';
import { refsOf } from '../lower.js';
import { loadGraph } from '../runtime.js';

const numelOf = (shape) => shape.reduce((a, b) => a * b, 1);
const MATMUL = { 'aten.mm.default': 0, 'aten.addmm.default': 1, 'aten.bmm.default': 0 }; // op -> position of the first matrix operand

function randomTensor(dtype, shape, classes, fill = null) {
  const data = new DTYPES[dtype][1](numelOf(shape));
  if (fill !== null) data.fill(fill);
  else if (dtype === 'float32') for (let i = 0; i < data.length; i++) data[i] = (Math.random() * 2 - 1) * 0.02;
  else for (let i = 0; i < data.length; i++) data[i] = Math.floor(Math.random() * classes);
  return { dtype, shape, data };
}

// op -> [position of its index tensor, position of the tensor whose rows it picks, position of the dim (none: 0)]
const INDEXED = { 'aten.embedding.default': [1, 0], 'aten.index_put.default': [1, 0], 'aten.gather.default': [2, 0, 1], 'aten.scatter.value': [2, 0, 1],
  'aten.scatter.src': [2, 0, 1], 'aten.scatter_add.default': [2, 0, 1], 'aten.scatter_reduce.two': [2, 0, 1] };

/**
 * How many rows the integer constant `name` picks from, following it through integer nodes to where it is used as an
 * index; 1 if it never is. A constant of ones would send every entry to the same row, which an index write is slow at.
 */
export function indexedRows(ir, name) {
  const shapes = new Map([...ir.inputs, ...ir.nodes.filter((n) => n.out).map((n) => ({ name: n.name, ...n.out }))].map((v) => [v.name, v.shape]));
  const from = new Set([name]); // the constant and the integers made from it
  for (const n of ir.nodes) {
    const [at, of, dim] = INDEXED[n.op] ?? [];
    if (at !== undefined && refsOf(n.args[at]).some((r) => from.has(r))) return shapes.get(n.args[of].ref).at(dim === undefined ? 0 : n.args[dim]);
    if (n.out?.dtype === 'int64' && refsOf(n.args).some((r) => from.has(r))) from.add(n.name);
  }
  return 1;
}

const OPTIMIZER = 'optimizer (writes params/state)';

/** The by-op table as lines: ms per step, share of the step, kernel count, op. */
export function byOpLines(rows, stepMs) {
  if (!rows.length) return [];
  const sum = rows.reduce((a, o) => a + o.ms, 0);
  return [`time per step by op (each op's kernels timed together; sum ${sum.toFixed(2)} of ${stepMs.toFixed(2)} ms/step):`,
    ...rows.map((o) => `${o.ms.toFixed(3).padStart(9)} ms ${(100 * o.ms / stepMs).toFixed(1).padStart(5)}%  ${String(o.n).padStart(4)} x ${o.op}`)];
}

/**
 * A step's kernels grouped by short op name (aten.mm.default -> mm; a fused chain counts as its last op), with the
 * kernels that write a new param or optimizer state value (`updates`: their labels) grouped as the optimizer.
 * @returns Map<group, steps in step order>, groups in order of first appearance
 */
export function groupSteps(steps, updates) {
  const groups = new Map();
  for (const s of steps) {
    const key = updates.has(s.label) ? OPTIMIZER : s.op.replace(/^aten\./, '').replace(/\.(default|Tensor|Scalar|int|dims)$/, '');
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(s);
  }
  return groups;
}

/**
 * A step's kernels by node: a node's parts (scratch labels `<node>#...`, then the node) build on each other, so they only
 * run together. Repeated alone, index_put's linking kernel makes lists that never end, and the GPU hangs.
 */
export function nodeSteps(steps) {
  const nodes = new Map();
  for (const s of steps) {
    const node = s.label.split('#')[0];
    nodes.set(node, [...(nodes.get(node) ?? []), s]);
  }
  return [...nodes.values()];
}

/**
 * GPU time per step of each group's kernels, each group timed alone in one submit (in step order, on whatever the
 * buffers hold: speed doesn't depend on the values), as a slope (autotune.js), so a 1 ms timer still resolves it.
 * @returns [{ op, n, ms }], largest first
 */
async function timeByOp(device, rt) {
  const updates = new Set(rt.ir.outputs.filter((o) => o.role === 'param' || o.role === 'state').map((o) => o.ref));
  const rows = [];
  for (const [op, steps] of groupSteps(rt.steps, updates)) {
    const encode = (pass) => {
      for (const s of steps) {
        pass.setPipeline(s.pipeline);
        pass.setBindGroup(0, s.bindGroup);
        pass.dispatchWorkgroups(...s.workgroups);
      }
    };
    const { g } = await timeCandidates(device, { g: encode }, Math.max(2, Math.floor(8192 / steps.length)));
    rows.push({ op, n: steps.length, ms: g });
  }
  return rows.sort((a, b) => b.ms - a.ms);
}

/**
 * Every matmul kernel in turn, twice (tiled, reg8, reg8x4, tiled, ...), `steps` steps each, in one page: the same
 * temperature for each. onRun(matmul) is called before each run. @returns [{ matmul, stepMs }]
 */
export async function compareKernels(graph, steps, options = {}, onRun = () => {}) {
  const runs = [];
  for (const matmul of [...KERNEL_NAMES, ...KERNEL_NAMES]) {
    onRun(matmul);
    const r = await bench({ graph, steps, perKernel: false, byOp: false, options: { ...options, matmul } });
    runs.push({ matmul, stepMs: r.stepMs });
  }
  return runs;
}

/** @returns { stepMs, gflops, flops, kernels, plannedBytes, valueBytes, loadMs, top: [{ label, op, ms }] } */
/** The matmul kernel chosen for this device (runtime option matmul 'auto'), as lines. */
export const choiceLines = (c) => (c ? [c.ms ? `matmul kernel: ${c.kernel} (kernels of a step: ${Object.entries(c.ms)
  .map(([k, ms]) => `${k} ${ms == null ? 'did not compile' : `${ms.toFixed(2)} ms`}`).join(', ')})`
  : `matmul kernel: ${c.kernel}${c.remembered ? ' (remembered)' : ' (no other kernel compiled)'}`] : []);

export async function bench({ graph, steps = 4, perKernel = true, byOp = true, topN = 12, options = {} }) {
  const res = await fetch(`/fixtures/bench/${encodeURIComponent(graph)}`);
  // a missing graph is a 404 page, which Safari's res.json() reports only as "did not match the expected pattern"
  if (!res.ok) throw new Error(`graph ${JSON.stringify(graph)}: HTTP ${res.status} (make it on the host: python -m scripts.make_bench)`);
  const ir = await res.json();
  const device = await getDevice();
  const t0 = performance.now();
  const rt = await loadGraph(device, ir, options);
  const loadMs = performance.now() - t0;
  try {
    const classes = ir.nodes.find((n) => n.op === 'aten._log_softmax.default')?.out.shape.at(-1) ?? 2;
    // constants (masks) are ones, but indices are spread over the rows they pick from
    const constant = (c, rows) => randomTensor(c.dtype, c.shape, rows, rows > 1 ? null : 1);
    rt.setWeights(new Map([...rt.params.map((p) => [p.state_dict, randomTensor(p.dtype, p.shape)]),
      ...rt.consts.map((c) => [c.state_dict, constant(c, c.dtype === 'int64' ? indexedRows(ir, c.name) : 1)])]));
    const chunk = (n) => new Map(rt.batchInputs.map((i) => [i.batch_name,
      randomTensor(i.dtype, [n * ir.batch_size, ...i.shape.slice(1)], classes)]));
    const hyper = Object.fromEntries(rt.hyperInputs.map((h) => [h.hyper_name, 0.01]));
    await rt.runChunk(chunk(1), hyper); // warm-up: first use of every pipeline
    const r = await rt.runChunk(chunk(steps), hyper);
    const stepMs = r.gpuMs / r.steps;

    // 2*M*K*N per matmul (times B for bmm); everything else counts no operations but its time counts
    let flops = 0;
    for (const n of ir.nodes) {
      if (!(n.op in MATMUL)) continue;
      const k = rt.metas.get(n.args[MATMUL[n.op]].ref).shape.at(-1);
      flops += 2 * numelOf(n.out.shape) * k;
    }

    const ops = byOp ? await timeByOp(device, rt) : [];
    const top = [];
    if (perKernel) {
      const time = async (parts, reps) => {
        const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
        for (let k = 0; k < reps; k++) {
          for (const s of parts) {
            pass.setPipeline(s.pipeline);
            pass.setBindGroup(0, s.bindGroup);
            pass.dispatchWorkgroups(...s.workgroups);
          }
        }
        pass.end();
        const t = performance.now();
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        return (performance.now() - t) / reps;
      };
      for (const parts of nodeSteps(rt.steps)) {
        const once = await time(parts, 1), { label, op } = parts.at(-1);
        top.push({ label, op, ms: once < 50 ? await time(parts, 20) : once });
      }
      top.sort((a, b) => b.ms - a.ms);
    }
    return { stepMs, gflops: flops / (stepMs / 1000) / 1e9, flops, kernels: rt.steps.length, loadMs,
      plannedBytes: rt.plannedBytes ?? null, valueBytes: rt.valueBytes ?? null, losses: r.losses,
      matmulChoice: rt.matmulChoice, byOp: ops,
      kernelMs: top.reduce((a, t) => a + t.ms, 0), top: top.slice(0, topN) };
  } finally {
    rt.destroy();
  }
}
