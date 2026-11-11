// Page side of `npm run bench`: load a benchmark graph (fixtures/bench/, from scripts/make_bench.py), train a few
// steps on random weights and batches, and report speed. Speed doesn't depend on the values, so nothing is downloaded.
import { DTYPES } from '../encoding.js';
import { getDevice } from '../gpu.js';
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

/** @returns { stepMs, gflops, flops, kernels, plannedBytes, valueBytes, loadMs, top: [{ label, op, ms }] } */
/** The matmul kernel chosen per shape (runtime option matmul 'auto'), as lines: kernel, both timings, shape. */
export const choiceLines = (choices) => (choices.length ? ['matmul kernels by shape (ms per kernel: tiled / reg8):',
  ...choices.map((c) => `  ${c.kernel.padEnd(5)} ${c.ms === null ? '(small: not timed)' : `${c.ms.tiled.toFixed(3)} / ${c.ms.reg8 === null ? 'n/a' : c.ms.reg8.toFixed(3)}`}  x${c.kernels}  ${c.shape}`)]
  : []);

export async function bench({ graph, steps = 4, perKernel = true, topN = 12, options = {} }) {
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
    // constants (masks) are ones: speed doesn't depend on them
    rt.setWeights(new Map([...rt.params.map((p) => [p.state_dict, randomTensor(p.dtype, p.shape)]),
      ...rt.consts.map((c) => [c.state_dict, randomTensor(c.dtype, c.shape, 0, 1)])]));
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

    const top = [];
    if (perKernel) {
      const time = async (s, reps) => {
        const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
        pass.setPipeline(s.pipeline);
        pass.setBindGroup(0, s.bindGroup);
        for (let k = 0; k < reps; k++) pass.dispatchWorkgroups(...s.workgroups);
        pass.end();
        const t = performance.now();
        device.queue.submit([enc.finish()]);
        await device.queue.onSubmittedWorkDone();
        return (performance.now() - t) / reps;
      };
      for (const s of rt.steps) {
        const once = await time(s, 1);
        top.push({ label: s.label, op: s.op, ms: once < 50 ? await time(s, 20) : once });
      }
      top.sort((a, b) => b.ms - a.ms);
    }
    return { stepMs, gflops: flops / (stepMs / 1000) / 1e9, flops, kernels: rt.steps.length, loadMs,
      plannedBytes: rt.plannedBytes ?? null, valueBytes: rt.valueBytes ?? null, losses: r.losses,
      matmulChoices: rt.matmulChoices,
      kernelMs: top.reduce((a, t) => a + t.ms, 0), top: top.slice(0, topN) };
  } finally {
    rt.destroy();
  }
}
