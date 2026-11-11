// Matmul kernel per shape, chosen when a graph loads (runtime.js): both kernels (kernels/matrix.js) are timed on the
// graph's own buffers on this device, and reg8 is kept only where it is clearly faster.
export const MATMUL_OPS = new Set(['aten.mm.default', 'aten.addmm.default', 'aten.bmm.default']);
export const MATMUL_SETTINGS = ['auto', 'tiled', 'reg8'];
const MARGIN = 0.1; // reg8 must be this much faster: timing noise must not flip the choice
// Below this a shape isn't timed and uses tiled: reg8 gains only on large shapes, and each timing costs load time.
export const MIN_FLOPS = 2 ** 25; // ~34 MFLOP: Baby GPT's 768x128x384 and larger; not its 128x128 or attention bmms
const TARGET_MS = 4; // the timed difference at least this long (headless Chrome's timer resolves 0.1 ms)
const MAX_REPS = 1024, ROUNDS = 3;

/** 'reg8' if it took at most (1 - margin) of tiled's time; 'tiled' otherwise, or when reg8 failed (null). */
export function pickMatmul({ tiled, reg8 }, margin = MARGIN) {
  return reg8 != null && reg8 <= tiled * (1 - margin) ? 'reg8' : 'tiled';
}

/** 2 * outputs * inner length (bmm: outputs include the batch). */
export function matmulFlops(node, metaOf) {
  const a = node.op === 'aten.addmm.default' ? node.args[1] : node.args[0];
  const shape = metaOf(a.ref).shape;
  return 2 * node.out.shape.reduce((x, y) => x * y, 1) * (a.t ? shape.at(-2) : shape.at(-1));
}

/** A readable label for a matmul node's shape, e.g. "mm a[33,70]T b[33,65] -> [70,65]". */
export function describeMatmul(node, metaOf) {
  const args = node.op === 'aten.addmm.default' ? node.args.slice(1) : node.args;
  const operand = (x, name) => `${name}[${metaOf(x.ref).shape}]${x.t ? 'T' : ''}`;
  const bias = node.op === 'aten.addmm.default' ? ` + bias[${metaOf(node.args[0].ref).shape}]` : '';
  return `${node.op.split('.')[1]} ${operand(args[0], 'a')} ${operand(args[1], 'b')}${bias} -> [${node.out.shape}]`;
}

/**
 * Milliseconds per dispatch of each kernel ({name: {pipeline, bindGroup, workgroups}}), as a slope: the time of 2r
 * dispatches in one submit minus the time of r, over r, which cancels a submit's fixed cost (milliseconds of latency,
 * more than a small kernel takes). r doubles until that difference reaches TARGET_MS for the first kernel; every kernel
 * then uses the same r, and the best of ROUNDS interleaved submits of each length is kept.
 */
export async function timeKernels(device, kernels) {
  const timed = async ({ pipeline, bindGroup, workgroups }, reps) => {
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    for (let i = 0; i < reps; i++) pass.dispatchWorkgroups(...workgroups);
    pass.end();
    const t0 = performance.now();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    return performance.now() - t0;
  };
  const entries = Object.entries(kernels);
  for (const [, k] of entries) await timed(k, 1); // warm up
  let reps = 1;
  while (reps < MAX_REPS && await timed(entries[0][1], 2 * reps) - await timed(entries[0][1], reps) < TARGET_MS) reps *= 2;
  const best = Object.fromEntries(entries.map(([name]) => [name, [Infinity, Infinity]]));
  for (let r = 0; r < ROUNDS; r++) {
    for (const [name, k] of entries) {
      best[name][0] = Math.min(best[name][0], await timed(k, reps));
      best[name][1] = Math.min(best[name][1], await timed(k, 2 * reps));
    }
  }
  return Object.fromEntries(entries.map(([name]) => [name, Math.max(1e-6, (best[name][1] - best[name][0]) / reps)]));
}
