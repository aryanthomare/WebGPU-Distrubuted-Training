// Matmul kernel per device, chosen when a graph loads (runtime.js): whole training steps are timed with each kernel
// (kernels/matrix.js) on this device, and reg8 is kept only if a step is clearly faster. Measured 2026-11-11, Baby GPT:
// reg8 16% faster on an iPhone, 7-16% slower on an RTX 5080 (docs/benchmarks.md). Whole steps, not single kernels:
// a phone's timer resolves ~1 ms, too coarse for one kernel, and a step is 40-300 ms there.
export const MATMUL_OPS = new Set(['aten.mm.default', 'aten.addmm.default', 'aten.bmm.default']);
export const MATMUL_SETTINGS = ['auto', 'tiled', 'reg8'];
const MARGIN = 0.05; // reg8 must be this much faster: timing noise must not flip the choice
const TARGET_MS = 20; // the timed difference at least this long: 2% of it is a phone's ~1 ms timer resolution
const ROUNDS = 3;

/** 'reg8' if its step took at most (1 - margin) of tiled's; 'tiled' otherwise, or when reg8 failed (null). */
export function pickMatmul({ tiled, reg8 }, margin = MARGIN) {
  return reg8 != null && reg8 <= tiled * (1 - margin) ? 'reg8' : 'tiled';
}

/**
 * Milliseconds per repetition of each candidate ({name: (pass) => encodes one repetition into a compute pass}), as a
 * slope: the time of 2r repetitions in one submit minus the time of r, over r, which cancels a submit's fixed cost
 * (milliseconds of latency). r doubles (while 2r stays within maxReps) until that difference reaches TARGET_MS for
 * the first candidate; every candidate then uses the same r, and the best of ROUNDS submits of each length is kept, the order
 * reversed every round (a GPU's clock rising while it's timed must not favour whichever runs later).
 */
export async function timeCandidates(device, candidates, maxReps) {
  const timed = async (encode, reps) => {
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (let i = 0; i < reps; i++) encode(pass);
    pass.end();
    const t0 = performance.now();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    return performance.now() - t0;
  };
  const entries = Object.entries(candidates);
  for (const [, encode] of entries) await timed(encode, 1); // warm up
  let reps = 1;
  while (4 * reps <= maxReps && await timed(entries[0][1], 2 * reps) - await timed(entries[0][1], reps) < TARGET_MS) reps *= 2;
  const best = Object.fromEntries(entries.map(([name]) => [name, [Infinity, Infinity]]));
  for (let r = 0; r < ROUNDS; r++) {
    for (const [name, encode] of (r % 2 ? [...entries].reverse() : entries)) {
      best[name][0] = Math.min(best[name][0], await timed(encode, reps));
      best[name][1] = Math.min(best[name][1], await timed(encode, 2 * reps));
    }
  }
  return Object.fromEntries(entries.map(([name]) => [name, Math.max(1e-6, (best[name][1] - best[name][0]) / reps)]));
}
