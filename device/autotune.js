// Matmul kernel per device, chosen when a graph loads (runtime.js): whole training steps are timed with each kernel
// (kernels/matrix.js) on this device, and reg8 is kept only if it is clearly and consistently faster. Measured
// 2026-11-11, Baby GPT: reg8 12-25% faster on an iPhone, 7-16% slower on an RTX 5080 (docs/benchmarks.md).
// Whole steps, not single kernels: a phone's timer resolves ~1 ms, and a step is 30-300 ms there. The choice used
// to come from a slope (time of 2r steps minus r) best of 3 rounds, right after load: on the iPhone that came out
// 5-10 ms off the real step times and picked tiled in two of four runs (runs/bench jobs 7-10). So now: warm the GPU
// up first (its clock rises while it works), then time the two kernels back to back in pairs, alternating which
// goes first, and keep reg8 only on a median speedup that most pairs agree with.
import { generateNode } from './gpu.js';

// a convolution runs on these kernels too, if it has enough channels (kernels/conv.js)
const MATMUL_OPS = new Set(['aten.mm.default', 'aten.addmm.default', 'aten.bmm.default', 'aten.convolution.default', 'aten.convolution_backward.default']);
export const KERNEL_NAMES = ['tiled', 'reg8', 'reg8x4']; // kernels/matrix.js; tiled is the default and the fallback
export const MATMUL_SETTINGS = ['auto', ...KERNEL_NAMES];
const MARGIN = 0.02; // another kernel's median speedup over tiled must be at least this: timing noise must not flip the choice (medians repeat within 1%)
const MAJORITY = 0.7; // ... and it must be faster in at least this share of the rounds
const WARM_MS = 300; // tiled steps run this long before any timing
const SAMPLE_MS = 50; // one timed submit at least this long (a phone's 1 ms timer is 2% of it), within maxReps
const PAIRS = 10, MIN_PAIRS = 6, BUDGET_MS = 8000; // past the budget, stop at MIN_PAIRS (1 s steps: nanogpt-char)
const TARGET_MS = 20; // timeCandidates: the timed difference at least this long
const ROUNDS = 3;

/**
 * The key a remembered choice is stored under (runtime.js `matmulCache`): SHA-256 hex of the adapter's vendor,
 * architecture and description, every matmul shader's text for both kernels and the margin, so a change to the
 * kernels, the lowering, the shapes or the rule never reuses an old choice.
 */
export async function matmulKey(info, codes, margin = MARGIN) {
  const text = JSON.stringify([info.vendor ?? '', info.architecture ?? '', info.description ?? '', codes, margin]);
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(text));
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

/** The shaders of `node` with each kernel, in KERNEL_NAMES order ('(none)' for a kernel that can't be generated); null if the choice changes nothing. */
export function matmulCodes(node, metaOf) {
  if (!MATMUL_OPS.has(node.op)) return null;
  const [tiled, ...others] = KERNEL_NAMES.map((matmul) => {
    try { return generateNode({ ...node, matmul }, metaOf).map((p) => p.code); } catch { return ['(none)']; }
  });
  return others.some((codes) => codes.length !== tiled.length || tiled.some((code, k) => code !== codes[k])) ? [tiled, ...others].flat() : null;
}

export function median(xs) {
  const s = [...xs].sort((a, b) => a - b), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/**
 * The kernel to run: of the other kernels in the rounds, those whose median of (tiled - it) / tiled is at least `margin`
 * and that were faster in at least MAJORITY of the rounds qualify, and the one with the largest median gain wins;
 * 'tiled' when none does, with no rounds. A kernel with a null in any round (it failed) is left out.
 * @param pairs Array<{ tiled: ms, [kernel]: ms | null }>, ms per step (timePairs); the Swift runtime sends tiled and reg8
 */
export function pickMatmul(pairs, margin = MARGIN) {
  if (!pairs.length) return 'tiled';
  let best = 'tiled', bestGain = -Infinity;
  for (const name of Object.keys(pairs[0]).filter((k) => k !== 'tiled')) {
    if (pairs.some((p) => p[name] == null)) continue;
    const gains = pairs.map((p) => (p.tiled - p[name]) / p.tiled), gain = median(gains);
    if (gain >= margin && gains.filter((g) => g > 0).length >= Math.ceil(MAJORITY * pairs.length) && gain > bestGain) [best, bestGain] = [name, gain];
  }
  return best;
}

/**
 * Time the candidates ({ tiled, ...others }: name -> (pass) => encodes one step into a compute pass) in rounds, ms per
 * step. First tiled steps run for WARM_MS of wall time, which also settles n, the steps per submit: doubled while a
 * submit is under SAMPLE_MS and 2n stays within maxReps. Then round i times each with n steps, starting at candidate
 * i % count in key order (two candidates alternate which goes first): PAIRS rounds, or MIN_PAIRS once BUDGET_MS has
 * passed. `clock` is for tests.
 */
export async function timePairs(device, candidates, maxReps, clock = () => performance.now()) {
  const timed = async (encode, n) => {
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (let i = 0; i < n; i++) encode(pass);
    pass.end();
    const t0 = clock();
    device.queue.submit([enc.finish()]);
    await device.queue.onSubmittedWorkDone();
    return clock() - t0;
  };
  const start = clock();
  let n = 1;
  while (clock() - start < WARM_MS) { // wall time, not submit time: a skipped (invalid) submit reads ~0 ms
    const t = await timed(candidates.tiled, n);
    if (t < SAMPLE_MS && 2 * n <= maxReps) n *= 2;
  }
  const names = Object.keys(candidates), pairs = [];
  while (pairs.length < PAIRS && !(pairs.length >= MIN_PAIRS && clock() - start >= BUDGET_MS)) {
    const p = {}, first = pairs.length % names.length;
    for (const name of [...names.slice(first), ...names.slice(0, first)]) p[name] = (await timed(candidates[name], n)) / n;
    pairs.push(Object.fromEntries(names.map((name) => [name, p[name]])));
  }
  return pairs;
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
