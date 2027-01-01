// `npm run bench -- [--graph bench_mlp_b16384.json] [--steps 4] [--no-kernels] [--top 12] [--no-fuse] [--no-split-k] [--matmul tiled|reg8|reg8x4] [--headed]`
// Trains a benchmark graph in Chrome and prints the step time, the score (matmul GFLOP/s) and the slowest nodes.
// Make the graph first, from the repo root: python -m scripts.make_bench bench_mlp 16384
import { byOpLines, choiceLines } from './bench/page.js';
import { closeBrowser, evaluate } from './tests/browser.js';

const args = process.argv.slice(2);
const opt = (name, fallback) => (args.includes(name) ? args[args.indexOf(name) + 1] : fallback);
const config = { graph: opt('--graph', 'bench_mlp_b16384.json'), steps: Number(opt('--steps', 4)),
  perKernel: !args.includes('--no-kernels'), topN: Number(opt('--top', 12)),
  options: { ...(args.includes('--no-fuse') && { fuse: false }), ...(args.includes('--no-split-k') && { splitK: false }), ...(args.includes('--matmul') && { matmul: opt('--matmul') }) } };

try {
  const r = await evaluate(async (c) => (await import('/device/bench/page.js')).bench(c), config);
  const mb = (b) => (b === null ? 'n/a' : `${(b / 2 ** 20).toFixed(1)} MB`);
  console.log(`${config.graph}: ${r.stepMs.toFixed(2)} ms/step, ${r.gflops.toFixed(1)} GFLOP/s (${(r.flops / 1e9).toFixed(2)} GFLOP/step)`);
  console.log(`kernels/step ${r.kernels}, load ${r.loadMs.toFixed(0)} ms, GPU memory planned ${mb(r.plannedBytes)} of ${mb(r.valueBytes)} (all values)`);
  if (!r.losses.every(Number.isFinite)) console.log(`warning: non-finite losses ${r.losses}`);
  for (const line of [...choiceLines(r.matmulChoice), ...byOpLines(r.byOp, r.stepMs)]) console.log(line);
  if (r.top.length) {
    console.log(`slowest nodes, each run alone (sum of all ${r.kernelMs.toFixed(2)} ms):`);
    for (const t of r.top) console.log(`  ${t.ms.toFixed(3).padStart(9)} ms  ${t.label.padEnd(16)} ${t.op}`);
  }
} finally {
  await closeBrowser();
}
