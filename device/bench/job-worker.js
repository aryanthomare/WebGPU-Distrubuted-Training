// One benchmark job (agent.html) in a fresh worker: a worker has its own module map, so the job runs the code the
// host serves now, not the code the agent page loaded when it was opened. Messages out: { log }, then { result } or
// { error }.
import { bench, compareKernels } from './page.js';

/** { graph, steps?, matmul?, compare?, nofuse?, nosplitk?, perKernel? } -> the bench result (or { compare: runs }). */
async function run(job) {
  const options = { ...(job.matmul && { matmul: job.matmul }), ...(job.nofuse && { fuse: false }), ...(job.nosplitk && { splitK: false }) };
  if (job.compare) return { compare: await compareKernels(job.graph, job.compare, options, (m) => postMessage({ log: `  ${m}…` })) };
  return bench({ graph: job.graph, steps: job.steps ?? 4, perKernel: job.perKernel ?? false, options });
}

self.onmessage = async ({ data: job }) => {
  try {
    postMessage({ result: await run(job) });
  } catch (e) {
    postMessage({ error: e.message });
  }
};
