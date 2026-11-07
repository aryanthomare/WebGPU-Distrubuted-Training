// Runs inside the headless Chrome test page: executes kernels on the real GPU and compares with M3's tensors.
// Results cross back to Node via page.evaluate, so everything returned is plain JSON.
import { decodeTensorSet, DTYPES } from '../encoding.js';
import { getDevice, runNode } from '../gpu.js';
import { compareTensors } from './compare.js';

let cases;

/** The spiral graph plus every input/node tensor of one probe step, as recorded by M3. */
function loadCases() {
  cases ??= (async () => {
    const ir = await (await fetch('/fixtures/ir/spiral_mlp/graph.json')).json();
    const env = decodeTensorSet(await (await fetch('/fixtures/kernels/spiral_probe/env.wgts')).arrayBuffer());
    const metas = new Map();
    for (const i of ir.inputs) metas.set(i.name, { dtype: i.dtype, shape: i.shape });
    for (const n of ir.nodes) metas.set(n.name, n.out);
    return { ir, env, metaOf: (name) => metas.get(name) };
  })();
  return cases;
}

const plain = (t) => ({ dtype: t.dtype, shape: t.shape, data: Array.from(t.data) });

/** Run every real graph node whose op is in `ops`; returns { count, failures }. */
export async function runRealNodes(ops) {
  const { ir, env, metaOf } = await loadCases();
  const device = await getDevice();
  const failures = [];
  let count = 0;
  for (const node of ir.nodes.filter((n) => ops.includes(n.op))) {
    count++;
    try {
      const msg = compareTensors(await runNode(device, node, env, metaOf), env.get(node.name), `${node.name} (${node.op})`);
      if (msg) failures.push(msg);
    } catch (e) {
      failures.push(`${node.name} (${node.op}): ${e.message.split('\n')[0]}`);
    }
  }
  return { count, failures };
}

/** The graph's op list. */
export async function graphOps() {
  return (await loadCases()).ir.ops;
}

/**
 * Run a hand-built single node. `inputs` maps names to { dtype, shape, values } (values in wire form).
 * Returns the output as { dtype, shape, data: number[] }.
 */
export async function runSynthetic(op, args, out, inputs = {}, kwargs = {}) {
  const env = new Map(Object.entries(inputs).map(([k, t]) => [k, { dtype: t.dtype, shape: t.shape, data: DTYPES[t.dtype][1].from(t.values) }]));
  const node = { name: 'synthetic', op, args, kwargs, out };
  return plain(await runNode(await getDevice(), node, env, (r) => ({ dtype: env.get(r).dtype, shape: env.get(r).shape })));
}
