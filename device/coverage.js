// Can this runtime run a graph? node coverage.js <graph.json> prints { missing: [op], refused: ["op: why"] }: ops
// without a kernel, and nodes whose kernel generator refuses their options. No GPU: it only generates the shaders.
import { readFileSync } from 'node:fs';

import { generateNode } from './gpu.js';
import { KERNELS } from './kernels/index.js';
import { lower } from './lower.js';

const ir = JSON.parse(readFileSync(process.argv[2]));
const missing = ir.ops.filter((op) => !(op in KERNELS));
const metas = new Map(ir.inputs.map((i) => [i.name, i]));
for (const n of ir.nodes) {
  if (n.outs) for (const o of n.outs) { if (o) metas.set(o.name, o); }
  else metas.set(n.name, n.out);
}
const nodes = missing.length ? ir.nodes : lower(ir);
for (const n of nodes) if (!n.outs && !metas.has(n.name)) metas.set(n.name, n.out); // made by lower.js
const refused = new Set();
for (const n of nodes) {
  if (n.view || !(n.op in KERNELS)) continue;
  try { generateNode(n, (name) => metas.get(name)); } catch (e) { refused.add(`${n.op}: ${e.message}`); }
}
console.log(JSON.stringify({ missing, refused: [...refused] }));
