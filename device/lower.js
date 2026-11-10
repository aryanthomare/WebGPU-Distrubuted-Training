// Graph lowering (performance sub-project): rewrite a graph's node list when it loads, before kernels are generated.
// Pure logic, no GPU. The graph on the wire (spec/ir.md) doesn't change; this is how the runtime chooses to run it.
//  - a 2-D transpose of a 2-D transpose is its source;
//  - a matmul whose operand is a 2-D transpose reads the source in place ({ ref, t: true }, see kernels/matrix.js);
//  - nodes whose values nothing reads any more are dropped.

const isRef = (a) => a !== null && typeof a === 'object' && 'ref' in a;
const MATMUL = { 'aten.mm.default': [0, 1], 'aten.addmm.default': [1, 2] }; // op -> positions of the matrix operands

/** permute(x, [1, 0]) of a 2-D x */
function isTranspose(node) {
  if (node.op !== 'aten.permute.default') return false;
  const dims = node.args[1];
  return dims.length === 2 && (dims[0] + 2) % 2 === 1 && (dims[1] + 2) % 2 === 0;
}

/** `value` (args, a nested list, a ref...) with every ref passed through `fn`. */
function mapRefs(value, fn) {
  if (Array.isArray(value)) return value.map((v) => mapRefs(v, fn));
  return isRef(value) ? fn(value) : value;
}

/** Every value name `value` (a node's args) refers to, including through fused operands. */
export function refsOf(value) {
  if (Array.isArray(value)) return value.flatMap(refsOf);
  if (isRef(value)) return [value.ref];
  return value?.fused ? refsOf(value.fused.args) : [];
}

const valuesOf = (node) => (node.outs ? node.outs.filter(Boolean).map((o) => o.name) : [node.name]);

/** @returns the nodes to run, in order (unchanged nodes are the graph's own objects) */
export function lower(ir, { fuse = true } = {}) {
  const outputs = new Set(ir.outputs.map((o) => o.ref));
  const alias = new Map(); // value name -> the equal value to read instead
  const made = new Map(); // value name -> its lowered single-output node
  let nodes = ir.nodes.map((n) => {
    let node = n;
    if (refsOf(n.args).some((r) => alias.has(r))) {
      node = { ...n, args: mapRefs(n.args, (a) => (alias.has(a.ref) ? { ...a, ref: alias.get(a.ref) } : a)) };
    }
    if (isTranspose(node)) {
      const src = made.get(node.args[0].ref);
      if (src && isTranspose(src) && !outputs.has(node.name)) alias.set(node.name, src.args[0].ref);
    }
    if (node.op in MATMUL) {
      const args = [...node.args];
      for (const p of MATMUL[node.op]) {
        const src = made.get(args[p].ref);
        if (src && isTranspose(src)) args[p] = { ref: src.args[0].ref, t: true };
      }
      node = { ...node, args };
    }
    if (!node.outs) made.set(node.name, node);
    return node;
  });

  // drop what nothing reads, last node first so whole dead chains go
  const used = new Set(outputs);
  nodes = nodes.reverse().filter((node) => {
    if (!valuesOf(node).some((v) => used.has(v))) return false;
    for (const r of refsOf(node.args)) used.add(r);
    return true;
  }).reverse();
  return nodes;
}
