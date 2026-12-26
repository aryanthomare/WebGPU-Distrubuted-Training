// GPU access and a single-node runner (used by kernel tests now, by the M5 runtime later).
import { DTYPES } from './encoding.js';
import { KERNELS } from './kernels/index.js';
import { dispatch } from './kernels/wgsl.js';

/** Training is GPU-only: refuse missing or software-fallback adapters. */
export function requireRealAdapter(adapter) {
  if (!adapter) throw new Error('no WebGPU adapter available');
  const info = adapter.info ?? {};
  // older Chrome puts the flag on the adapter itself; SwiftShader is Chrome's software GPU
  const software = /swiftshader/i.test(`${info.vendor ?? ''} ${info.architecture ?? ''} ${info.description ?? ''}`);
  if (info.isFallbackAdapter || adapter.isFallbackAdapter || software) {
    throw new Error('only a fallback (software) adapter is available; training needs a real GPU');
  }
  return adapter;
}

let devicePromise;

/** The page's GPU device (browser WebGPU). Tests run in headless Chrome, so this is the same path devices use. */
export function getDevice() {
  if (devicePromise) return devicePromise;
  const p = (async () => {
    if (!globalThis.navigator?.gpu) throw new Error('no WebGPU adapter available (navigator.gpu is missing)');
    const adapter = requireRealAdapter(await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }));
    // the adapter's real buffer limits, not WebGPU's defaults (128 MiB per binding): big models need them
    const { maxStorageBufferBindingSize, maxBufferSize } = adapter.limits;
    const device = await adapter.requestDevice({ requiredLimits: { maxStorageBufferBindingSize, maxBufferSize } });
    device.lost.then(() => { if (devicePromise === p) devicePromise = undefined; }); // next call gets a fresh device
    return device;
  })();
  p.catch(() => { if (devicePromise === p) devicePromise = undefined; }); // don't cache a failure either
  devicePromise = p;
  return p;
}

function upload(device, t) {
  const buf = device.createBuffer({ size: Math.max(4, t.data.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  if (t.data.byteLength) device.queue.writeBuffer(buf, 0, t.data.buffer, t.data.byteOffset, t.data.byteLength);
  return buf;
}

/**
 * Generate one node's kernels (no GPU): one part per value it writes (a single-output node has one; a multi-output
 * node, graph version 2, one per non-null output). A part with `scratch` ({ name, dtype, shape }) writes a value only the
 * node's later parts read; several parts may write the same one, in turn.
 * @returns Array<{ code, refs: string[], numel, out: value name, workgroups: number[], scratch? }>
 */
export function generateNode(node, metaOf) {
  const gen = KERNELS[node.op];
  if (!gen) throw new Error(`no kernel for ${node.op}`);
  const generated = gen(node, metaOf);
  const parts = Array.isArray(generated) ? generated.map((g) => ({ ...g, out: g.scratch?.name ?? (node.outs ? node.outs[g.out].name : node.name) }))
    : [{ ...generated, out: node.name }];
  return parts.map((p) => ({ ...p, workgroups: p.workgroups ?? dispatch(p.numel) }));
}

/**
 * Generate and compile one node's kernels. Shapes are baked in, so the pipelines are reusable for every step.
 * @returns Promise<Array<{ pipeline: GPUComputePipeline|null, refs: string[], numel: number, code: string, out: string,
 *   workgroups: number[] }>> (`out` is the value name the part writes; pipeline null when numel is 0; `workgroups`
 *   is the dispatch size, a generator's own or `dispatch(numel)`)
 */
export async function compileNode(device, node, metaOf) {
  const compiled = [];
  for (const { code, refs, numel, out, workgroups, scratch } of generateNode(node, metaOf)) {
    if (numel === 0) { compiled.push({ pipeline: null, refs, numel, code, out, workgroups, scratch }); continue; }
    let pipeline, err;
    device.pushErrorScope('validation');
    try {
      const module = device.createShaderModule({ code });
      pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
    } finally {
      err = await device.popErrorScope(); // always pop, even if a call above threw
    }
    if (err) throw new Error(`node ${node.name} (${node.op}): ${err.message}\n${code}`);
    compiled.push({ pipeline, refs, numel, code, out, workgroups, scratch });
  }
  return compiled;
}

/** The {dtype, shape} of the value `name` that `node` writes. */
const outMeta = (node, name) => (node.outs ? node.outs.find((o) => o?.name === name) : node.out);

/**
 * Run one graph node on the GPU (kernel tests).
 * @param inputs Map<refName, Tensor>   @param metaOf (refName) => {dtype, shape}
 * @returns Promise<Tensor> with node.out's dtype/shape, or for a multi-output node an array aligned with node.outs
 *   (null where the output is null)
 */
export async function runNode(device, node, inputs, metaOf) {
  const parts = await compileNode(device, node, metaOf);
  const results = new Map();
  for (const part of parts) {
    const env = results.size ? new Map([...inputs, ...results]) : inputs;
    results.set(part.out, await runPart(device, node, part, part.scratch ?? outMeta(node, part.out), env));
  }
  return node.outs ? node.outs.map((o) => (o ? results.get(o.name) : null)) : results.get(node.name);
}

async function runPart(device, node, { pipeline, refs, numel, code, workgroups, out: name }, meta, inputs) {
  const Ctor = DTYPES[meta.dtype][1];
  if (numel === 0) return { dtype: meta.dtype, shape: meta.shape, data: new Ctor(0) };

  // check inputs before touching the GPU, so a missing input leaves no error scope or buffers behind
  const tensors = refs.map((r) => {
    const t = inputs.get(r);
    if (!t) throw new Error(`node ${node.name}: missing input ${r}`);
    return t;
  });
  const size = numel * Ctor.BYTES_PER_ELEMENT;
  const buffers = [];
  try {
    let read, err;
    device.pushErrorScope('validation');
    try {
      const ins = tensors.map((t) => upload(device, t));
      buffers.push(...ins);
      const out = device.createBuffer({ size: Math.max(4, size), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
      if (inputs.has(name)) device.queue.writeBuffer(out, 0, inputs.get(name).data); // a scratch value an earlier part began
      read = device.createBuffer({ size: Math.max(4, size), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      buffers.push(out, read);
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [...ins, out].map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(...workgroups);
      pass.end();
      enc.copyBufferToBuffer(out, 0, read, 0, size);
      device.queue.submit([enc.finish()]);
    } finally {
      err = await device.popErrorScope(); // always pop, even if a call above threw
    }
    if (err) throw new Error(`node ${node.name} (${node.op}): ${err.message}\n${code}`);

    await read.mapAsync(GPUMapMode.READ);
    const data = new Ctor(read.getMappedRange().slice(0));
    read.unmap();
    return { dtype: meta.dtype, shape: meta.shape, data };
  } finally {
    for (const b of buffers) b.destroy();
  }
}
