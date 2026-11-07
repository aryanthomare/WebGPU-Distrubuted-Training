// GPU access and a single-node runner (used by kernel tests now, by the M5 runtime later).
import { DTYPES } from './encoding.js';
import { KERNELS } from './kernels/index.js';
import { WORKGROUP } from './kernels/wgsl.js';

/** Training is GPU-only: refuse missing or software-fallback adapters. */
export function requireRealAdapter(adapter) {
  if (!adapter) throw new Error('no WebGPU adapter available');
  if (adapter.info?.isFallbackAdapter) throw new Error('only a fallback (software) adapter is available; training needs a real GPU');
  return adapter;
}

let devicePromise;

/** The page's GPU device (browser WebGPU). Tests run in headless Chrome, so this is the same path devices use. */
export function getDevice() {
  devicePromise ??= (async () => {
    if (!globalThis.navigator?.gpu) throw new Error('no WebGPU adapter available (navigator.gpu is missing)');
    const adapter = requireRealAdapter(await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }));
    return adapter.requestDevice();
  })();
  return devicePromise;
}

function upload(device, t) {
  const buf = device.createBuffer({ size: Math.max(4, t.data.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  if (t.data.byteLength) device.queue.writeBuffer(buf, 0, t.data.buffer, t.data.byteOffset, t.data.byteLength);
  return buf;
}

/**
 * Run one graph node on the GPU.
 * @param inputs Map<refName, Tensor>   @param metaOf (refName) => {dtype, shape}
 * @returns Promise<Tensor> with node.out's dtype/shape
 */
export async function runNode(device, node, inputs, metaOf) {
  const gen = KERNELS[node.op];
  if (!gen) throw new Error(`no kernel for ${node.op}`);
  const { code, refs, numel } = gen(node, metaOf);
  const Ctor = DTYPES[node.out.dtype][1];
  if (numel === 0) return { dtype: node.out.dtype, shape: node.out.shape, data: new Ctor(0) };

  device.pushErrorScope('validation');
  const module = device.createShaderModule({ code });
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const ins = refs.map((r) => {
    const t = inputs.get(r);
    if (!t) throw new Error(`node ${node.name}: missing input ${r}`);
    return upload(device, t);
  });
  const size = numel * Ctor.BYTES_PER_ELEMENT;
  const out = device.createBuffer({ size: Math.max(4, size), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const read = device.createBuffer({ size: Math.max(4, size), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [...ins, out].map((buffer, binding) => ({ binding, resource: { buffer } })),
  });
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(Math.ceil(numel / WORKGROUP));
  pass.end();
  enc.copyBufferToBuffer(out, 0, read, 0, size);
  device.queue.submit([enc.finish()]);
  const err = await device.popErrorScope();
  if (err) throw new Error(`node ${node.name} (${node.op}): ${err.message}\n${code}`);

  await read.mapAsync(GPUMapMode.READ);
  const data = new Ctor(read.getMappedRange().slice(0));
  read.unmap();
  for (const b of [...ins, out, read]) b.destroy();
  return { dtype: node.out.dtype, shape: node.out.shape, data };
}
