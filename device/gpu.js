// GPU access and a single-node runner (used by kernel tests now, by the M5 runtime later).
import { DTYPES } from './encoding.js';
import { KERNELS } from './kernels/index.js';
import { WORKGROUP } from './kernels/wgsl.js';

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
    const device = await adapter.requestDevice();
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
 * Run one graph node on the GPU.
 * @param inputs Map<refName, Tensor>   @param metaOf (refName) => {dtype, shape}
 * @returns Promise<Tensor> with node.out's dtype/shape
 */
/**
 * Generate and compile one node's kernel. Shapes are baked in, so the pipeline is reusable for every step.
 * @returns Promise<{ pipeline: GPUComputePipeline|null, refs: string[], numel: number, code: string }> (pipeline null when numel is 0)
 */
export async function compileNode(device, node, metaOf) {
  const gen = KERNELS[node.op];
  if (!gen) throw new Error(`no kernel for ${node.op}`);
  const { code, refs, numel } = gen(node, metaOf);
  if (numel === 0) return { pipeline: null, refs, numel, code };
  let pipeline, err;
  device.pushErrorScope('validation');
  try {
    const module = device.createShaderModule({ code });
    pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  } finally {
    err = await device.popErrorScope(); // always pop, even if a call above threw
  }
  if (err) throw new Error(`node ${node.name} (${node.op}): ${err.message}\n${code}`);
  return { pipeline, refs, numel, code };
}

export async function runNode(device, node, inputs, metaOf) {
  const { pipeline, refs, numel, code } = await compileNode(device, node, metaOf);
  const Ctor = DTYPES[node.out.dtype][1];
  if (numel === 0) return { dtype: node.out.dtype, shape: node.out.shape, data: new Ctor(0) };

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
      const out = device.createBuffer({ size: Math.max(4, size), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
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
      pass.dispatchWorkgroups(Math.ceil(numel / WORKGROUP));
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
    return { dtype: node.out.dtype, shape: node.out.shape, data };
  } finally {
    for (const b of buffers) b.destroy();
  }
}
