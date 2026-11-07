// M5 runtime: run a whole training graph on the GPU (spec/ir.md, "Running a graph").
// Compile every node once, keep one persistent GPU buffer per graph value, keep weights on the GPU between chunks.
// No DOM access: M8 runs this in a web worker.
import { uploadChunk } from './data.js';
import { DTYPES } from './encoding.js';
import { compileNode } from './gpu.js';
import { KERNELS } from './kernels/index.js';
import { WORKGROUP } from './kernels/wgsl.js';

const BYTES = 4; // every GPU storage type here (f32, i32, u32) is 4 bytes
const numelOf = (shape) => shape.reduce((a, b) => a * b, 1);

/** Load a graph: refuse unsupported ops (all listed at once), compile every node, allocate buffers. */
export async function loadGraph(device, ir) {
  const missing = ir.ops.filter((op) => !(op in KERNELS));
  if (missing.length) throw new Error(`unsupported ops: ${missing.join(', ')}`);
  return Runtime.create(device, ir);
}

export class Runtime {
  static async create(device, ir) {
    const rt = new Runtime(device, ir);
    await rt.#build();
    return rt;
  }

  constructor(device, ir) {
    this.device = device;
    this.ir = ir;
    this.metas = new Map();
    for (const i of ir.inputs) this.metas.set(i.name, { dtype: i.dtype, shape: i.shape });
    for (const n of ir.nodes) this.metas.set(n.name, n.out);
    this.params = ir.inputs.filter((i) => i.role === 'param');
    this.batchInputs = ir.inputs.filter((i) => i.role === 'batch');
    this.hyperInputs = ir.inputs.filter((i) => i.role === 'hyper');
    const outputOf = Object.fromEntries(ir.outputs.filter((o) => o.role === 'param').map((o) => [o.replaces, o.ref]));
    this.paramOutputs = this.params.map((p) => outputOf[p.name]);
    this.lossRef = ir.outputs.find((o) => o.role === 'loss').ref;
    this.buffers = new Map();
    this.steps = [];
    this.lost = null;
    device.lost.then((info) => { this.lost = info.message || info.reason || 'unknown reason'; });
  }

  #checkAlive() {
    if (this.lost !== null) throw new Error(`GPU device lost (${this.lost}); load the graph again on a new device`);
  }

  /** Run GPU work; if it fails because the device was lost, report that instead of the raw browser error. */
  async #guard(work) {
    this.#checkAlive();
    try {
      return await work();
    } catch (e) {
      await new Promise((r) => setTimeout(r, 0)); // let device.lost settle
      this.#checkAlive();
      throw e;
    }
  }

  async #build() {
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    for (const [name, meta] of this.metas) {
      this.buffers.set(name, this.device.createBuffer({ size: Math.max(BYTES, numelOf(meta.shape) * BYTES), usage }));
    }
    const metaOf = (r) => this.metas.get(r);
    for (const node of this.ir.nodes) {
      const { pipeline, refs, numel } = await compileNode(this.device, node, metaOf);
      if (numel === 0) continue;
      const bindGroup = this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [...refs, node.name].map((r, binding) => ({ binding, resource: { buffer: this.buffers.get(r) } })),
      });
      this.steps.push({ pipeline, bindGroup, workgroups: Math.ceil(numel / WORKGROUP) });
    }
  }

  /** Upload weights (Map<state_dict name, Tensor>) into the param buffers, after checking them against the graph. */
  setWeights(weights) {
    this.#checkAlive();
    const expected = this.params.map((p) => p.state_dict);
    const missing = expected.filter((k) => !weights.has(k));
    if (missing.length) throw new Error(`weights: missing ${missing.join(', ')}`);
    const extra = [...weights.keys()].filter((k) => !expected.includes(k));
    if (extra.length) throw new Error(`weights: unexpected ${extra.join(', ')}`);
    for (const p of this.params) {
      const t = weights.get(p.state_dict);
      if (t.dtype !== p.dtype) throw new Error(`weight ${p.state_dict}: dtype ${t.dtype} does not match the graph (${p.dtype})`);
      if (JSON.stringify(t.shape) !== JSON.stringify(p.shape)) {
        throw new Error(`weight ${p.state_dict}: shape ${JSON.stringify(t.shape)} does not match the graph ${JSON.stringify(p.shape)}`);
      }
    }
    for (const p of this.params) {
      const t = weights.get(p.state_dict);
      this.device.queue.writeBuffer(this.buffers.get(p.name), 0, t.data.buffer, t.data.byteOffset, t.data.byteLength);
    }
  }

  #writeHyper(hyper) {
    for (const h of this.hyperInputs) {
      if (!(h.hyper_name in hyper)) throw new Error(`hyper: missing ${h.hyper_name}`);
      const data = DTYPES[h.dtype][1].of(hyper[h.hyper_name]);
      this.device.queue.writeBuffer(this.buffers.get(h.name), 0, data.buffer, data.byteOffset, data.byteLength);
    }
  }

  /** Encode one training step: all nodes, then save the loss and feed the new params back. */
  #encodeStep(enc, i, lossesBuf) {
    const pass = enc.beginComputePass();
    for (const s of this.steps) {
      pass.setPipeline(s.pipeline);
      pass.setBindGroup(0, s.bindGroup);
      pass.dispatchWorkgroups(s.workgroups);
    }
    pass.end();
    enc.copyBufferToBuffer(this.buffers.get(this.lossRef), 0, lossesBuf, i * BYTES, BYTES);
    this.params.forEach((p, k) => {
      enc.copyBufferToBuffer(this.buffers.get(this.paramOutputs[k]), 0, this.buffers.get(p.name), 0, numelOf(p.shape) * BYTES);
    });
  }

  /**
   * Train on one chunk (Map<batch name, Tensor>, rows a positive multiple of batch_size): one step per B rows,
   * each step continuing from the previous one's weights. All steps go in one submit; weights stay on the GPU.
   */
  runChunk(chunk, hyper) {
    return this.#guard(() => this.#runChunk(chunk, hyper));
  }

  async #runChunk(chunk, hyper) {
    const up = uploadChunk(this.device, this.ir, chunk); // validates the chunk before any GPU work
    const b = this.ir.batch_size;
    const steps = up.rows / b;
    const lossesBuf = this.device.createBuffer({ size: steps * BYTES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    try {
      this.#writeHyper(hyper);
      const enc = this.device.createCommandEncoder();
      for (let i = 0; i < steps; i++) {
        for (const inp of this.batchInputs) {
          const size = up.rowBytes.get(inp.batch_name) * b;
          enc.copyBufferToBuffer(up.buffers.get(inp.batch_name), i * size, this.buffers.get(inp.name), 0, size);
        }
        this.#encodeStep(enc, i, lossesBuf);
      }
      const t0 = performance.now();
      this.device.queue.submit([enc.finish()]);
      await lossesBuf.mapAsync(GPUMapMode.READ);
      const gpuMs = performance.now() - t0; // submit -> results back: the device-side GPU time M11 logs
      const losses = Array.from(new Float32Array(lossesBuf.getMappedRange().slice(0)));
      lossesBuf.unmap();
      return { losses, steps, gpuMs };
    } finally {
      lossesBuf.destroy();
      for (const buf of up.buffers.values()) buf.destroy();
    }
  }

  /** Read the current weights back: one staging buffer, one map. Returns Map<state_dict name, Tensor> in graph order. */
  readWeights() {
    return this.#guard(() => this.#readWeights());
  }

  async #readWeights() {
    const sizes = this.params.map((p) => numelOf(p.shape) * BYTES);
    const offsets = sizes.map((_, k) => sizes.slice(0, k).reduce((a, b) => a + b, 0));
    const total = sizes.reduce((a, b) => a + b, 0);
    const staging = this.device.createBuffer({ size: Math.max(BYTES, total), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    try {
      const enc = this.device.createCommandEncoder();
      this.params.forEach((p, k) => enc.copyBufferToBuffer(this.buffers.get(p.name), 0, staging, offsets[k], sizes[k]));
      this.device.queue.submit([enc.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const all = staging.getMappedRange().slice(0);
      staging.unmap();
      return new Map(this.params.map((p, k) => [p.state_dict, {
        dtype: p.dtype, shape: p.shape, data: new (DTYPES[p.dtype][1])(all, offsets[k], numelOf(p.shape)),
      }]));
    } finally {
      staging.destroy();
    }
  }

  destroy() {
    for (const b of this.buffers.values()) b.destroy();
    this.buffers.clear();
  }
}
