// M5 runtime: run a whole training graph on the GPU (spec/ir.md, "Running a graph").
// Compile every node once, plan GPU buffers so values that are never needed together share one (plan.js), keep
// weights on the GPU between chunks.
// No DOM access: M8 runs this in a web worker.
import { uploadChunk } from './data.js';
import { describeMatmul, MATMUL_OPS, MATMUL_SETTINGS, matmulFlops, MIN_FLOPS, pickMatmul, timeKernels } from './autotune.js';
import { DTYPES } from './encoding.js';
import { compileNode, generateNode } from './gpu.js';
import { KERNELS } from './kernels/index.js';
import { lower } from './lower.js';
import { checkSizes, planBuffers } from './plan.js';

const BYTES = 4; // every GPU storage type here (f32, i32, u32) is 4 bytes
// Steps per submit: keeps each command buffer short, well under the OS GPU watchdog (~2 s on Windows).
const STEPS_PER_SUBMIT = 64;
/** Steps per command buffer: fewer for big graphs, so one submit stays short (about 8,192 kernels at most). */
export const stepsPerSubmit = (kernelsPerStep) => Math.min(STEPS_PER_SUBMIT, Math.max(1, Math.floor(8192 / kernelsPerStep)));
const numelOf = (shape) => shape.reduce((a, b) => a * b, 1);

/**
 * Load a graph: check format/version, refuse unsupported ops (all listed at once), compile every node, allocate buffers.
 * `options`: lower.js's (`{ fuse: false }` runs one kernel per element-wise node, for debugging), and `matmul`:
 * 'auto' (the default: time both matmul kernels per shape on this device and keep the faster, autotune.js), or
 * 'tiled' / 'reg8' to use one everywhere (repeatable results, debugging); `matmulMinFlops`: auto times only shapes
 * with at least this many FLOPs (default MIN_FLOPS), the others use tiled.
 */
export async function loadGraph(device, ir, options = {}) {
  if (ir.format !== 'wgdt-ir') throw new Error(`graph format ${JSON.stringify(ir.format)} is not "wgdt-ir"`);
  if (ir.version !== 2 && ir.version !== 3) {
    throw new Error(`graph version ${ir.version} is not supported (this runtime reads versions 2 and 3)`);
  }
  const missing = ir.ops.filter((op) => !(op in KERNELS));
  if (missing.length) throw new Error(`unsupported ops: ${missing.join(', ')}`);
  const { matmul = 'auto' } = options;
  if (!MATMUL_SETTINGS.includes(matmul)) throw new Error(`matmul must be ${MATMUL_SETTINGS.map((m) => `"${m}"`).join(', ')}, not ${JSON.stringify(matmul)}`);
  return Runtime.create(device, ir, options);
}

export class Runtime {
  static async create(device, ir, options = {}) {
    const rt = new Runtime(device, ir, options);
    await rt.#build();
    return rt;
  }

  constructor(device, ir, options = {}) {
    this.device = device;
    this.ir = ir;
    this.nodes = lower(ir, options); // what actually runs (lower.js)
    this.matmul = options.matmul ?? 'auto';
    this.matmulMinFlops = options.matmulMinFlops ?? MIN_FLOPS;
    // auto: one entry per distinct matmul shape, { shape, kernel, ms: { tiled, reg8 } (null: not timed), kernels }
    this.matmulChoices = [];
    this.metas = new Map();
    for (const i of ir.inputs) this.metas.set(i.name, { dtype: i.dtype, shape: i.shape });
    for (const n of ir.nodes) {
      if (n.outs) for (const o of n.outs) { if (o) this.metas.set(o.name, { dtype: o.dtype, shape: o.shape }); }
      else this.metas.set(n.name, n.out);
    }
    this.params = ir.inputs.filter((i) => i.role === 'param');
    this.batchInputs = ir.inputs.filter((i) => i.role === 'batch');
    this.hyperInputs = ir.inputs.filter((i) => i.role === 'hyper');
    this.consts = ir.inputs.filter((i) => i.role === 'const'); // model buffers: set with the weights, never trained
    this.stateInputs = ir.inputs.filter((i) => i.role === 'state'); // optimizer state: zeros whenever weights are set
    const outputOf = Object.fromEntries(ir.outputs.filter((o) => o.role === 'param' || o.role === 'state').map((o) => [o.replaces, o.ref]));
    this.paramOutputs = this.params.map((p) => outputOf[p.name]);
    this.stateOutputs = this.stateInputs.map((s) => outputOf[s.name]);
    const stateNames = new Set(this.stateInputs.map((s) => s.name));
    this.stateInputs.forEach((s, k) => {
      const ref = this.stateOutputs[k];
      if (ref !== s.name && stateNames.has(ref)) throw new Error(`state output for ${s.state_name} refers to another state input (${ref}); not supported`);
    });
    // in-order copy-back would read a param another copy already overwrote
    const paramNames = new Set(this.params.map((p) => p.name));
    this.params.forEach((p, k) => {
      const ref = this.paramOutputs[k];
      if (ref !== p.name && paramNames.has(ref)) throw new Error(`param output for ${p.state_dict} refers to another param input (${ref}); not supported`);
    });
    this.lossRef = ir.outputs.find((o) => o.role === 'loss').ref;
    this.buffers = new Map();
    this.steps = [];
    this.lost = null;
    device.lost.then((info) => { this.lost = info.message || info.reason || 'unknown reason'; });
  }

  #checkAlive() {
    if (this.lost !== null) throw new Error(`GPU device lost (${this.lost}); load the graph again on a new device`);
  }

  /**
   * Run synchronous GPU-encoding work inside validation + out-of-memory error scopes and throw if either caught an
   * error. Without this, an invalid submit is silently skipped and the run looks like it succeeded (zero losses).
   */
  async #scoped(work) {
    this.device.pushErrorScope('out-of-memory');
    this.device.pushErrorScope('validation');
    let result, thrown;
    try { result = work(); } catch (e) { thrown = e; }
    const validation = await this.device.popErrorScope();
    const oom = await this.device.popErrorScope();
    if (thrown) throw thrown;
    if (validation) throw new Error(`GPU validation error: ${validation.message}`);
    if (oom) throw new Error(`GPU out-of-memory error: ${oom.message}`);
    return result;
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
    checkSizes(this.metas, this.device.limits);
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const metaOf = (r) => this.metas.get(r);
    const bytesOf = (name) => Math.max(BYTES, numelOf(metaOf(name).shape) * BYTES);
    const create = (size) => { this.plannedBytes += size; return this.device.createBuffer({ size, usage }); };
    // inputs, graph outputs and empty values keep a buffer of their own; every other value takes a planned slot,
    // except free views (lower.js), which run no kernel and use their source's buffer
    const viewOf = new Map(this.nodes.filter((n) => n.view).map((n) => [n.name, n.args[0].ref]));
    const parts = this.nodes.filter((n) => !n.view).flatMap((node) => generateNode(node, metaOf));
    const pinned = new Set([...this.ir.inputs.map((i) => i.name), ...this.ir.outputs.map((o) => o.ref),
      ...parts.filter((p) => p.numel === 0).map((p) => p.out)]);
    const plan = planBuffers(parts.filter((p) => p.numel > 0), bytesOf, pinned, viewOf);
    this.plannedBytes = 0; // GPU memory actually allocated; valueBytes is what one buffer per value would take
    this.valueBytes = [...pinned, ...plan.slotOf.keys()].reduce((a, name) => a + bytesOf(name), 0);
    const slots = plan.slotBytes.map(create);
    for (const name of pinned) this.buffers.set(name, create(bytesOf(name)));
    for (const [name, slot] of plan.slotOf) this.buffers.set(name, slots[slot]);
    for (const [view, source] of viewOf) this.buffers.set(view, this.buffers.get(source)); // in order: chains resolve
    const chosen = new Map(); // auto: a matmul's tiled code (its shape, exactly) -> its matmulChoices entry
    for (let node of this.nodes) {
      if (node.view) continue;
      if (MATMUL_OPS.has(node.op) && this.matmul !== 'tiled') {
        node = { ...node, matmul: this.matmul === 'auto' ? await this.#pickMatmul(node, metaOf, chosen) : this.matmul };
      }
      for (const { pipeline, refs, numel, out, workgroups } of await compileNode(this.device, node, metaOf)) {
        if (numel === 0) continue;
        this.steps.push({ pipeline, bindGroup: this.#bindGroup(pipeline, refs, out), workgroups, label: out, op: node.op });
      }
    }
  }

  #bindGroup(pipeline, refs, out) {
    return this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [...refs, out].map((r, binding) => ({ binding, resource: { buffer: this.buffers.get(r) } })),
    });
  }

  /**
   * The faster matmul kernel for this node's shape on this device, timed once per shape on the graph's own buffers
   * (still zeros: nothing has run, and speed doesn't depend on the values). reg8 failing to compile means tiled.
   */
  async #pickMatmul(node, metaOf, chosen) {
    const [{ code, refs, numel, out, workgroups }] = generateNode(node, metaOf);
    if (numel === 0) return 'tiled'; // nothing runs
    let entry = chosen.get(code);
    if (!entry && matmulFlops(node, metaOf) < this.matmulMinFlops) {
      entry = { shape: describeMatmul(node, metaOf), kernel: 'tiled', ms: null, kernels: 0 };
      chosen.set(code, entry);
      this.matmulChoices.push(entry);
    }
    if (!entry) {
      const kernels = {};
      for (const kernel of ['tiled', 'reg8']) {
        try {
          const [{ pipeline }] = await compileNode(this.device, { ...node, matmul: kernel }, metaOf);
          kernels[kernel] = { pipeline, bindGroup: this.#bindGroup(pipeline, refs, out), workgroups };
        } catch (e) {
          if (kernel === 'tiled') throw e;
        }
      }
      this.device.pushErrorScope('validation'); // an invalid submit is skipped and would look instant
      let timed;
      try { timed = await timeKernels(this.device, kernels); } finally {
        const err = await this.device.popErrorScope();
        if (err) throw new Error(`timing matmul kernels for ${node.name}: ${err.message}`);
      }
      const ms = { reg8: null, ...timed };
      entry = { shape: describeMatmul(node, metaOf), kernel: pickMatmul(ms), ms, kernels: 0 };
      chosen.set(code, entry);
      this.matmulChoices.push(entry);
    }
    entry.kernels++;
    return entry.kernel;
  }

  /**
   * Upload weights (Map<state_dict name, Tensor>: the params, plus the graph's constants) after checking them
   * against the graph, and reset the optimizer state to zeros (spec/ir.md: state starts at zero when weights are set).
   */
  setWeights(weights) {
    this.#checkAlive();
    const loaded = [...this.params, ...this.consts];
    const expected = loaded.map((p) => p.state_dict);
    const missing = expected.filter((k) => !weights.has(k));
    if (missing.length) throw new Error(`weights: missing ${missing.join(', ')}`);
    const extra = [...weights.keys()].filter((k) => !expected.includes(k));
    if (extra.length) throw new Error(`weights: unexpected ${extra.join(', ')}`);
    for (const p of loaded) {
      const t = weights.get(p.state_dict);
      if (t.dtype !== p.dtype) throw new Error(`weight ${p.state_dict}: dtype ${t.dtype} does not match the graph (${p.dtype})`);
      if (JSON.stringify(t.shape) !== JSON.stringify(p.shape)) {
        throw new Error(`weight ${p.state_dict}: shape ${JSON.stringify(t.shape)} does not match the graph ${JSON.stringify(p.shape)}`);
      }
    }
    if (this.stateInputs.length) {
      const enc = this.device.createCommandEncoder();
      for (const s of this.stateInputs) enc.clearBuffer(this.buffers.get(s.name));
      this.device.queue.submit([enc.finish()]);
    }
    for (const p of loaded) {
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

  /** Encode one training step: all nodes, then save the loss and feed the new params and state back. */
  #encodeStep(enc, i, lossesBuf) {
    const pass = enc.beginComputePass();
    for (const s of this.steps) {
      pass.setPipeline(s.pipeline);
      pass.setBindGroup(0, s.bindGroup);
      pass.dispatchWorkgroups(...s.workgroups);
    }
    pass.end();
    enc.copyBufferToBuffer(this.buffers.get(this.lossRef), 0, lossesBuf, i * BYTES, BYTES);
    this.params.forEach((p, k) => {
      if (this.paramOutputs[k] === p.name) return; // param passed through unchanged (frozen): nothing to copy
      enc.copyBufferToBuffer(this.buffers.get(this.paramOutputs[k]), 0, this.buffers.get(p.name), 0, numelOf(p.shape) * BYTES);
    });
    this.stateInputs.forEach((s, k) => {
      if (this.stateOutputs[k] === s.name || numelOf(s.shape) === 0) return;
      enc.copyBufferToBuffer(this.buffers.get(this.stateOutputs[k]), 0, this.buffers.get(s.name), 0, numelOf(s.shape) * BYTES);
    });
  }

  /**
   * Train on one chunk (Map<batch name, Tensor>, rows a positive multiple of batch_size): one step per B rows,
   * each step continuing from the previous one's weights. Steps are submitted in groups of STEPS_PER_SUBMIT and
   * losses are read back once; weights stay on the GPU. Any GPU validation/out-of-memory error is thrown.
   */
  runChunk(chunk, hyper) {
    return this.#guard(() => this.#runChunk(chunk, hyper));
  }

  async #runChunk(chunk, hyper) {
    const b = this.ir.batch_size;
    let up, lossesBuf, steps, t0;
    try {
      await this.#scoped(() => {
        up = uploadChunk(this.device, this.ir, chunk); // validates the chunk before creating any buffer
        steps = up.rows / b;
        lossesBuf = this.device.createBuffer({ size: steps * BYTES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        this.#writeHyper(hyper);
        t0 = performance.now();
        const group = stepsPerSubmit(this.steps.length);
        for (let start = 0; start < steps; start += group) {
          const enc = this.device.createCommandEncoder();
          for (let i = start; i < Math.min(start + group, steps); i++) {
            for (const inp of this.batchInputs) {
              const size = up.rowBytes.get(inp.batch_name) * b;
              enc.copyBufferToBuffer(up.buffers.get(inp.batch_name), i * size, this.buffers.get(inp.name), 0, size);
            }
            this.#encodeStep(enc, i, lossesBuf);
          }
          this.device.queue.submit([enc.finish()]);
        }
      });
      await lossesBuf.mapAsync(GPUMapMode.READ);
      const gpuMs = performance.now() - t0; // first submit -> results back: the device-side GPU time M11 logs
      const losses = Array.from(new Float32Array(lossesBuf.getMappedRange().slice(0)));
      lossesBuf.unmap();
      return { losses, steps, gpuMs };
    } finally {
      lossesBuf?.destroy();
      if (up) for (const buf of up.buffers.values()) buf.destroy();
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
      await this.#scoped(() => {
        const enc = this.device.createCommandEncoder();
        this.params.forEach((p, k) => enc.copyBufferToBuffer(this.buffers.get(p.name), 0, staging, offsets[k], sizes[k]));
        this.device.queue.submit([enc.finish()]);
      });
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
