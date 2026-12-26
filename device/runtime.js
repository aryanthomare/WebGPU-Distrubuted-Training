// M5 runtime: run a whole training graph on the GPU (spec/ir.md, "Running a graph").
// Compile every node once, plan GPU buffers so values that are never needed together share one (plan.js), keep
// weights on the GPU between chunks.
// No DOM access: M8 runs this in a web worker.
import { uploadChunk } from './data.js';
import { MATMUL_OPS, MATMUL_SETTINGS, matmulKey, median, pickMatmul, timePairs } from './autotune.js';
import { DTYPES, float16Bits, float16Values } from './encoding.js';
import { compileNode, generateNode } from './gpu.js';
import { KERNELS } from './kernels/index.js';
import { lower } from './lower.js';
import { checkSizes, planBuffers } from './plan.js';
import { decodeF16, encodeChanges } from './transfer.js';

const BYTES = 4; // every GPU storage type here (f32, i32, u32) is 4 bytes
// Steps per submit: keeps each command buffer short, well under the OS GPU watchdog (~2 s on Windows).
const STEPS_PER_SUBMIT = 64;
/** Steps per command buffer: fewer for big graphs, so one submit stays short (about 8,192 kernels at most). */
export const stepsPerSubmit = (kernelsPerStep) => Math.min(STEPS_PER_SUBMIT, Math.max(1, Math.floor(8192 / kernelsPerStep)));
const numelOf = (shape) => shape.reduce((a, b) => a * b, 1);

/**
 * Load a graph: check format/version, refuse unsupported ops (all listed at once), compile every node, allocate buffers.
 * `options`: lower.js's (`{ fuse: false }` runs one kernel per element-wise node, for debugging; `{ splitK: false }`
 * runs every matmul whole, or `splitK: { minK, minChunk, targetTiles, maxSplit }` sets split-K's thresholds), and `matmul`:
 * 'auto' (the default: time whole steps with each matmul kernel on this device and keep the faster, autotune.js),
 * or 'tiled' / 'reg8' to use one everywhere (repeatable results, debugging); with 'auto', `matmulCache`
 * ({ get(key), set(key, { kernel }) }, async; the device agent's is IndexedDB) remembers the choice per graph and
 * GPU, so a later load skips the timing (autotune.js `matmulKey`).
 */
export async function loadGraph(device, ir, options = {}) {
  if (ir.format !== 'wgdt-ir') throw new Error(`graph format ${JSON.stringify(ir.format)} is not "wgdt-ir"`);
  if (![2, 3, 4].includes(ir.version)) { // 4: dropout (int32 hyper and state inputs, spec/ir.md)
    throw new Error(`graph version ${ir.version} is not supported (this runtime reads versions 2, 3 and 4)`);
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
    this.matmulCache = options.matmulCache ?? null;
    this.metas = new Map();
    for (const i of ir.inputs) this.metas.set(i.name, { dtype: i.dtype, shape: i.shape });
    for (const n of ir.nodes) {
      if (n.outs) for (const o of n.outs) { if (o) this.metas.set(o.name, { dtype: o.dtype, shape: o.shape }); }
      else this.metas.set(n.name, n.out);
    }
    for (const n of this.nodes) if (!n.outs && !this.metas.has(n.name)) this.metas.set(n.name, n.out); // made by lower.js (split-K)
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
    this.start = null; // param name -> the params as last set (float16 runs: what readChanges subtracts), once needed
    this.weightsSet = Promise.resolve(); // the latest setWeights' GPU work: rejected if it failed (runChunk rethrows)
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
  async #scoped(work, { OutOfMemory = Error, what = '' } = {}) {
    this.device.pushErrorScope('out-of-memory');
    this.device.pushErrorScope('validation');
    let result, thrown;
    try { result = work(); } catch (e) { thrown = e; }
    const validation = await this.device.popErrorScope();
    const oom = await this.device.popErrorScope();
    if (thrown) throw thrown;
    if (validation) throw new Error(`GPU validation error${what}: ${validation.message}`);
    if (oom) throw new OutOfMemory(`GPU out-of-memory error${what}: ${oom.message}`);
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
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const metaOf = (r) => this.metas.get(r);
    const bytesOf = (name) => Math.max(BYTES, numelOf(metaOf(name).shape) * BYTES);
    const create = (size) => { this.plannedBytes += size; return this.device.createBuffer({ size, usage }); };
    // inputs, graph outputs and empty values keep a buffer of their own; every other value takes a planned slot,
    // except free views (lower.js), which run no kernel and use their source's buffer
    const viewOf = new Map(this.nodes.filter((n) => n.view).map((n) => [n.name, n.args[0].ref]));
    const parts = this.nodes.filter((n) => !n.view).flatMap((node) => generateNode(node, metaOf));
    for (const p of parts) if (p.scratch) this.metas.set(p.out, p.scratch);
    checkSizes(this.metas, this.device.limits);
    const pinned = new Set([...this.ir.inputs.map((i) => i.name), ...this.ir.outputs.map((o) => o.ref),
      ...parts.filter((p) => p.numel === 0).map((p) => p.out)]);
    const plan = planBuffers(parts.filter((p) => p.numel > 0), bytesOf, pinned, viewOf);
    this.plannedBytes = 0; // GPU memory actually allocated; valueBytes is what one buffer per value would take
    this.valueBytes = [...pinned, ...plan.slotOf.keys()].reduce((a, name) => a + bytesOf(name), 0);
    const slots = plan.slotBytes.map(create);
    for (const name of pinned) this.buffers.set(name, create(bytesOf(name)));
    for (const [name, slot] of plan.slotOf) this.buffers.set(name, slots[slot]);
    for (const [view, source] of viewOf) this.buffers.set(view, this.buffers.get(source)); // in order: chains resolve
    // a remembered choice (matmulCache) runs as if forced: no timing, no second compile
    let kernel = this.matmul, key = null, remembered = null;
    const matmulNodes = this.nodes.filter((n) => !n.view && MATMUL_OPS.has(n.op));
    if (kernel === 'auto' && this.matmulCache && matmulNodes.length) {
      const codeOf = (n, k) => {
        try { return generateNode({ ...n, matmul: k }, metaOf).map((p) => p.code); } catch { return ['(none)']; }
      };
      const codes = matmulNodes.flatMap((n) => [...codeOf(n, 'tiled'), ...codeOf(n, 'reg8')]);
      key = await matmulKey(this.device.adapterInfo ?? {}, codes);
      try { remembered = (await this.matmulCache.get(key))?.kernel ?? null; } catch { remembered = null; }
      if (remembered) kernel = remembered;
    }
    // auto: matmuls compiled with both kernels, as two step lists sharing every other step, then timed as whole steps
    const auto = kernel === 'auto';
    let alt = auto ? [] : null; // the steps with reg8 matmuls; null once reg8 fails to compile here
    let matmuls = 0;
    for (const node of this.nodes) {
      if (node.view) continue;
      const isMatmul = MATMUL_OPS.has(node.op);
      matmuls += isMatmul;
      let steps;
      try {
        steps = await this.#compileSteps(isMatmul ? { ...node, matmul: auto ? 'tiled' : kernel } : node, metaOf);
      } catch (e) { // a remembered kernel that no longer builds (a driver update): fail loudly, and time it next load
        if (remembered && isMatmul) { try { await this.matmulCache.set(key, null); } catch { /* storage gone */ } }
        throw e;
      }
      this.steps.push(...steps);
      if (alt && !isMatmul) alt.push(...steps);
      else if (alt) {
        try { alt.push(...await this.#compileSteps({ ...node, matmul: 'reg8' }, metaOf)); } catch { alt = null; }
      }
    }
    // auto: { kernel, ms: { tiled, reg8 } (median ms per step), pairs (how many timed), remembered: false }, ms null
    // when reg8 didn't compile; a remembered choice: { kernel, ms: null, remembered: true }
    this.matmulChoice = remembered ? { kernel: remembered, ms: null, remembered: true } : null;
    if (auto && matmuls) {
      const choice = alt ? await this.#chooseSteps(alt) : { kernel: 'tiled', ms: null };
      this.matmulChoice = { ...choice, remembered: false };
      if (key) { try { await this.matmulCache.set(key, { kernel: choice.kernel }); } catch { /* not remembered: timed again next load */ } }
    }
  }

  async #compileSteps(node, metaOf) {
    const steps = [];
    for (const { pipeline, refs, numel, out, workgroups } of await compileNode(this.device, node, metaOf)) {
      if (numel === 0) continue;
      const bindGroup = this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [...refs, out].map((r, binding) => ({ binding, resource: { buffer: this.buffers.get(r) } })),
      });
      steps.push({ pipeline, bindGroup, workgroups, label: out, op: node.op });
    }
    return steps;
  }

  /**
   * Time whole steps (their kernels) with tiled and with reg8 matmuls, in pairs, and keep the faster list (autotune.js). Weights
   * aren't set yet: the kernels run on zeros (speed doesn't depend on the values) and write only computed values,
   * never a param or state input, and setWeights sets those afterwards anyway.
   */
  async #chooseSteps(alt) {
    const encode = (steps) => (pass) => Runtime.#dispatch(pass, steps);
    this.device.pushErrorScope('validation'); // an invalid submit is skipped and would look instant
    let pairs;
    try {
      pairs = await timePairs(this.device, { tiled: encode(this.steps), reg8: encode(alt) }, stepsPerSubmit(this.steps.length));
    } finally {
      const err = await this.device.popErrorScope();
      if (err) throw new Error(`timing the matmul kernels: ${err.message}`);
    }
    const kernel = pickMatmul(pairs);
    if (kernel === 'reg8') this.steps = alt;
    return { kernel, ms: { tiled: median(pairs.map((p) => p.tiled)), reg8: median(pairs.map((p) => p.reg8)) }, pairs: pairs.length };
  }

  static #dispatch(pass, steps) {
    for (const s of steps) {
      pass.setPipeline(s.pipeline);
      pass.setBindGroup(0, s.bindGroup);
      pass.dispatchWorkgroups(...s.workgroups);
    }
  }

  /**
   * Upload weights (Map<state_dict name, Tensor>: the params, plus the graph's constants) after checking them
   * against the graph, and reset the optimizer state to zeros (spec/ir.md: state starts at zero when weights are set).
   * Float16 tensors (`wire: 'float16'`, a float16 run's download) are decoded to float32 on the GPU. From the first
   * set with a float16 tensor on, every set's params are also copied to `start` buffers (allocated once, for the life
   * of the runtime), so readChanges can give trained - start; float32 runs allocate nothing extra.
   * A set that does not match the graph throws at once. The GPU work runs in error scopes: the returned promise
   * rejects with a RangeError if the GPU ran out of memory (the agent's out-of-memory retry, spec/protocol.md), else
   * with a validation error; a start allocation that failed is undone. Until a later set succeeds, runChunk,
   * readWeights and readChanges throw the same error, so nothing trains on weights that were not all set.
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
      if (t.wire === 'float16' && t.scaleExp) throw new Error(`weight ${p.state_dict}: float16 weights carry no scale (scale_exp ${t.scaleExp})`);
    }
    let made = null; // start buffers this call allocates (undone if the set fails)
    const set = this.#scoped(() => {
      if (this.stateInputs.length) {
        const enc = this.device.createCommandEncoder();
        for (const s of this.stateInputs) enc.clearBuffer(this.buffers.get(s.name));
        this.device.queue.submit([enc.finish()]);
      }
      let half = false;
      for (const p of loaded) {
        const t = weights.get(p.state_dict);
        if (t.wire === 'float16') { half = true; this.#decodeInto(p, t.data, t.shuffle === 2); continue; }
        this.device.queue.writeBuffer(this.buffers.get(p.name), 0, t.data.buffer, t.data.byteOffset, t.data.byteLength);
      }
      if (half && !this.start) {
        made = new Map(this.params.map((p) => {
          const size = Math.max(BYTES, numelOf(p.shape) * BYTES);
          return [p.name, this.device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST })];
        }));
        this.start = made;
      }
      if (this.start) {
        const enc = this.device.createCommandEncoder();
        for (const p of this.params) {
          const size = numelOf(p.shape) * BYTES;
          if (size) enc.copyBufferToBuffer(this.buffers.get(p.name), 0, this.start.get(p.name), 0, size);
        }
        this.device.queue.submit([enc.finish()]);
      }
    }, { OutOfMemory: RangeError, what: ' (setting weights)' });
    this.weightsSet = set.then(() => {
      for (const b of made?.values() ?? []) this.plannedBytes += b.size;
    }, (e) => {
      if (made) { for (const b of made.values()) b.destroy(); if (this.start === made) this.start = null; }
      throw e;
    });
    this.weightsSet.catch(() => {}); // handled by whoever awaits it, or by the next runChunk
    return this.weightsSet;
  }

  /** Upload float16 bits (two per word; `planes`: 2 byte planes, as received) and decode them into a param or const
   * buffer (transfer.js). */
  #decodeInto(p, bits, planes = false) {
    const n = bits.length, size = Math.ceil(n / 2) * BYTES;
    if (!n) return;
    let words = bits; // encoding.js decodes into whole words; anything else is copied into some
    if (bits.byteOffset % BYTES || bits.buffer.byteLength < bits.byteOffset + size) { words = new Uint16Array(size / 2); words.set(bits); }
    const src = this.device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(src, 0, words.buffer, words.byteOffset, size);
    decodeF16(this.device, src, this.buffers.get(p.name), n, { planes });
    src.destroy(); // freed once the decode has run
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
    Runtime.#dispatch(pass, this.steps);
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
    await this.weightsSet;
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

  /** The params named (state_dict names; all of them when `names` is missing), in graph order. */
  #named(names) {
    if (!names) return this.params;
    const want = new Set(names);
    return this.params.filter((p) => want.has(p.state_dict));
  }

  /**
   * Read the current weights back: one staging buffer, one map. Returns Map<state_dict name, Tensor> in graph order;
   * `names` (streaming, protocol 6): only those params.
   */
  readWeights(names) {
    return this.#guard(() => this.#readWeights(names));
  }

  async #readWeights(names) {
    await this.weightsSet;
    const params = this.#named(names);
    const sizes = params.map((p) => numelOf(p.shape) * BYTES);
    const offsets = sizes.map((_, k) => sizes.slice(0, k).reduce((a, b) => a + b, 0));
    const total = sizes.reduce((a, b) => a + b, 0);
    const staging = this.device.createBuffer({ size: Math.max(BYTES, total), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    try {
      await this.#scoped(() => {
        const enc = this.device.createCommandEncoder();
        params.forEach((p, k) => enc.copyBufferToBuffer(this.buffers.get(p.name), 0, staging, offsets[k], sizes[k]));
        this.device.queue.submit([enc.finish()]);
      });
      await staging.mapAsync(GPUMapMode.READ);
      const all = staging.getMappedRange().slice(0);
      staging.unmap();
      return new Map(params.map((p, k) => [p.state_dict, {
        dtype: p.dtype, shape: p.shape, data: new (DTYPES[p.dtype][1])(all, offsets[k], numelOf(p.shape)),
      }]));
    } finally {
      staging.destroy();
    }
  }

  /**
   * The change since the params were last set, as float16 (a float16 run's upload, spec/protocol.md version 4):
   * Map<state_dict name, { dtype, wire: 'float16', shape, data: Uint16Array of 2 byte planes, scaleExp, shuffle: 2 }>
   * in graph order, one readback. A non-finite change throws with code 'non_finite' (transfer.js encodeChanges).
   */
  readChanges(names) {
    return this.#guard(() => this.#readChanges(names));
  }

  async #readChanges(names) {
    await this.weightsSet;
    if (!this.start) throw new Error('readChanges: no start weights (set float16 weights first)');
    const params = this.#named(names);
    const changes = await encodeChanges(this.device, params.map((p) => ({
      name: p.state_dict, trained: this.buffers.get(p.name), start: this.start.get(p.name), n: numelOf(p.shape),
    })));
    return new Map(params.map((p) => [p.state_dict, { dtype: p.dtype, wire: 'float16', shape: p.shape, ...changes.get(p.state_dict) }]));
  }

  /**
   * Streaming (protocol 6, `merge`): set each named param to alpha * own + (1 - alpha) * merged, where `tensors` is
   * Map<state_dict name, Tensor> (float32, or wire float16 with or without planes). With start buffers (float16 runs)
   * the merged values become the param's start, so readChanges is relative to them. Optimizer state is not touched.
   * Every tensor is checked against the graph before anything is written.
   */
  merge(tensors, alpha) {
    return this.#guard(() => this.#merge(tensors, alpha));
  }

  async #merge(tensors, alpha) {
    await this.weightsSet;
    const byName = new Map(this.params.map((p) => [p.state_dict, p]));
    for (const [k, t] of tensors) {
      const p = byName.get(k);
      if (!p) throw new Error(`merge: ${k} is not a param of the graph`);
      if (JSON.stringify(t.shape) !== JSON.stringify(p.shape)) {
        throw new Error(`merge: ${k} has shape ${JSON.stringify(t.shape)}, the graph ${JSON.stringify(p.shape)}`);
      }
    }
    // shortcut: blends on the CPU (one readback and one write of the group, ~21 MB a round for nanogpt-char); a GPU
    // kernel if merges show up in step timings
    const own = await this.#readWeights([...tensors.keys()]);
    await this.#scoped(() => {
      for (const [k, t] of tensors) {
        const p = byName.get(k), o = own.get(k).data;
        const g = t.wire === 'float16' ? float16Values(float16Bits(t), t.scaleExp ?? 0) : Float32Array.from(t.data);
        const out = Float32Array.from(o, (v, i) => alpha * v + (1 - alpha) * g[i]); // one float32 rounding
        if (out.length) this.device.queue.writeBuffer(this.buffers.get(p.name), 0, out.buffer, 0, out.byteLength);
        if (this.start && g.length) this.device.queue.writeBuffer(this.start.get(p.name), 0, g.buffer, g.byteOffset, g.byteLength);
      }
    }, { what: ' (merging)' });
  }

  destroy() {
    for (const b of this.buffers.values()) b.destroy();
    this.buffers.clear();
    for (const b of this.start?.values() ?? []) b.destroy();
    this.start = null;
  }
}
