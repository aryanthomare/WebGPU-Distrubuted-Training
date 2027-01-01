// M8 device agent, protocol logic (spec/protocol.md). Network and GPU are injected, so Node tests can drive it;
// worker.js wires it to a real WebSocket, fetch and the M5 runtime.
import { contentId, decodeTensorSet, encodeTensorSet, gzip } from '../encoding.js';

function codeFor(message) {
  if (message.startsWith('unsupported ops')) return 'unsupported_ops';
  if (/too many steps|maxBufferSize/.test(message)) return 'limit_exceeded';
  return 'gpu_error';
}

/** Bytes of weights the page may keep between jobs (spec/protocol.md, hello.cache_bytes). */
export function cacheBudget({ heapLimit, deviceMemory } = {}) {
  if (heapLimit > 0) return Math.floor(heapLimit / 4);
  if (deviceMemory > 0) return Math.floor(deviceMemory * 2 ** 30 / 8);
  return 256 * 2 ** 20; // unknown (Safari): iOS kills tabs at roughly 1-1.5 GB
}

export class Agent {
  /**
   * @param send (msg) => void                          JSON message to the host
   * @param getObject (id) => Promise<Uint8Array>       raw GET /obj/<id>
   * @param upload (round, bytes, { contentType }) => Promise<string>  POST /upload/<round>, returns the weights ID
   * @param loadRuntime (ir) => Promise<Runtime>        M5 runtime: setWeights (async: GPU out of memory rejects with a
   *                                                    RangeError), runChunk, readWeights(names), readChanges(names),
   *                                                    merge(tensors, alpha), destroy
   * @param status (obj) => void                        progress for the page
   * @param cacheBytes number                           the cache_bytes this device reported in hello
   */
  constructor({ send, getObject, upload, loadRuntime, status = () => {}, cacheBytes = 0 }) {
    Object.assign(this, { send, getObject, upload, loadRuntime, status, cacheBytes });
    this.held = new Map(); // prefetched downloads: id -> { round, promise } (protocol.md, prefetch)
    this.cached = null; // { id, weights }: the latest probe's weights, kept if they fit cacheBytes (protocol 3)
    this.graphId = null;
    this.ir = null;
    this.runtime = null;
    this.probedRound = null; // the round whose probe succeeded; only its job is run
    // streaming (protocol 6): the weights and optimizer state of the last probe, kept across jobs
    this.streamFrom = false; // true from a probe that succeeded until an error or a new connection
    this.firstJob = false; // the first job after a probe: applies no merge (checked against M3), counts the probe's rows
    this.merges = []; // { round, alpha, promise }: arrived, not applied yet; downloads start as they arrive
  }

  /**
   * Called for every host message as it arrives. `prefetch` and `merge` are handled at once (returns true: not queued
   * behind the training job); a `probe` or `welcome` discards the merges that arrived before it (returns false).
   */
  arrived(msg) {
    if (msg.type === 'prefetch') this.prefetch(msg);
    else if (msg.type === 'merge') {
      const promise = this.fetchVerified(msg.weights_id);
      promise.catch(() => {}); // awaited, and reported, when it is applied
      this.merges.push({ round: msg.round, alpha: msg.alpha, promise });
    } else {
      if (msg.type === 'probe' || msg.type === 'welcome') this.merges = [];
      return false;
    }
    return true;
  }

  /** Apply the merges that have arrived, in order, and acknowledge each with the steps trained so far. */
  async #applyMerges(step) {
    while (this.merges.length) {
      const m = this.merges.shift();
      await this.runtime.merge(decodeTensorSet(await m.promise), m.alpha);
      this.send({ type: 'merged', round: m.round, step });
    }
  }

  /** Download an object and check its SHA-256; a failed download or hash check is retried once. */
  async fetchVerified(id) {
    let why;
    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        const bytes = await this.getObject(id);
        if (await contentId(bytes) === id) return bytes;
        why = 'hash mismatch';
      } catch (e) {
        if (e instanceof RangeError) throw e; // out of memory, not a bad download: handled by the caller
        why = e.message;
      }
    }
    throw Object.assign(new Error(`object ${id} failed twice (${why})`), { code: 'hash_mismatch' });
  }

  /**
   * A `prefetch` message: start downloading the next job's probe batch and first chunk part. Called at once, not
   * queued behind the job that is training. Replaces held data, except the running job's (its `job` message may
   * still be on its way).
   */
  prefetch(msg) {
    for (const [id, h] of this.held) if (h.round !== this.probedRound) this.held.delete(id);
    for (const id of [msg.batch_id, msg.chunk_ids?.[0]]) {
      if (typeof id !== 'string') continue;
      const promise = this.fetchVerified(id);
      promise.catch(() => {}); // a failed prefetch is not an error: the job fetches what it lacks
      this.held.set(id, { round: msg.round, promise });
    }
  }

  /** An object for the running job: the prefetched download if one is held, else a fresh one. */
  async #take(id) {
    const h = this.held.get(id);
    if (h) {
      this.held.delete(id);
      try {
        return await h.promise;
      } catch (e) {
        if (e instanceof RangeError) throw e;
      }
    }
    return this.fetchVerified(id);
  }

  /** Handle one host message. The caller handles messages one at a time, in order. */
  async handle(msg) {
    try {
      if (msg.type === 'probe') {
        try {
          await this.#probe(msg);
        } catch (e) {
          if (!(e instanceof RangeError)) throw e;
          this.#forget(); // out of memory: free what we hold and try once more (protocol.md)
          await this.#probe(msg);
        }
      } else if (msg.type === 'job') await this.#job(msg);
      else if (msg.type === 'welcome' || msg.type === 'run_state') {
        if (msg.type === 'welcome') { this.#forget(); this.streamFrom = false; } // a new connection: the host counts on nothing being held
        this.status(msg);
      }
    } catch (e) {
      this.#report(msg.round, e);
    }
  }

  async #probe(msg) {
    this.probedRound = null;
    this.streamFrom = false;
    if (msg.graph_id !== this.graphId || !this.runtime) {
      this.#dropRuntime();
      this.ir = JSON.parse(new TextDecoder().decode(await this.fetchVerified(msg.graph_id)));
      this.runtime = await this.loadRuntime(this.ir);
      this.graphId = msg.graph_id;
    }
    let weights = this.cached?.id === msg.weights_id ? this.cached.weights : null;
    if (!weights) {
      this.cached = null; // one set at a time: free the old one before the new one arrives
      const bytes = await this.fetchVerified(msg.weights_id);
      weights = decodeTensorSet(bytes);
      if (bytes.length <= this.cacheBytes) this.cached = { id: msg.weights_id, weights };
    }
    const batch = decodeTensorSet(await this.#take(msg.batch_id));
    // GPU errors setting them surface here: out of memory as a RangeError (the retry above), others as gpu_error
    await this.runtime.setWeights(weights);
    const { losses, gpuMs } = await this.runtime.runChunk(batch, msg.hyper);
    this.probedRound = msg.round;
    this.streamFrom = this.firstJob = true;
    const c = this.runtime.matmulChoice; // the kernel it runs (spec/protocol.md, probe_result.matmul)
    const matmul = c && { kernel: c.kernel, tiled_ms: c.ms?.tiled ?? null, reg8_ms: c.ms?.reg8 ?? null, reg8x4_ms: c.ms?.reg8x4 ?? null,
      remembered: Boolean(c.remembered) };
    this.send({ type: 'probe_result', round: msg.round, gpu_ms: gpuMs, loss: losses[0], ...(matmul && { matmul }) });
    this.status({ type: 'probe', round: msg.round, loss: losses[0], gpu_ms: gpuMs });
  }

  async #job(msg) {
    if (msg.stream) {
      // a streaming job needs no probe of its own, only weights to go on from
      if (!this.streamFrom) throw Object.assign(new Error('no weights to stream from (no probe since the last error)'), { code: 'no_weights' });
    } else if (msg.round !== this.probedRound) return; // stale, or its probe failed: the host has dropped us this round
    const first = this.firstJob, group = msg.stream ? msg.group : undefined;
    // the chunk comes in parts (protocol 2): fetch the next part while the GPU trains the current one
    const ids = msg.chunk_ids, losses = [];
    // marked handled at once: a prefetch can fail while the current part trains (awaiting it still throws)
    const prefetch = (id) => { const p = this.#take(id); p.catch(() => {}); return p; };
    let steps = 0, gpuMs = 0, next = prefetch(ids[0]);
    for (let i = 0; i < ids.length; i++) {
      const bytes = await next;
      if (i + 1 < ids.length) next = prefetch(ids[i + 1]);
      if (msg.stream && !first) await this.#applyMerges(losses.length);
      const r = await this.runtime.runChunk(decodeTensorSet(bytes), msg.hyper);
      losses.push(...r.losses);
      steps += r.steps;
      gpuMs += r.gpuMs;
    }
    // a float16 run (protocol 4) uploads the change since the probe's weights; read outside the upload's try, so a
    // non-finite change is reported (code non_finite, the runtime kept) instead of looking like a refused upload
    this.firstJob = false; // ended: from here merges apply
    const changes = msg.result_kind === 'change' ? await this.runtime.readChanges(group) : null;
    let weightsId;
    try {
      const set = encodeTensorSet(changes ?? await this.runtime.readWeights(group));
      // protocol 5: gzipped when the job asks; any other value (unknown to this page) goes up as it is
      weightsId = msg.upload_encoding === 'gzip'
        ? await this.upload(msg.round, await gzip(set), { contentType: 'application/gzip' })
        : await this.upload(msg.round, set, {});
    } catch (e) {
      // the host refused it (e.g. we missed the deadline): it no longer wants this result; not a GPU fault
      this.status({ type: 'upload_failed', round: msg.round, message: e.message });
      return;
    }
    const b = this.ir.batch_size;
    this.send({ type: 'result', round: msg.round, weights_id: weightsId, samples: (first ? b : 0) + steps * b, losses, gpu_ms: gpuMs });
    this.status({ type: 'job', round: msg.round, steps, gpu_ms: gpuMs, loss: losses.at(-1) });
  }

  #forget() {
    this.cached = null;
    this.held.clear();
  }

  #dropRuntime() {
    this.runtime?.destroy();
    this.runtime = null;
    this.graphId = null;
  }

  #report(round, e) {
    const message = String(e?.message ?? e);
    const code = e?.code ?? (e instanceof RangeError ? 'limit_exceeded' : codeFor(message));
    const err = { type: 'error', code, round: round ?? null, message };
    if (code === 'unsupported_ops') err.detail = { ops: message.replace(/^unsupported ops:\s*/, '').split(/,\s*/) };
    if (code === 'gpu_error') this.#dropRuntime(); // next probe starts from a fresh GPU device and runtime
    this.probedRound = null;
    this.streamFrom = false; // the host re-sends a probe: until then a streaming job is answered no_weights
    this.merges = [];
    this.send(err);
    this.status(err);
  }
}
