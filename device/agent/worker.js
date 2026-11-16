// Web worker: the device agent's I/O. One WebSocket to the host (spec/protocol.md), bulk objects over fetch,
// training with the M5 runtime on this worker's GPU device. Status goes to page.js via postMessage.
import { getDevice, requireRealAdapter } from '../gpu.js';
import { loadGraph } from '../runtime.js';
import { Agent, cacheBudget } from './agent.js';
import { idbStore } from './store.js';

const RECONNECT_MS = 2000;
let deviceId, name, ws, token = null, stopped = false;
let chain = Promise.resolve(); // host messages are handled one at a time, in order

const post = (m) => self.postMessage(m);
// memory for weights kept between jobs, reported in hello so the host knows what this device re-downloads
const CACHE_BYTES = cacheBudget({ heapLimit: self.performance?.memory?.jsHeapSizeLimit, deviceMemory: navigator.deviceMemory });

const MATMUL_CACHE = idbStore('wgdt', 'matmul');

const agent = new Agent({ // one agent across reconnects, so the compiled graph is kept
  send: (m) => { if (ws?.readyState === WebSocket.OPEN) ws.send(JSON.stringify(m)); },
  getObject: async (id) => {
    const r = await fetch(`/obj/${id}`);
    if (!r.ok) throw new Error(`GET /obj/${id}: ${r.status}`);
    return new Uint8Array(await r.arrayBuffer());
  },
  upload: async (round, bytes, { contentType } = {}) => {
    const headers = { 'X-Session-Token': token ?? '', ...(contentType && { 'Content-Type': contentType }) };
    const r = await fetch(`/upload/${round}`, { method: 'POST', headers, body: bytes });
    if (!r.ok) throw new Error(`upload for round ${round}: ${r.status} ${await r.text()}`);
    return (await r.json()).id;
  },
  // the matmul choice is remembered per graph and GPU, so a reload skips timing it (runtime.js matmulCache)
  loadRuntime: async (ir) => loadGraph(await getDevice(), ir, { matmulCache: MATMUL_CACHE }),
  status: post,
  cacheBytes: CACHE_BYTES,
});

/** What hello reports (assumptions.md, device report): GPU, limits, machine, or why this device can't train. */
async function report() {
  const machine = { platform: navigator.platform, cores: navigator.hardwareConcurrency ?? null,
    memory_gb: navigator.deviceMemory ?? null, user_agent: navigator.userAgent };
  const adapter = navigator.gpu ? await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }) : null;
  if (!adapter) return { gpu: null, limits: null, machine, refusal: 'no_webgpu' };
  const info = adapter.info ?? {};
  const gpu = { vendor: info.vendor ?? '', architecture: info.architecture ?? '', description: info.description ?? '',
    is_fallback: Boolean(info.isFallbackAdapter ?? adapter.isFallbackAdapter) };
  const limits = { max_buffer_size: adapter.limits.maxBufferSize,
    max_storage_buffer_binding_size: adapter.limits.maxStorageBufferBindingSize };
  try {
    requireRealAdapter(adapter);
  } catch {
    return { gpu, limits, machine, refusal: 'fallback_adapter' };
  }
  return { gpu, limits, machine, refusal: null };
}

async function connect() {
  const rep = await report();
  ws = new WebSocket(`wss://${location.host}/ws`);
  ws.onopen = () => {
    post({ type: 'conn', text: 'connected' });
    ws.send(JSON.stringify({ type: 'hello', role: 'device', protocol: 5, device_id: deviceId, name, cache_bytes: CACHE_BYTES, ...rep }));
  };
  ws.onmessage = (e) => {
    let msg;
    try { msg = JSON.parse(e.data); } catch { return; }
    if (msg.type === 'welcome') {
      token = msg.session_token ?? null;
      if (!msg.accepted) stopped = true;
    }
    if (msg.type === 'prefetch') agent.prefetch(msg); // at once: it downloads while the queued job trains
    else chain = chain.then(() => agent.handle(msg));
  };
  ws.onclose = (e) => {
    if (e.code === 4001) { // the host replaced this connection: the same device ID connected from another tab
      stopped = true;
      post({ type: 'conn', text: 'closed: this device is connected from another tab' });
      return;
    }
    if (e.code === 4000) { // the host quit; any other close (even between runs) reconnects for the next run
      stopped = true;
      post({ type: 'conn', text: 'closed: the host quit' });
      return;
    }
    if (stopped) {
      post({ type: 'conn', text: 'closed' });
      return;
    }
    post({ type: 'conn', text: `disconnected; reconnecting in ${RECONNECT_MS / 1000} s` });
    setTimeout(connect, RECONNECT_MS);
  };
}

self.onmessage = ({ data }) => {
  if (data.type === 'start' && !deviceId) {
    ({ deviceId, name } = data);
    connect();
  } else if (data.type === 'name') {
    name = data.name;
  }
};
