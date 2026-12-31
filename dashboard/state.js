// Dashboard view state, built only from the run's events (the same stream as events.jsonl) plus the snapshot's
// run info and connected devices. Pure: no DOM, so Node tests drive it.

export const FEED_MAX = 200;
const FEED_KINDS = new Set(['joined', 'left', 'refused', 'dropped', 'paused', 'checkpoint', 'stop_requested',
  'device_error', 'upload_rejected', 'run_end', 'verify', 'min_devices']);

function device(state, id) {
  if (!state.devices.has(id)) {
    state.devices.set(id, { id, name: id.slice(0, 8), gpu: null, status: 'idle', connected: true,
      steps: null, rows: null, roundS: null, gpuS: null, netS: null, verify: null, failures: 0,
      phaseT: null, secPerStep: null, uploadedRound: null }); // the live map's ring
  }
  return state.devices.get(id);
}

function gpuLabel(gpu) {
  return gpu ? (gpu.description || gpu.vendor || '') : '';
}

/** A device row's label: its GPU, then the iPhone app and bfloat16 matmuls when they apply (protocol.md, hello). */
export function deviceLabel(d) {
  return [gpuLabel(d.gpu), d.platform === 'iOS' && 'iPhone app', d.matmulInputs === 'bfloat16' && 'bf16'].filter(Boolean).join(' · ');
}

function feedText(state, e) {
  const name = (id) => state.devices.get(id)?.name ?? id;
  switch (e.event) {
    case 'joined': return `${name(e.device)} joined${gpuLabel(e.gpu) ? ` (${gpuLabel(e.gpu)})` : ''}`;
    case 'left': return `${name(e.device)} left`;
    case 'refused': return `device refused (${e.reason})`;
    case 'dropped': return `${name(e.device)} dropped from ${e.job != null ? `job ${e.job}` : `round ${e.round ?? state.run.round}`} (${e.reason}, ${e.phase})`;
    case 'paused': return `waiting for devices (${e.devices.length} active, need ${e.need ?? state.run.min_devices})`;
    case 'min_devices': return `devices needed: ${e.value} (was ${e.was})`;
    case 'checkpoint': return `checkpoint at ${state.run.mode === 'async' ? 'version' : 'round'} ${e.round}`;
    case 'stop_requested': return `stop requested from the ${e.source}${e.force ? ' (force)' : ''}`;
    case 'device_error': return `${name(e.device)}: ${e.code}${e.message ? ` (${e.message})` : ''}`;
    case 'upload_rejected': return `upload rejected (${e.status}) from ${e.device ? name(e.device) : 'unknown device'}`;
    case 'run_end': return `run ended: ${e.stopped_by}`;
    case 'verify': return `${name(e.device)} ${e.level} check round ${e.round} `
      + `${e.ok ? 'passed' : 'failed'} (${e.steps} steps, error ${e.error == null ? 'not a number' : e.error.toExponential(1)})`;
    default: return e.event;
  }
}

/** Build the state from a snapshot ({run, devices, history}); the history is replayed through applyEvent. */
export function initialState(snapshot) {
  const state = { run: { ...snapshot.run, epoch: null, startedT: null, endedT: null, accuracy: null, loss: null,
    valAccuracy: null, valLoss: null, best: null },
    devices: new Map(), rounds: [], feed: [], probes: {},
    // live map: the host's phase and the devices it still waits for in it; bytes down (host -> devices) and up
    host: { phase: 'idle', of: 0, waiting: new Set(), probed: new Set() },
    bytes: { roundDown: 0, roundUp: 0, runDown: 0, runUp: 0 } };
  for (const e of snapshot.history ?? []) applyEvent(state, e);
  if (Array.isArray(snapshot.devices)) { // the snapshot knows who is connected now (an earlier session's devices aren't)
    const now = new Set(snapshot.devices.map((d) => d.device_id));
    for (const d of state.devices.values()) d.connected = now.has(d.id);
    for (const d of snapshot.devices) {
      Object.assign(device(state, d.device_id), { name: d.name, gpu: d.gpu, platform: d.platform ?? null,
        matmulInputs: d.matmul_inputs ?? 'float32', connected: true });
    }
  }
  return state;
}

const newRound = (r) => ({ round: r, accuracy: null, loss: null, valAccuracy: null, valLoss: null, perDevice: {} });

function settle(state, id) { // a device is back (or gone) from the host's current phase
  const h = state.host;
  h.waiting.delete(id);
  if (h.phase === 'training' && h.waiting.size === 0) h.phase = 'averaging';
}

/** Apply one event (mutates and returns the state). */
export function applyEvent(state, e) {
  const streaming = state.run.mode === 'streaming'; // rounds overlap: an event belongs to the round it names
  const round = streaming ? state.rounds.find((r) => r.round === e.round) : state.rounds.at(-1);
  switch (e.event) {
    case 'run_start':
      state.run.startedT ??= e.t;
      state.run.round = e.round;
      if (e.mode === 'async') { // no rounds: devices run their own jobs; the host applies every `buffer` results
        Object.assign(state.run, { mode: 'async', buffer: e.buffer });
        state.host = { phase: 'async', of: e.buffer, waiting: new Set(), probed: new Set(), buffered: 0 };
      } else if (e.mode === 'streaming') { // devices train job after job; each round averages one of `fragments` groups
        Object.assign(state.run, { mode: 'streaming', fragments: e.fragments });
        state.host = { phase: 'streaming', of: 0, waiting: new Set(), probed: new Set() };
      }
      break;
    case 'min_devices': // set from a dashboard
      state.run.min_devices = e.value;
      break;
    case 'job_start':
      Object.assign(device(state, e.device), { status: 'probing', phaseT: e.t });
      break;
    case 'apply':
      state.run.round = e.round;
      state.rounds.push(newRound(e.round));
      state.host.buffered = Math.max(0, (state.host.buffered ?? 0) - e.jobs.length);
      break;
    case 'run_resumed': // rounds after the checkpoint are redone: drop the crashed attempt's entries
      state.rounds = state.rounds.filter((r) => r.round <= e.round);
      state.run.round = e.round;
      break;
    case 'round_start':
      if (streaming) { // logged at a round's first job, so a later round can start first
        state.run.epoch = e.epoch;
        state.rounds.push(newRound(e.round));
        state.rounds.sort((a, b) => a.round - b.round);
        if (e.round > state.run.round) {
          state.run.round = e.round;
          Object.assign(state.bytes, { roundDown: 0, roundUp: 0 });
        }
        break;
      }
      Object.assign(state.run, { round: e.round, epoch: e.epoch });
      for (const id of e.devices) Object.assign(device(state, id), { status: 'probing', phaseT: e.t });
      state.probes = {};
      state.host = { phase: 'probing', of: e.devices.length, waiting: new Set(e.devices), probed: new Set() };
      Object.assign(state.bytes, { roundDown: 0, roundUp: 0 });
      state.rounds.push(newRound(e.round));
      break;
    case 'probe':
      state.probes[e.device] = { seconds: e.seconds, gpu_ms: e.gpu_ms ?? null };
      if (state.host.phase === 'probing') { settle(state, e.device); state.host.probed.add(e.device); }
      break;
    case 'sent':
      state.bytes.roundDown += e.wire_bytes ?? e.bytes; // over the network; older logs have only bytes
      state.bytes.runDown += e.wire_bytes ?? e.bytes;
      if (streaming && e.what === 'probe') Object.assign(device(state, e.device), { status: 'probing', phaseT: e.t });
      break;
    case 'job': {
      const d = device(state, e.device);
      Object.assign(d, { status: 'training', steps: e.steps, rows: e.steps * state.run.batch_size, phaseT: e.t });
      if (state.run.mode === 'async') break;
      // every device whose probe came back gets a job, logged together: count them all from the first one on
      if (!streaming && state.host.phase !== 'training') {
        const sent = new Set([...(state.host.probed ?? []), e.device]);
        state.host = { phase: 'training', of: sent.size, waiting: sent, probed: new Set(sent) };
      }
      if (round) round.perDevice[e.device] = { steps: e.steps, seconds: null };
      break;
    }
    case 'uploaded':
      Object.assign(device(state, e.device), { status: 'uploading', phaseT: e.t, uploadedRound: e.round });
      // over the network: a gzip upload's wire bytes (protocol 5), else its size
      state.bytes.roundUp += e.wire_bytes ?? e.bytes;
      state.bytes.runUp += e.wire_bytes ?? e.bytes;
      // the upload is logged as it arrives; results come as one burst once every device is done
      if (state.host.phase === 'training') settle(state, e.device);
      break;
    case 'result': {
      const d = device(state, e.device);
      const p = state.probes[e.device] ?? { seconds: 0, gpu_ms: streaming ? 0 : null };
      if (streaming) delete state.probes[e.device]; // only a device's first job has a probe
      const roundS = p.seconds + e.seconds;
      const gpuS = p.gpu_ms != null && e.gpu_ms != null ? (p.gpu_ms + e.gpu_ms) / 1000 : null;
      Object.assign(d, { status: 'idle', roundS, gpuS, netS: gpuS == null ? null : roundS - gpuS, phaseT: e.t });
      if (d.steps) d.secPerStep = e.seconds / d.steps;
      settle(state, e.device);
      if (state.run.mode === 'async') state.host.buffered += 1;
      else if (round?.perDevice[e.device]) round.perDevice[e.device].seconds = roundS;
      break;
    }
    case 'dropped':
      Object.assign(device(state, e.device), { status: 'dropped', phaseT: e.t });
      state.host.probed?.delete(e.device);
      if (streaming) delete state.probes[e.device];
      settle(state, e.device);
      break;
    case 'joined':
      Object.assign(device(state, e.device), { name: e.name ?? e.device.slice(0, 8), gpu: e.gpu ?? null,
        platform: e.platform ?? null, matmulInputs: e.matmul_inputs ?? 'float32', connected: true, status: 'idle' });
      break;
    case 'left':
      device(state, e.device).connected = false;
      break;
    case 'eval': { // val_* only when the run has a validation set; sync: it can arrive during the next round
      const m = { accuracy: e.accuracy, loss: e.loss, valAccuracy: e.val_accuracy ?? null, valLoss: e.val_loss ?? null };
      const scored = state.rounds.find((r) => r.round === e.round);
      if (scored) Object.assign(scored, m);
      Object.assign(state.run, m);
      if (!state.run.mode && e.round === state.run.round) state.host.phase = 'idle';
      break;
    }
    case 'best': // round 0 (the weights before training) comes before any round exists
      state.run.best = { round: e.round, loss: e.loss, valLoss: e.val_loss ?? null };
      break;
    case 'run_end':
      state.run.endedT = e.t;
      if (streaming) { // jobs for rounds that never closed are abandoned
        state.run.round = e.round;
        for (const d of state.devices.values()) if (d.status !== 'dropped') d.status = 'idle';
      }
      break;
    case 'checkpoint':
      state.run.checkpoint = e.round;
      break;
    case 'verify': {
      const d = device(state, e.device);
      d.verify = { error: e.error, ok: e.ok, level: e.level, round: e.round };
      if (!e.ok) d.failures += 1;
      break;
    }
    default:
      break;
  }
  const quiet = e.event === 'verify' && e.level === 'quick' && e.ok; // every device every round: only failures shown
  if (FEED_KINDS.has(e.event) && !quiet) {
    state.feed.unshift({ t: e.t, kind: e.event, text: feedText(state, e), ...(e.event === 'verify' && { ok: e.ok }) });
    if (state.feed.length > FEED_MAX) state.feed.length = FEED_MAX;
  }
  return state;
}

/** Apply a run_state message (mutates and returns the state). */
export function applyRunState(state, msg) {
  Object.assign(state.run, { state: msg.state, round: msg.round });
  return state;
}
