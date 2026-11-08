// Dashboard view state, built only from the run's events (the same stream as events.jsonl) plus the snapshot's
// run info and connected devices. Pure: no DOM, so Node tests drive it.

export const FEED_MAX = 200;
const FEED_KINDS = new Set(['joined', 'left', 'refused', 'dropped', 'paused', 'checkpoint', 'stop_requested',
  'device_error', 'upload_rejected', 'run_end', 'verify']);

function device(state, id) {
  if (!state.devices.has(id)) {
    state.devices.set(id, { id, name: id.slice(0, 8), gpu: null, status: 'idle', connected: true,
      steps: null, rows: null, roundS: null, gpuS: null, netS: null, verify: null, failures: 0 });
  }
  return state.devices.get(id);
}

function gpuLabel(gpu) {
  return gpu ? (gpu.description || gpu.vendor || '') : '';
}

function feedText(state, e) {
  const name = (id) => state.devices.get(id)?.name ?? id;
  switch (e.event) {
    case 'joined': return `${name(e.device)} joined${gpuLabel(e.gpu) ? ` (${gpuLabel(e.gpu)})` : ''}`;
    case 'left': return `${name(e.device)} left`;
    case 'refused': return `device refused (${e.reason})`;
    case 'dropped': return `${name(e.device)} dropped from round ${state.run.round} (${e.reason}, ${e.phase})`;
    case 'paused': return `waiting for devices (${e.devices.length} active, need ${state.run.min_devices})`;
    case 'checkpoint': return `checkpoint at round ${e.round}`;
    case 'stop_requested': return `stop requested from the ${e.source}${e.force ? ' (force)' : ''}`;
    case 'device_error': return `${name(e.device)}: ${e.code}${e.message ? ` (${e.message})` : ''}`;
    case 'upload_rejected': return `upload rejected (${e.status}) from ${e.device ? name(e.device) : 'unknown device'}`;
    case 'run_end': return `run ended: ${e.stopped_by}`;
    case 'verify': return `${name(e.device)} ${e.level === 'quick' ? 'quick check' : 'full check'} round ${e.round} `
      + `${e.ok ? 'passed' : 'failed'} (${e.steps} steps, error ${e.error == null ? 'not a number' : e.error.toExponential(1)})`;
    default: return e.event;
  }
}

/** Build the state from a snapshot ({run, devices, history}); the history is replayed through applyEvent. */
export function initialState(snapshot) {
  const state = { run: { ...snapshot.run, epoch: null, startedT: null, endedT: null, accuracy: null, loss: null },
    devices: new Map(), rounds: [], feed: [], probes: {} };
  for (const e of snapshot.history ?? []) applyEvent(state, e);
  if (Array.isArray(snapshot.devices)) { // the snapshot knows who is connected now (an earlier session's devices aren't)
    const now = new Set(snapshot.devices.map((d) => d.device_id));
    for (const d of state.devices.values()) d.connected = now.has(d.id);
    for (const d of snapshot.devices) Object.assign(device(state, d.device_id), { name: d.name, gpu: d.gpu, connected: true });
  }
  return state;
}

/** Apply one event (mutates and returns the state). */
export function applyEvent(state, e) {
  const round = state.rounds.at(-1);
  switch (e.event) {
    case 'run_start':
      state.run.startedT ??= e.t;
      state.run.round = e.round;
      break;
    case 'run_resumed': // rounds after the checkpoint are redone: drop the crashed attempt's entries
      state.rounds = state.rounds.filter((r) => r.round <= e.round);
      state.run.round = e.round;
      break;
    case 'round_start':
      Object.assign(state.run, { round: e.round, epoch: e.epoch });
      for (const id of e.devices) device(state, id).status = 'probing';
      state.probes = {};
      state.rounds.push({ round: e.round, accuracy: null, loss: null, perDevice: {} });
      break;
    case 'probe':
      state.probes[e.device] = { seconds: e.seconds, gpu_ms: e.gpu_ms ?? null };
      break;
    case 'job': {
      const d = device(state, e.device);
      Object.assign(d, { status: 'training', steps: e.steps, rows: e.steps * state.run.batch_size });
      if (round) round.perDevice[e.device] = { steps: e.steps, seconds: null };
      break;
    }
    case 'uploaded':
      device(state, e.device).status = 'uploading';
      break;
    case 'result': {
      const d = device(state, e.device);
      const p = state.probes[e.device] ?? { seconds: 0, gpu_ms: null };
      const roundS = p.seconds + e.seconds;
      const gpuS = p.gpu_ms != null && e.gpu_ms != null ? (p.gpu_ms + e.gpu_ms) / 1000 : null;
      Object.assign(d, { status: 'idle', roundS, gpuS, netS: gpuS == null ? null : roundS - gpuS });
      if (round?.perDevice[e.device]) round.perDevice[e.device].seconds = roundS;
      break;
    }
    case 'dropped':
      device(state, e.device).status = 'dropped';
      break;
    case 'joined':
      Object.assign(device(state, e.device), { name: e.name ?? e.device.slice(0, 8), gpu: e.gpu ?? null,
        connected: true, status: 'idle' });
      break;
    case 'left':
      device(state, e.device).connected = false;
      break;
    case 'eval':
      if (round && round.round === e.round) Object.assign(round, { accuracy: e.accuracy, loss: e.loss });
      Object.assign(state.run, { accuracy: e.accuracy, loss: e.loss });
      break;
    case 'run_end':
      state.run.endedT = e.t;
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
