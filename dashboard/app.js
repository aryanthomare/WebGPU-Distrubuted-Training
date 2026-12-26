// Dashboard wiring: one WebSocket to the host (spec/protocol.md, "Dashboard"), state from dashboard/state.js,
// rendering at most once per animation frame.
import { lineChart } from './charts.js';
import { createLiveView } from './live.js';
import { applyEvent, applyRunState, initialState } from './state.js';

const RECONNECT_MS = 2000;
const $ = (sel) => document.querySelector(sel);
let state = null, ws = null, connected = false, frame = 0;
let lastT = null, lastArrival = 0; // host clock of the latest event, and when it arrived here (clocks may differ)
let neededTyped = false; // the user is editing Devices needed: don't overwrite it until they set it
let roundsTyped = false; // the user edited the Continue box: keep their value until the next run's snapshot
let restartSent = false; // New run / Continue was sent: both stay disabled until the next run's snapshot

// host clock of now: the latest event's time plus how long ago it arrived here (null before any event)
const hostNow = () => (lastT == null ? null : lastT + (Date.now() - lastArrival) / 1000);
const live = createLiveView($('#live svg'), { now: hostNow,
  reducedMotion: matchMedia('(prefers-reduced-motion: reduce)').matches });

function schedule() {
  if (!frame) frame = requestAnimationFrame(() => { frame = 0; render(); });
}

function connect() {
  ws = new WebSocket(`wss://${location.host}/ws`);
  ws.onopen = () => ws.send(JSON.stringify({ type: 'hello', role: 'dashboard', protocol: 6 }));
  ws.onmessage = (m) => {
    const msg = JSON.parse(m.data);
    if (msg.type === 'snapshot') { // also sent when a new run starts: the page rebuilds from it
      state = initialState(msg);
      roundsTyped = false;
      neededTyped = false;
      restartSent = false;
      connected = true;
      const last = msg.history.at(-1);
      if (last) { lastT = last.t; lastArrival = Date.now(); }
      fetchView();
    } else if (!state) {
      return;
    } else if (msg.type === 'event') {
      applyEvent(state, msg.event);
      lastT = msg.event.t;
      lastArrival = Date.now();
      live.pulse(msg.event); // live events only: the snapshot's history never animates
      if (msg.event.event === 'eval') fetchView();
    } else if (msg.type === 'run_state') {
      applyRunState(state, msg);
    }
    schedule();
  };
  ws.onclose = () => {
    connected = false;
    schedule();
    setTimeout(connect, RECONNECT_MS);
  };
}

// ---- model-specific view (spiral decision boundary) ----
let viewBusy = false, viewAgain = false;
async function fetchView() {
  if (state?.run.view !== 'boundary') return;
  if (viewBusy) { viewAgain = true; return; }
  viewBusy = true;
  try {
    const r = await fetch('/dashboard/view.json');
    if (r.ok) drawBoundary(await r.json());
  } catch { /* host gone; the next eval retries */ }
  viewBusy = false;
  if (viewAgain) { viewAgain = false; fetchView(); }
}

function drawBoundary(v) {
  const box = $('#view');
  let canvas = box.querySelector('canvas');
  if (!canvas) {
    box.querySelector('.empty')?.remove();
    canvas = document.createElement('canvas');
    canvas.width = canvas.height = 288;
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', 'Decision boundary: the model’s class for each point of the plane, with the test points');
    box.append(canvas);
  }
  const css = getComputedStyle(document.documentElement);
  const cls = [0, 1, 2].map((k) => css.getPropertyValue(`--class-${k}`).trim());
  const ctx = canvas.getContext('2d');
  const size = canvas.width, cell = size / v.n, [lo, hi] = v.extent;
  ctx.clearRect(0, 0, size, size); // translucent cells: without this, earlier boundaries show through
  ctx.globalAlpha = 0.28;
  for (let i = 0; i < v.grid.length; i++) {
    ctx.fillStyle = cls[v.grid[i]] ?? '#888';
    ctx.fillRect((i % v.n) * cell, Math.floor(i / v.n) * cell, Math.ceil(cell), Math.ceil(cell));
  }
  ctx.globalAlpha = 1;
  for (const [x, y, label] of v.points) {
    ctx.beginPath();
    ctx.arc(((x - lo) / (hi - lo)) * size, ((hi - y) / (hi - lo)) * size, 2.6, 0, 2 * Math.PI);
    ctx.fillStyle = cls[label] ?? '#888';
    ctx.fill();
  }
}

// ---- rendering ----
const fmtS = (s) => (s == null ? '–' : `${s.toFixed(2)} s`);

function elapsed() {
  const r = state.run;
  if (r.startedT == null) return '–';
  const now = r.endedT ?? hostNow() ?? r.startedT;
  const s = Math.max(0, Math.round(now - r.startedT));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

function deviceColor(index) {
  return `var(--series-${(index % 6) + 1})`;
}

function renderHeader() {
  const r = state.run;
  $('#run-name').textContent = r.name + (r.mode === 'async' ? ` · async, buffer ${r.buffer}`
    : r.mode === 'streaming' ? ` · streaming, ${r.fragments} group${r.fragments === 1 ? '' : 's'}` : '');
  $('#run-state').textContent = r.state;
  $('#run-state').dataset.state = r.state;
  $('#run-round').textContent = String(r.round);
  $('#run-round').closest('div').querySelector('dt').textContent = r.mode === 'async' ? 'Version' : 'Round';
  $('#run-max').textContent = String(r.max_rounds);
  $('#run-epoch').textContent = r.epoch == null ? '–' : String(r.epoch);
  $('#run-elapsed').textContent = elapsed();
  $('#run-accuracy').textContent = r.accuracy == null ? '–' : `${(r.accuracy * 100).toFixed(1)}%`;
  $('#conn').textContent = connected ? 'live' : 'reconnecting…';
  $('#conn').dataset.live = String(connected);
  if (r.join_url) {
    $('#join-url').textContent = r.join_url;
    $('#join-url').href = r.join_url;
    $('#join-qr').hidden = false;
  }
  const stop = $('#stop');
  const stopping = r.state === 'stopping';
  stop.textContent = stopping ? 'Force stop' : 'Stop after this round';
  stop.dataset.force = String(stopping);
  stop.disabled = r.state === 'done' || !connected;
  $('#new-run').disabled = !connected || restartSent;
  $('#continue').disabled = restartSent;
  $('#continue-group').hidden = !(r.state === 'done' && r.checkpoint != null);
  $('#set-min-devices').disabled = !connected;
  if (!neededTyped) $('#min-devices').value = String(r.min_devices);
  if (!roundsTyped) $('#more-rounds').value = String(r.config_max_rounds ?? r.max_rounds);
}

function renderDevices() {
  const body = $('#devices tbody');
  const target = state.run.target_seconds;
  const scale = Math.max(target * 1.5, ...[...state.devices.values()].map((d) => d.roundS ?? 0));
  const rows = [...state.devices.values()].map((d, i) => {
    const tr = document.createElement('tr');
    tr.dataset.device = d.id;
    tr.dataset.status = d.status;
    if (!d.connected) tr.classList.add('gone');
    const gpuPart = d.gpuS == null ? 0 : (d.gpuS / scale) * 100;
    const netPart = d.roundS == null ? 0 : ((d.roundS - (d.gpuS ?? 0)) / scale) * 100;
    tr.innerHTML = `
      <th scope="row"><span class="swatch" style="background:${deviceColor(i)}"></span><span class="dev-name"></span>
        <span class="dev-gpu"></span></th>
      <td><span class="status"></span></td>
      <td class="num">${d.rows == null ? '–' : `${d.rows.toLocaleString()} <small>(${d.steps.toLocaleString()} steps)</small>`}</td>
      <td class="lane-cell">
        <div class="lane" title="round time: GPU solid, network hatched; the tick is the ${target} s target">
          <div class="lane-gpu" style="width:${gpuPart.toFixed(1)}%; background:${deviceColor(i)}"></div>
          <div class="lane-net" style="width:${netPart.toFixed(1)}%; color:${deviceColor(i)}"></div>
          <div class="lane-target" style="left:${((target / scale) * 100).toFixed(1)}%"></div>
        </div>
        <div class="lane-nums">${fmtS(d.roundS)} <small>GPU ${fmtS(d.gpuS)} · net ${fmtS(d.netS)}</small></div>
      </td>
      <td class="num verify">${verifyCell(d)}</td>`;
    tr.querySelector('.dev-name').textContent = d.name;
    tr.querySelector('.dev-gpu').textContent = d.gpu ? (d.gpu.description || d.gpu.vendor || '') : '';
    tr.querySelector('.status').textContent = d.connected ? d.status : `${d.status} · disconnected`;
    return tr;
  });
  if (!rows.length) {
    const tr = document.createElement('tr');
    tr.innerHTML = '<td colspan="5" class="empty">No devices yet. Open the join URL in Chrome on each device.</td>';
    rows.push(tr);
  }
  body.replaceChildren(...rows);
}

function verifyCell(d) {
  const v = d.verify;
  if (!v) return '–';
  const err = v.error == null ? 'NaN' : v.error.toExponential(1);
  const failed = d.failures ? ` <small class="fail">${d.failures} failed</small>` : '';
  return `<span${v.ok ? '' : ' class="fail"'}>${err}</span> <small>${v.level}</small>${failed}`;
}

function renderFeed() {
  const items = state.feed.map((f) => {
    const li = document.createElement('li');
    li.dataset.kind = f.kind;
    if (f.ok != null) li.dataset.ok = String(f.ok);
    const time = document.createElement('time');
    time.textContent = new Date(f.t * 1000).toLocaleTimeString();
    li.append(time, document.createTextNode(f.text));
    return li;
  });
  if (!items.length) {
    const li = document.createElement('li');
    li.className = 'empty';
    li.textContent = 'Nothing yet.';
    items.push(li);
  }
  $('#feed ol').replaceChildren(...items);
}

function renderCharts() {
  const rounds = state.rounds;
  const ids = [...state.devices.keys()];
  const per = (key) => ids.map((id, i) => ({
    name: state.devices.get(id).name,
    color: deviceColor(i),
    points: rounds.filter((r) => r.perDevice[id]?.[key] != null).map((r) => [r.round, r.perDevice[id][key]]),
  }));
  const line = (name, key) => ({ name, points: rounds.filter((r) => r[key] != null).map((r) => [r.round, r[key]]) });
  const markX = state.run.best?.round;
  const val = rounds.some((r) => r.valLoss != null); // the run has a validation set: draw it next to the test set
  $('#chart-accuracy').previousElementSibling.textContent = val ? 'Accuracy' : 'Test accuracy';
  $('#chart-loss').previousElementSibling.textContent = val ? 'Loss' : 'Test loss';
  lineChart($('#chart-accuracy'), val ? [line('test', 'accuracy'), line('validation', 'valAccuracy')] : [line('accuracy', 'accuracy')],
    { yLabel: val ? 'Accuracy' : 'Test accuracy', yMin: 0, yMax: 1, markX });
  lineChart($('#chart-loss'), val ? [line('test', 'loss'), line('validation', 'valLoss')] : [line('loss', 'loss')],
    { yLabel: val ? 'Loss' : 'Test loss', yMin: 0, markX });
  lineChart($('#chart-round-time'), per('seconds'), { yLabel: 'Round time (s)', yMin: 0 });
  lineChart($('#chart-chunk'), per('steps'), { yLabel: 'Chunk size (steps)', yMin: 0 });
}

function render() {
  if (!state) {
    $('#conn').textContent = connected ? 'live' : 'connecting…';
    return;
  }
  renderHeader();
  renderDevices();
  renderFeed();
  renderCharts();
  live.render(state);
}

$('#stop').addEventListener('click', () => {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  const force = $('#stop').dataset.force === 'true';
  if (force && !confirm('Force stop now? The current round is abandoned and no final checkpoint is written.')) return;
  ws.send(JSON.stringify({ type: 'stop', force }));
});
const send = (msg) => { if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg)); };
$('#new-run').addEventListener('click', () => {
  if (state?.run.state !== 'done' && !confirm('Stop this run after the current round and start a new one?')) return;
  send({ type: 'new_run' });
  restartSent = state?.run.state === 'done'; // mid-run the button stays usable until the run ends
  schedule();
});
$('#continue').addEventListener('click', () => {
  const box = $('#more-rounds');
  const rounds = Number(box.value);
  if (!Number.isInteger(rounds) || rounds < 1 || rounds > 100000) {
    box.setCustomValidity('Enter a whole number of rounds from 1 to 100000.');
    box.reportValidity();
    return;
  }
  box.setCustomValidity('');
  send({ type: 'continue', rounds });
  restartSent = true;
  schedule();
});
$('#set-min-devices').addEventListener('click', () => {
  const box = $('#min-devices');
  const value = Number(box.value);
  if (!Number.isInteger(value) || value < 1 || value > 1000) {
    box.setCustomValidity('Enter a whole number of devices from 1 to 1000.');
    box.reportValidity();
    return;
  }
  box.setCustomValidity('');
  send({ type: 'min_devices', value });
  neededTyped = state?.run.state === 'done'; // mid-run the host's min_devices event confirms it; once done it applies to the next run
  schedule();
});
$('#min-devices').addEventListener('input', () => { neededTyped = true; $('#min-devices').setCustomValidity(''); });
$('#more-rounds').addEventListener('input', () => { roundsTyped = true; $('#more-rounds').setCustomValidity(''); });
$('#join-qr').addEventListener('error', () => { $('#join-qr').hidden = true; });
setInterval(() => { if (state && state.run.endedT == null) $('#run-elapsed').textContent = elapsed(); }, 1000);
connect();
