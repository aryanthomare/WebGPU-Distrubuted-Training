// Device page: identity (kept in localStorage) and a status view. The agent and the GPU runtime run in worker.js.
import { keepAwake } from './awake.js';

const ID_KEY = 'wgdt-device-id';
const NAME_KEY = 'wgdt-device-name';
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* storage blocked: this tab keeps its own ID */ } },
};

let deviceId = store.get(ID_KEY);
if (!deviceId) {
  deviceId = crypto.randomUUID();
  store.set(ID_KEY, deviceId);
}
const platform = navigator.userAgentData?.platform || navigator.platform || 'unknown';
const nameInput = document.getElementById('name');
nameInput.value = store.get(NAME_KEY) || `Chrome on ${platform}`;

const $ = (id) => document.getElementById(id);
function show(id, text, cls = '') {
  $(id).textContent = text;
  $(id).className = cls;
}
function log(text) {
  const box = $('log');
  box.textContent = `${new Date().toLocaleTimeString()}  ${text}\n${box.textContent}`.slice(0, 20000);
}

const worker = new Worker('/device/agent/worker.js', { type: 'module' });
worker.onerror = (e) => show('conn', `worker failed: ${e.message}`, 'bad');
worker.onmessage = ({ data: s }) => {
  if (s.type === 'conn') { show('conn', s.text, s.text === 'connected' ? 'good' : ''); log(s.text); }
  else if (s.type === 'welcome') {
    if (s.accepted) log(`joined run ${s.run?.name}`);
    else { show('conn', `refused: ${s.reason}`, 'bad'); log(`refused: ${s.reason}`); }
  } else if (s.type === 'run_state') { show('run', s.state); show('round', String(s.round)); }
  else if (s.type === 'probe') { show('round', String(s.round)); show('probe', `loss ${s.loss.toFixed(4)} · ${s.gpu_ms.toFixed(1)} ms`); }
  else if (s.type === 'job') show('job', `${s.steps} steps · ${s.gpu_ms.toFixed(1)} ms · loss ${s.loss?.toFixed(4)}`);
  else if (s.type === 'error') log(`error (${s.code}): ${s.message}`);
  else if (s.type === 'upload_failed') log(`round ${s.round}: result not accepted (${s.message})`);
};
worker.postMessage({ type: 'start', deviceId, name: nameInput.value });

// keep the screen on so a phone's auto-lock doesn't drop it mid-round
const SCREEN_TEXT = {
  on: ['kept on. Keep this page open: training pauses if you leave it', 'good'],
  released: ['page hidden: training pauses until you come back', ''],
  'needs-tap': ['tap the button to keep the screen on', ''],
  unsupported: ["can't keep the screen on in this browser: turn off Auto-Lock yourself", 'bad'],
};
const awake = keepAwake({ onChange: (state) => {
  const [text, cls] = SCREEN_TEXT[state];
  show('screen', text, cls);
  $('screen').dataset.state = state;
  $('keep-awake').hidden = state !== 'needs-tap';
} });
$('keep-awake').addEventListener('click', () => awake.tap());
document.addEventListener('visibilitychange', () => log(document.visibilityState === 'visible'
  ? 'page visible again' : 'page hidden: this round may be dropped'));

nameInput.addEventListener('change', () => {
  const name = nameInput.value.trim();
  store.set(NAME_KEY, name);
  worker.postMessage({ type: 'name', name });
});
