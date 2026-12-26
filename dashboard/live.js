// Live map (build step 5d): the host and every device as a network map, packets moving along the spokes.
// The helpers at the top are pure (Node-tested); createLiveView draws them into an inline SVG.

/** Device positions on an ellipse around the host at the centre; the first device straight above it. */
export function layout(n, w, h) {
  const rx = 0.36 * w, ry = 0.34 * h;
  return Array.from({ length: n }, (_, i) => {
    const a = -Math.PI / 2 + (2 * Math.PI * i) / n;
    return { x: w / 2 + rx * Math.cos(a), y: h / 2 + ry * Math.sin(a) };
  });
}

/** The health dot: grey disconnected; red dropped or its latest check failed; amber slow last round; else green. */
export function health(d, targetSeconds) {
  if (!d.connected) return 'grey';
  if (d.status === 'dropped' || d.verify?.ok === false) return 'red';
  if (d.roundS != null && d.roundS > 1.5 * targetSeconds) return 'amber';
  return 'green';
}

/** The phase ring. Training progress is estimated from last round's time per step, on the host's clock (`now`). */
export function ring(d, round, now) {
  if (d.status === 'probing') return { kind: 'probing', progress: null };
  if (d.status === 'training') {
    const total = d.secPerStep == null || !d.steps ? null : d.steps * d.secPerStep;
    const progress = total == null || now == null || d.phaseT == null ? null
      : Math.min(1, Math.max(0, (now - d.phaseT) / total));
    return { kind: 'training', progress };
  }
  if (d.uploadedRound === round && (d.status === 'uploading' || d.status === 'idle')) return { kind: 'uploaded', progress: null };
  return { kind: 'none', progress: null };
}

/** A short label for inside a device's circle: its GPU without the vendor prefix, else the vendor, else its name. */
export function gpuShort(d) {
  const desc = (d.gpu?.description ?? '').replace(/^(NVIDIA|AMD|Intel(\(R\))?|Apple)\s+(GeForce\s+|Radeon\s+)?/i, '');
  const s = desc || d.gpu?.vendor || d.name;
  return s.length > 10 ? `${s.slice(0, 9)}…` : s;
}

export function fmtBytes(n) {
  if (n < 1000) return `${n} B`;
  if (n < 1e6) return `${(n / 1000).toFixed(1)} KB`;
  return `${(n / 1e6).toFixed(1)} MB`;
}

/** The packet an event sends along a spoke, or null. */
export function packetFor(e) {
  switch (e.event) {
    case 'sent': return { device: e.device, dir: 'down', label: `↓ ${{ job: 'chunk', prefetch: 'prefetch', merge: 'merge' }[e.what] ?? 'probe'} · ${fmtBytes(e.wire_bytes ?? e.bytes)}`, small: false };
    case 'uploaded': return { device: e.device, dir: 'up', label: `↑ weights · ${fmtBytes(e.wire_bytes ?? e.bytes)}`, small: false };
    case 'probe': return { device: e.device, dir: 'up', label: '↑ probe result', small: true };
    default: return null;
  }
}

export function hostLabel(state) {
  const r = state.run.state;
  if (r === 'waiting' || r === 'paused') return 'waiting for devices';
  if (r === 'stopping' || r === 'done') return r;
  const h = state.host, back = h.of - h.waiting.size;
  switch (h.phase) {
    case 'probing': return `probing · ${back} of ${h.of} back`;
    case 'training': return `training · ${back} of ${h.of} back`;
    case 'averaging': return 'averaging and evaluating';
    case 'streaming': {
      const ds = [...state.devices.values()].filter((d) => d.connected);
      return `streaming · ${ds.filter((d) => d.status === 'training').length} of ${ds.length} training`;
    }
    case 'async': return `async · buffer ${h.buffered} of ${h.of}`;
    default: return 'between rounds';
  }
}

/** The map's aria-label. */
export function summary(state) {
  const ds = [...state.devices.values()];
  const list = ds.map((d) => `${d.name} ${d.connected === false ? 'disconnected' : d.status}`).join(', ');
  return `Host ${hostLabel(state)}. ${ds.length} device${ds.length === 1 ? '' : 's'}${ds.length ? `: ${list}` : ''}.`;
}

// ---- the view ----
const NS = 'http://www.w3.org/2000/svg';
const W = 900, H = 380, CX = W / 2, CY = H / 2, R = 34, CIRC = 2 * Math.PI * R;
const PACKET_MS = 800, FLASH_MS = 1200, TICK_MS = 250, DOT_SHIFT = 4, LABEL_SHIFT = 12;

function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs ?? {})) e.setAttribute(k, v);
  parent?.append(e);
  return e;
}

const s1 = (v) => (v == null ? '–' : v.toFixed(1));

/**
 * Draw the live map into `svg`. now() is the host-clock estimate in seconds (or null); render(state) redraws from the
 * dashboard state; pulse(event) animates a live event (never call it for the snapshot's history).
 */
export function createLiveView(svg, { now = () => null, reducedMotion = false } = {}) {
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.replaceChildren();
  const spokes = el('g', {}, svg);
  const host = el('g', { id: 'live-host' }, svg);
  el('rect', { x: CX - 80, y: CY - 32, width: 160, height: 64, rx: 10, class: 'host-box' }, host);
  el('text', { x: CX, y: CY - 8, class: 'host-title' }, host).textContent = 'HOST';
  const hostText = el('text', { x: CX, y: CY + 12, class: 'host-label' }, host);
  const nodeLayer = el('g', {}, svg), packetLayer = el('g', {}, svg), labelLayer = el('g', {}, svg);
  const totals = el('text', { id: 'live-totals', x: W - 12, y: 20 }, svg);

  let state = null, key = null, timer = 0, timerIsFrame = false;
  const nodes = new Map(); // device id -> its elements and position
  const packets = [];

  function build() {
    spokes.replaceChildren();
    nodeLayer.replaceChildren();
    for (const p of packets.splice(0)) { p.dot?.remove(); p.text?.remove(); }
    nodes.clear();
    const ids = [...state.devices.keys()];
    layout(ids.length, W, H).forEach((pos, i) => {
      const id = ids[i];
      const spoke = el('line', { class: 'spoke', 'data-device': id }, spokes);
      const g = el('g', { class: 'node', 'data-device': id }, nodeLayer);
      el('circle', { cx: pos.x, cy: pos.y, r: R, class: 'base' }, g);
      const ringEl = el('circle', { cx: pos.x, cy: pos.y, r: R, class: 'ring', transform: `rotate(-90 ${pos.x} ${pos.y})` }, g);
      const inner = el('text', { x: pos.x, y: pos.y - 2, class: 'inner' }, g);
      const sub = el('text', { x: pos.x, y: pos.y + 11, class: 'inner-sub' }, g);
      const dot = el('circle', { cx: pos.x + R * 0.72, cy: pos.y - R * 0.72, r: 6, class: 'health' }, g);
      // text on the side facing the host, so it stays inside the panel
      const left = pos.x > CX + 1;
      const tx = left ? pos.x - R - 10 : pos.x + R + 10;
      const lines = [-10, 4, 18].map((dy, k) => el('text', { x: tx, y: pos.y + dy, class: k ? 'line sub' : 'line',
        'text-anchor': left ? 'end' : 'start' }, g));
      // packets run from the host box's edge to the circle's edge
      const dx = pos.x - CX, dy = pos.y - CY, len = Math.hypot(dx, dy);
      const tHost = Math.min(dx ? 80 / Math.abs(dx) : Infinity, dy ? 32 / Math.abs(dy) : Infinity);
      const at = (f) => ({ x: CX + dx * f, y: CY + dy * f });
      const ends = [at(tHost), at(1 - R / len)]; // the spoke stops at the host box and the circle (Mac LAN test)
      Object.entries({ x1: ends[0].x, y1: ends[0].y, x2: ends[1].x, y2: ends[1].y }).forEach(([k, v]) => spoke.setAttribute(k, v));
      const normal = { x: -dy / len, y: dx / len }; // down traffic on one side of the spoke, up on the other
      nodes.set(id, { pos, spoke, g, ringEl, inner, sub, dot, lines, hostEdge: at(tHost), nodeEdge: at(1 - R / len), at,
        normal });
    });
  }

  function anyTraining() {
    for (const d of state.devices.values()) if (d.status === 'training') return true;
    return false;
  }

  function draw() {
    const t = now(), r = state.run, b = state.bytes;
    hostText.textContent = hostLabel(state);
    totals.textContent = `round ${r.round}  ↓ ${fmtBytes(b.roundDown)}  ↑ ${fmtBytes(b.roundUp)}     run  ↓ ${fmtBytes(b.runDown)}  ↑ ${fmtBytes(b.runUp)}`;
    totals.dataset.runDown = String(b.runDown);
    totals.dataset.runUp = String(b.runUp);
    for (const [id, n] of nodes) {
      const d = state.devices.get(id);
      const rg = ring(d, r.round, t);
      n.ringEl.dataset.kind = rg.kind;
      n.ringEl.classList.toggle('spin', rg.kind === 'training' && rg.progress == null);
      n.ringEl.setAttribute('stroke-dasharray', rg.kind === 'training'
        ? `${(CIRC * (rg.progress ?? 0.25)).toFixed(1)} ${CIRC.toFixed(1)}` : rg.kind === 'probing' ? '6 5' : 'none');
      n.dot.dataset.health = health(d, r.target_seconds);
      n.g.classList.toggle('gone', !d.connected);
      n.spoke.dataset.dropped = String(d.status === 'dropped');
      n.inner.textContent = gpuShort(d);
      n.sub.textContent = d.status === 'training' && d.steps ? `${d.steps.toLocaleString()} steps` : '';
      const phase = !d.connected ? 'disconnected' : rg.kind === 'uploaded' ? 'done this round' : d.status;
      n.lines[0].textContent = `${d.name} · ${phase}`;
      n.lines[1].textContent = d.roundS == null ? 'no round yet'
        : `last round ${s1(d.roundS)} s: GPU ${s1(d.gpuS)} · other ${s1(d.netS)}`;
      const v = d.verify;
      n.lines[2].textContent = v ? `${v.ok ? '✓' : '✗'} checked ${v.error == null ? 'NaN' : v.error.toExponential(1)}` : '';
      n.lines[2].classList.toggle('fail', v?.ok === false);
    }
    const ms = performance.now();
    for (let i = packets.length - 1; i >= 0; i--) {
      const p = packets[i], f = (ms - p.start) / PACKET_MS;
      if (f >= 1) {
        p.dot?.remove();
        p.text?.remove();
        p.node.spoke.classList.remove('active');
        packets.splice(i, 1);
        continue;
      }
      if (p.dot) {
        const a = p.dir === 'down' ? p.node.hostEdge : p.node.nodeEdge, z = p.dir === 'down' ? p.node.nodeEdge : p.node.hostEdge;
        const side = p.dir === 'down' ? DOT_SHIFT : -DOT_SHIFT;
        p.dot.setAttribute('cx', (a.x + (z.x - a.x) * f + p.node.normal.x * side).toFixed(1));
        p.dot.setAttribute('cy', (a.y + (z.y - a.y) * f + p.node.normal.y * side).toFixed(1));
      }
    }
    svg.setAttribute('aria-label', summary(state));
  }

  function schedule(frame) { // frames while packets fly; a slower tick while only a training ring moves
    if (timer && (timerIsFrame || !frame)) return;
    if (timer) clearTimeout(timer);
    timerIsFrame = frame;
    timer = frame ? requestAnimationFrame(tick) : setTimeout(tick, TICK_MS);
  }

  function next() {
    if (packets.length) schedule(true);
    else if (anyTraining()) schedule(false);
  }

  function tick() {
    timer = 0;
    draw();
    next();
  }

  return {
    render(s) {
      state = s;
      const k = [...s.devices.keys()].join('\n');
      if (k !== key) { key = k; build(); }
      draw();
      next();
    },
    pulse(e) {
      if (!state) return;
      if (e.event === 'verify' && e.ok === false) {
        const n = nodes.get(e.device);
        if (n) { n.g.classList.add('flash'); setTimeout(() => n.g.classList.remove('flash'), FLASH_MS); }
      }
      const p = packetFor(e);
      const node = p && nodes.get(p.device);
      if (!node) return; // not on the map (yet): nothing to animate
      for (const q of packets) { // one label per spoke and direction: the newest packet's (a round start sends several)
        if (q.node === node && q.dir === p.dir && q.text) { q.text.remove(); q.text = null; }
      }
      // the label sits beside the spoke's middle: down labels on one side, up labels on the other
      const side = p.dir === 'down' ? 1 : -1, n = node.normal, m = node.at(0.5);
      const nx = n.x * side, ny = n.y * side;
      const anchor = Math.abs(nx) < 0.3 ? 'middle' : nx > 0 ? 'start' : 'end';
      const text = el('text', { x: m.x + nx * LABEL_SHIFT, y: m.y + ny * LABEL_SHIFT + (ny > 0.3 ? 8 : ny < -0.3 ? 0 : 4),
        class: `packet-label ${p.dir}`, 'text-anchor': anchor }, labelLayer);
      text.textContent = p.label;
      const dot = reducedMotion ? null : el('circle', { r: p.small ? 3.5 : 6, class: `packet ${p.dir}`,
        cx: (p.dir === 'down' ? node.hostEdge : node.nodeEdge).x, cy: (p.dir === 'down' ? node.hostEdge : node.nodeEdge).y }, packetLayer);
      if (reducedMotion) node.spoke.classList.add('active');
      packets.push({ ...p, node, dot, text, start: performance.now() });
      schedule(true);
      // animation frames stop in background tabs (and some headless pages): this timer still clears the packet
      setTimeout(() => { if (state) { draw(); next(); } }, PACKET_MS + 50);
    },
  };
}
