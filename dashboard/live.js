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

export function fmtBytes(n) {
  if (n < 1000) return `${n} B`;
  if (n < 1e6) return `${(n / 1000).toFixed(1)} KB`;
  return `${(n / 1e6).toFixed(1)} MB`;
}

/** The packet an event sends along a spoke, or null. */
export function packetFor(e) {
  switch (e.event) {
    case 'sent': return { device: e.device, dir: 'down', label: `↓ ${e.what === 'job' ? 'chunk' : 'probe'} · ${fmtBytes(e.bytes)}`, small: false };
    case 'uploaded': return { device: e.device, dir: 'up', label: `↑ weights · ${fmtBytes(e.bytes)}`, small: false };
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
    default: return 'between rounds';
  }
}

/** The map's aria-label. */
export function summary(state) {
  const ds = [...state.devices.values()];
  const list = ds.map((d) => `${d.name} ${d.connected === false ? 'disconnected' : d.status}`).join(', ');
  return `Host ${hostLabel(state)}. ${ds.length} device${ds.length === 1 ? '' : 's'}${ds.length ? `: ${list}` : ''}.`;
}
