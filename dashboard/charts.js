// Small SVG line charts for the dashboard (no libraries: the page must work on a LAN without internet).
const NS = 'http://www.w3.org/2000/svg';
const W = 320, H = 150;

function el(name, attrs, text) {
  const e = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}

const fmt = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));

/**
 * Draw series into an <svg>, replacing what was there.
 * @param series [{name, points: [[x, y], ...], color?: CSS colour}] (x = round)
 * @param opts {yLabel, yMin?, yMax?, markX?: a round to mark with a dashed line (the best round)}
 */
export function lineChart(svg, series, { yLabel, yMin, yMax, markX } = {}) {
  svg.replaceChildren();
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.setAttribute('role', 'img');
  svg.setAttribute('aria-label', yLabel ?? 'chart');
  const pts = series.flatMap((s) => s.points);
  if (!pts.length) {
    svg.append(el('text', { x: W / 2, y: H / 2, class: 'chart-empty', 'text-anchor': 'middle' }, 'Waiting for the first round'));
    return;
  }
  const PAD = { l: 38, r: 8, t: series.length > 1 ? 24 : 8, b: 20 }; // room for the legend above the plot
  const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs, x0 + 1);
  let y0 = yMin ?? Math.min(...ys), y1 = yMax ?? Math.max(...ys);
  if (y1 - y0 < 1e-9) { y0 -= 0.5; y1 += 0.5; }
  const sx = (x) => PAD.l + ((x - x0) / (x1 - x0)) * (W - PAD.l - PAD.r);
  const sy = (y) => H - PAD.b - ((y - y0) / (y1 - y0)) * (H - PAD.t - PAD.b);

  svg.append(
    el('line', { x1: PAD.l, y1: H - PAD.b, x2: W - PAD.r, y2: H - PAD.b, class: 'chart-axis' }),
    el('line', { x1: PAD.l, y1: PAD.t, x2: PAD.l, y2: H - PAD.b, class: 'chart-axis' }),
    el('text', { x: PAD.l - 4, y: sy(y1) + 4, class: 'chart-tick', 'text-anchor': 'end' }, fmt(y1)),
    el('text', { x: PAD.l - 4, y: sy(y0), class: 'chart-tick', 'text-anchor': 'end' }, fmt(y0)),
    el('text', { x: PAD.l, y: H - 4, class: 'chart-tick' }, `round ${x0}`),
    el('text', { x: W - PAD.r, y: H - 4, class: 'chart-tick', 'text-anchor': 'end' }, `${x1}`),
  );
  if (markX != null && markX >= x0 && markX <= x1) {
    const mark = el('line', { x1: sx(markX), y1: PAD.t, x2: sx(markX), y2: H - PAD.b, class: 'chart-mark' });
    mark.append(el('title', {}, `best round ${markX}`));
    svg.append(mark);
  }
  series.forEach((s, i) => {
    if (!s.points.length) return;
    const color = s.color ?? `var(--series-${(i % 6) + 1})`;
    svg.append(el('polyline', { points: s.points.map(([x, y]) => `${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(' '),
      class: 'chart-line', style: `stroke: ${color}` }));
  });
  if (series.length > 1) {
    let x = PAD.l + 6;
    for (const [i, s] of series.entries()) {
      const color = s.color ?? `var(--series-${(i % 6) + 1})`;
      svg.append(el('rect', { x, y: 4, width: 8, height: 8, style: `fill: ${color}` }));
      const label = el('text', { x: x + 11, y: 12, class: 'chart-legend' }, s.name);
      svg.append(label);
      x += 18 + s.name.length * 6.2;
    }
  }
}
