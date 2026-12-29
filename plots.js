// A very small plotting library in the manner of printed journals: boxed axes, inward ticks, no decoration.

export const TYPE = {
  wrong_way: ['Wrong-way travel', '#D55E00', 'up'], stalled: ['Stationary vehicle', '#0072B2', 'square'], speeding: ['Excess speed', '#CC79A7', 'diamond'],
  hard_brake: ['Harsh braking', '#B87A00', 'down'], weaving: ['Weaving', '#009E73', 'plus'], near_miss: ['Conflict (TTC)', '#B00020', 'cross'],
  person_on_road: ['Pedestrian in carriageway', '#4B3F9E', 'circle'], unusual: ['Unclassified anomaly', '#555B64', 'ring'],
};
const f1 = (v) => (Math.abs(v) < 1e-9 ? '0' : String(+v.toFixed(2)));

export function mark(type, x, y, r = 5.5) {
  const [, c, s] = TYPE[type] || TYPE.unusual, q = r * 0.92;
  const d = { up: `M${x} ${y - r}L${x + r} ${y + q}H${x - r}Z`, down: `M${x} ${y + r}L${x + r} ${y - q}H${x - r}Z`, square: `M${x - q} ${y - q}h${2 * q}v${2 * q}h${-2 * q}Z`, diamond: `M${x} ${y - r * 1.15}L${x + r} ${y}L${x} ${y + r * 1.15}L${x - r} ${y}Z` }[s];
  if (d) return `<path d="${d}" fill="${c}" stroke="#fff" stroke-width=".8"/>`;
  if (s === 'circle' || s === 'ring') return `<circle cx="${x}" cy="${y}" r="${q}" fill="${s === 'ring' ? '#fff' : c}" stroke="${s === 'ring' ? c : '#fff'}" stroke-width="${s === 'ring' ? 2 : 0.8}"/>`;
  const a = s === 'plus' ? `M${x - r} ${y}H${x + r}M${x} ${y - r}V${y + r}` : `M${x - q} ${y - q}L${x + q} ${y + q}M${x + q} ${y - q}L${x - q} ${y + q}`;
  return `<path d="${a}" stroke="${c}" stroke-width="2.8" fill="none"/>`;
}
export const glyph = (type) => `<svg class="glyph" width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">${mark(type, 7, 7, 5.5)}</svg>`;

export function ticks(lo, hi, n = 6) {
  const raw = (hi - lo) / n, p = 10 ** Math.floor(Math.log10(raw)), k = raw / p, s = (k < 1.5 ? 1 : k < 3.5 ? 2 : k < 7.5 ? 5 : 10) * p, out = [];
  for (let v = Math.ceil(lo / s - 1e-9) * s; v <= hi + s * 1e-6; v += s) out.push(+v.toFixed(10));
  return out;
}

/** Draws the frame and returns scales. spec: { x:[lo,hi], y:[lo,hi], xl, yl, h, xt, yt, grid } */
export function frame(svg, spec) {
  const w = svg.clientWidth || 600, h = spec.h, m = { l: spec.left ?? 52, r: 10, t: spec.top ?? 8, b: 42 };
  svg.setAttribute('viewBox', `0 0 ${w} ${h}`); svg.setAttribute('height', h);
  const X = (v) => m.l + ((v - spec.x[0]) / (spec.x[1] - spec.x[0])) * (w - m.l - m.r), Y = (v) => h - m.b - ((v - spec.y[0]) / (spec.y[1] - spec.y[0])) * (h - m.t - m.b);
  const xs = spec.xt || ticks(...spec.x, Math.max(3, Math.min(10, w / 90))).map((v) => [v, f1(v)]), ys = spec.yt || ticks(...spec.y, Math.max(2, Math.min(7, h / 45))).map((v) => [v, f1(v)]);
  const L = m.l, R = w - m.r, T = m.t, B = h - m.b;
  const grid = spec.grid ? ys.map(([v]) => `<path class="grid" d="M${L} ${Y(v)}H${R}"/>`).join('') : '';
  const axes = `<path class="ax" d="M${L} ${T}H${R}V${B}H${L}Z"/>`
    + xs.map(([v, t]) => `<path class="ax" d="M${X(v)} ${B}v-5M${X(v)} ${T}v5"/><text x="${X(v)}" y="${B + 16}" text-anchor="middle">${t}</text>`).join('')
    + ys.map(([v, t]) => `<path class="ax" d="M${L} ${Y(v)}h5M${R} ${Y(v)}h-5"/><text x="${L - 7}" y="${Y(v) + 4.5}" text-anchor="end">${t}</text>`).join('')
    + `<text x="${(L + R) / 2}" y="${h - 6}" text-anchor="middle">${spec.xl || ''}</text>`
    + (spec.yl ? `<text transform="translate(13 ${(T + B) / 2}) rotate(-90)" text-anchor="middle">${spec.yl}</text>` : '');
  return { X, Y, L, R, T, B, w, h, grid, axes, invX: (px) => spec.x[0] + ((px - L) / (R - L)) * (spec.x[1] - spec.x[0]) };
}

/** Redraw whenever the element changes width. */
export function live(svg, draw) {
  let last = 0;
  const ro = new ResizeObserver(() => { if (!svg.isConnected) { ro.disconnect(); return; } const w = svg.clientWidth; if (w && w !== last) { last = w; draw(); } });
  ro.observe(svg);
}
export const path = (pts) => pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join('');

/** Principal axis of motion, for the time-space diagram. */
export function axis(tracks) {
  let a = 0, b = 0;
  const mv = tracks.filter((k) => !k.parked && k.cls !== 'person' && k.quality > 0.25 && k.map.length > 6);
  for (const k of mv) { const n = k.map.length, dx = k.map[n - 2] - k.map[0], dy = k.map[n - 1] - k.map[1], L = Math.hypot(dx, dy); if (L < 5) continue; const t = 2 * Math.atan2(dy, dx); a += Math.cos(t); b += Math.sin(t); }
  const th = Math.atan2(b, a) / 2, u = [Math.cos(th), Math.sin(th)];
  const use = mv.filter((k) => { const n = k.map.length, dx = k.map[n - 2] - k.map[0], dy = k.map[n - 1] - k.map[1], L = Math.hypot(dx, dy); return L < 3 || Math.abs(dx * u[0] + dy * u[1]) / L > 0.85; });
  return { u, use, total: mv.length };
}
