// Pixels to metres, and boxes to clean 10 Hz trajectories. Mirrors geometry.py, kinematics.py and the end of video.py.
import { argmax, clip, gradient, interp, line, max, median, quantile, rint, solve } from './maths.js';

export const DT = 0.1, HZ = 10;
export const SIZE = { person: [0.5, 0.5], bicycle: [1.8, 0.6], motorcycle: [2, 0.8], car: [4.2, 1.8], bus: [11, 2.6], truck: [8, 2.5] };
const HEIGHT = { person: 1.65, car: 1.55, motorcycle: 1.45, bicycle: 1.5, bus: 3.1, truck: 2.7 };
const VEHICLE = new Set(['bicycle', 'car', 'motorcycle', 'bus', 'truck']);
const BLUR = 0.6, MAX_G = 11;

// ---------------------------------------------------------------- ground plane
export class Ground {
  constructor(H, source, horizon = null) { Object.assign(this, { H, source, horizon }); }
  at(x, y) { const H = this.H, w = H[2][0] * x + H[2][1] * y + H[2][2]; return [(H[0][0] * x + H[0][1] * y + H[0][2]) / w, (H[1][0] * x + H[1][1] * y + H[1][2]) / w]; }
  /** Worst-direction ground distance covered by one pixel. */
  blur(x, y) { const [a, b] = this.at(x, y), [c, d] = this.at(x + 1, y), [e, f] = this.at(x, y + 1); return Math.max(Math.hypot(c - a, d - b), Math.hypot(e - a, f - b)); }
}
export function fromMarked(P, width, length) {
  let area = 0; const turn = []; P.forEach((p, i) => { const q = P[(i + 1) % 4], r = P[(i + 2) % 4]; area += p[0] * q[1] - q[0] * p[1]; turn.push(Math.sign((q[0] - p[0]) * (r[1] - q[1]) - (q[1] - p[1]) * (r[0] - q[0]))); });
  if (Math.abs(turn[0] + turn[1] + turn[2] + turn[3]) < 4 || Math.abs(area) / 2 < 200) throw new Error('The four corners must form a simple box on the road. Try marking them again.');
  if (!(width >= 1 && width <= 60 && length >= 1 && length <= 300)) throw new Error('Width should be 1 to 60 metres and length 1 to 300 metres.');
  const D = [[0, length], [width, length], [width, 0], [0, 0]], A = [], b = [];
  P.forEach(([x, y], i) => { const [u, v] = D[i]; A.push([x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(u, v); });
  const h = solve(A, b); return new Ground([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]], 'marked');
}
function flat(B, W) { const s = B.length ? 1 / Math.max(median(B.map((b) => Math.max(b[2] - b[0], b[3] - b[1]))) / 4, 1e-3) : 40 / W; return new Ground([[s, 0, 0], [0, -s, 0], [0, 0, 1]], 'flat'); }
/** Box height grows linearly from the horizon down. The slope of that line gives the camera height. */
export function calibrate(obs, W, H) {
  const B = [], h = []; for (const o of obs) { const n = o.t.length, m = Math.min(n, 12); for (let i = 0; i < m; i++) { B.push(o.box[m < 2 ? 0 : i === m - 1 ? n - 1 : Math.trunc(i * ((n - 1) / (m - 1)))]); h.push(HEIGHT[o.cls]); } }
  if (B.length < 12) return flat(B, W);
  const ok = B.map((b, i) => i).filter((i) => B[i][1] > 3 && B[i][3] < H - 3 && B[i][0] > 3 && B[i][2] < W - 3), bx = ok.map((i) => B[i]), y = bx.map((b) => b[3]), r = ok.map((i) => (B[i][3] - B[i][1]) / h[i]);
  if (y.length < 12 || max(y) + max(y.map((v) => -v)) < 0.12 * H) return flat(bx, W);
  let [s, c] = line(y, r); for (let k = 0; k < 12; k++) [s, c] = line(y, r, r.map((v, i) => 1 / Math.max(Math.abs(v - (s * y[i] + c)), 0.3)));
  const hz = s > 1e-6 ? -c / s : -Infinity; if (s * H < 0.35 * median(r) || hz > quantile(y, 0.03) - 2 || hz < -4 * H) return flat(bx, W);
  const cam = 1 / s, f = 0.98 * W; return new Ground([[cam, 0, -cam * W / 2], [0, 0, f * cam], [0, 1, -hz]], 'estimated', hz);
}

// ---------------------------------------------------------------- smoothing
/** Gaussian-weighted local straight-line fit: value and slope at each output time. */
function localLinear(t, cols, out, width, weight) {
  const V = cols.map(() => new Float64Array(out.length)), S = cols.map(() => new Float64Array(out.length)), n = t.length, y0 = new Float64Array(cols.length), y1 = new Float64Array(cols.length);
  for (let i = 0; i < out.length; i++) {
    let s0 = 0, s1 = 0, s2 = 0; y0.fill(0); y1.fill(0);
    for (let j = 0; j < n; j++) { const d = t[j] - out[i], w = (Math.exp(-0.5 * (d / width) ** 2) + 1e-12) * (weight ? weight[j] : 1); s0 += w; s1 += w * d; s2 += w * d * d; for (let c = 0; c < cols.length; c++) { y0[c] += w * cols[c][j]; y1[c] += w * d * cols[c][j]; } }
    const det = s0 * s2 - s1 * s1 + 1e-9; for (let c = 0; c < cols.length; c++) { V[c][i] = (s2 * y0[c] - s1 * y1[c]) / det; S[c][i] = (s0 * y1[c] - s1 * y0[c]) / det; }
  }
  return [V, S];
}
export class Track {
  constructor(id, cls, t, x, y, vx, vy, acc) { Object.assign(this, { id, cls, t, x, y, vx, vy, acc, n: t.length, quality: 1, parked: false }); this.speed = Float64Array.from(vx, (v, i) => Math.hypot(v, vy[i])); this.vehicle = VEHICLE.has(cls); this.tick = rint(t[0] / DT); }
}
export function buildTrack(id, cls, t, x, y, width = 0.28, weight = null) {
  const n = t.length; if (n < 5 || t[n - 1] - t[0] < 0.8) return null;
  const a = Math.ceil(t[0] / DT), b = Math.floor(t[n - 1] / DT); if (b - a + 1 < 8) return null;
  const g = Float64Array.from({ length: b - a + 1 }, (_, i) => (a + i) * DT), [P, V] = localLinear(t, [x, y], g, width, weight), sp = Float64Array.from(V[0], (v, i) => Math.hypot(v, V[1][i]));
  return new Track(id, cls, g, P[0], P[1], V[0], V[1], localLinear(g, [sp], g, 0.22)[1][0]);
}

/** Rejoin a vehicle that was lost for a moment and came back with a new id. */
function stitch(T, gapMax = 2.5) {
  const kind = (k) => (k.cls === 'person' ? 'p' : k.cls === 'bicycle' || k.cls === 'motorcycle' ? '2' : '4'), avg = (a, i, j) => { let s = 0; for (let k = i; k < j; k++) s += a[k]; return s / (j - i); };
  const head = T.map((k) => { const m = Math.min(6, k.n); return [avg(k.vx, 0, m), avg(k.vy, 0, m)]; }), tail = T.map((k) => { const m = Math.max(0, k.n - 6); return [avg(k.vx, m, k.n), avg(k.vy, m, k.n)]; }), pairs = [];
  T.forEach((a, i) => T.forEach((b, j) => {
    const gap = b.t[0] - a.t[a.n - 1]; if (i === j || !(gap > 0 && gap <= gapMax) || kind(a) !== kind(b)) return; const va = tail[i], vb = head[j];
    const miss = Math.hypot(a.x[a.n - 1] + ((va[0] + vb[0]) / 2) * gap - b.x[0], a.y[a.n - 1] + ((va[1] + vb[1]) / 2) * gap - b.y[0]);
    if (miss < 1.2 + 0.9 * gap && Math.hypot(va[0] - vb[0], va[1] - vb[1]) < 2.5 + 3 * gap) pairs.push([miss + gap, a.id, b.id]);
  }));
  pairs.sort((p, q) => p[0] - q[0] || p[1] - q[1] || p[2] - q[2]); const after = new Map(), before = new Map(), by = new Map(T.map((k) => [k.id, k])), out = [];
  for (const [, a, b] of pairs) if (!after.has(a) && !before.has(b)) { after.set(a, b); before.set(b, a); }
  for (const k of T) { if (before.has(k.id)) continue; const chain = [k]; let i = k.id; while (after.has(i)) { i = after.get(i); chain.push(by.get(i)); } out.push(chain.length === 1 ? k : join(chain)); }
  return out;
}
function join(chain) {
  const cat = (f) => { const o = []; for (const c of chain) o.push(...c[f]); return o; }, t = cat('t'), a = rint(t[0] / DT), b = rint(t[t.length - 1] / DT), g = Float64Array.from({ length: b - a + 1 }, (_, i) => (a + i) * DT);
  const fill = (f) => { const v = cat(f); return Float64Array.from(g, (q) => interp(q, t, v)); }, votes = new Map(); for (const c of chain) votes.set(c.cls, (votes.get(c.cls) || 0) + c.n);
  let cls = null; for (const [c, v] of votes) if (cls === null || v > votes.get(cls)) cls = c;
  const k = new Track(chain[0].id, cls, g, fill('x'), fill('y'), fill('vx'), fill('vy'), fill('acc')); k.quality = chain.reduce((s, c) => s + c.quality * c.n, 0) / chain.reduce((s, c) => s + c.n, 0);
  const seen = chain.map((c) => c.obs).sort((p, q) => p.t[0] - q.t[0]); k.obs = { id: k.id, cls, t: seen.flatMap((o) => o.t), box: seen.flatMap((o) => o.box), score: seen.flatMap((o) => o.score) }; return k;
}

// ---------------------------------------------------------------- sightings to tracks
export function toTracks(obs, ground, W, H) {
  const out = []; let spare = obs.reduce((m, o) => Math.max(m, o.id), 0) + 1;
  for (const o of obs) for (const p of pieces(o, ground, W, H, 0)) { if (out.slice(-4).some((k) => k.id === p.id)) { p.id = spare++; p.obs = { ...p.obs, id: p.id }; } out.push(p); }
  return stitch(out);
}
/** An instant U-turn at 40 km/h means the tracker swapped two vehicles: cut there. */
function pieces(o, ground, W, H, depth) {
  const k = project(o, ground, W, H); if (!k) return [];
  if (depth < 3 && k.n > 24 && k.quality > 0.2) {
    const gx = gradient(k.vx, DT), gy = gradient(k.vy, DT), turn = Float64Array.from(gx, (v, i) => (i < 6 || i >= k.n - 6 ? 0 : Math.hypot(v, gy[i]))), j = argmax(turn);
    if (turn[j] > MAX_G) { const t = k.t[j], out = []; for (const f of [(v) => v < t - 0.15, (v) => v > t + 0.15]) { const ix = o.t.map((_, i) => i).filter((i) => f(o.t[i])); if (ix.length >= 5) out.push(...pieces({ id: o.id, cls: o.cls, t: ix.map((i) => o.t[i]), box: ix.map((i) => o.box[i]), score: ix.map((i) => o.score[i]) }, ground, W, H, depth + 1)); } return out; }
  }
  return [k];
}
function project(o, ground, W, H) {
  const n = o.t.length, m = Math.max(3, 0.01 * W), P = o.box.map((b) => [(b[0] + b[2]) / 2, ground.source === 'flat' ? (b[1] + b[3]) / 2 : b[3]]), cut = o.box.map((b) => b[0] < m || b[2] > W - m || b[3] > H - m || b[1] < m);
  const use = P.map((p) => ground.horizon === null || p[1] > ground.horizon + 0.02 * H); if (ground.horizon !== null && use.filter(Boolean).length < 5) return null;
  const mpp = P.map((p, i) => (use[i] ? ground.blur(...p) : Infinity)), all = Array.from({ length: n }, (_, i) => i);
  let good = all.filter((i) => use[i] && !cut[i] && mpp[i] < BLUR); if (good.length < 9) { good = all.filter((i) => use[i] && !cut[i]); if (good.length < 5) return null; }
  const keep = all.slice(good[0], good[good.length - 1] + 1).filter((i) => use[i]), px = median(keep.map((i) => Math.min(o.box[i][2] - o.box[i][0], o.box[i][3] - o.box[i][1]))), blur = median(keep.map((i) => mpp[i]));
  const G = keep.map((i) => ground.at(...P[i])), k = buildTrack(o.id, o.cls, keep.map((i) => o.t[i]), G.map((p) => p[0]), G.map((p) => p[1]), clip(0.28 + 0.9 * blur, 0.28, 0.75), keep.map((i) => o.score[i] * (cut[i] ? 0.1 : 1)));
  if (!k || max(k.speed) > 70) return null;
  k.quality = clip(1.25 - 1.6 * blur, 0, 1) * clip((px - 6) / 14, 0, 1); k.obs = o; return k;
}
