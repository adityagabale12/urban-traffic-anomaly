// Each 3.2 s of motion, described against the other vehicles that used the same place. Mirrors features.py.
import { clip, detrend2, gradient, max, mean, median, min, quantile, rint, std } from './maths.js';
import { DT, SIZE } from './motion.js';

export const WIN = 32, HOP = 8, RADIUS = 3.5, NEAR = 1.5;
export const NAMES = ['speed_mean', 'speed_min', 'speed_max', 'speed_std', 'speed_vs_others', 'acc_min', 'acc_max', 'speed_drop', 'agree', 'oppose', 'n_agree', 'n_oppose', 'turn_total', 'yaw_abs', 'side_std', 'side_swing', 'still_share', 'still_seconds', 'stop_share', 'overtaken', 'flow_now', 'flow_count', 'lead_gap', 'lead_speed', 'cross', 'two_wheeler', 'heavy'];
export const I = Object.fromEntries(NAMES.map((n, i) => [n, i]));

/** Speed over a two-second baseline: a parked car's box jitters, it does not travel. */
export const pace = (k) => Float64Array.from(k.t, (_, i) => { const a = Math.max(i - 10, 0), b = Math.min(i + 10, k.n - 1); return Math.hypot(k.x[b] - k.x[a], k.y[b] - k.y[a]) / Math.max((b - a) * DT, DT); });

function headings(k, pc) {
  const hx = new Float64Array(k.n), hy = new Float64Array(k.n), good = []; for (let i = 0; i < k.n; i++) if (k.speed[i] > 0.8 && pc[i] > 0.5) good.push(i);
  if (!good.length) { const dx = k.x[k.n - 1] - k.x[0], dy = k.y[k.n - 1] - k.y[0], n = Math.hypot(dx, dy); hx.fill(n > 0.5 ? dx / n : 1); hy.fill(n > 0.5 ? dy / n : 0); return [hx, hy]; }
  let g = 0; for (let i = 0; i < k.n; i++) { while (g + 1 < good.length && good[g + 1] <= i) g++; const j = good[g]; hx[i] = k.vx[j] / k.speed[j]; hy[i] = k.vy[j] / k.speed[j]; } return [hx, hy];
}

export class Scene {
  constructor(tracks) {
    this.tracks = tracks; const V = (this.vehicles = tracks.filter((k) => k.vehicle)); this.index = new Map(V.map((k, i) => [k.id, i])); this.pace = new Map(tracks.map((k) => [k.id, pace(k)])); this.heading = new Map(tracks.map((k) => [k.id, headings(k, this.pace.get(k.id))]));
    const P = (this.P = []); this.cells = new Map(); this.now = new Map();
    V.forEach((k, i) => { const pc = this.pace.get(k.id); for (let j = 0; j < k.n; j += 4) { const q = { x: k.x[j], y: k.y[j], vx: k.vx[j], vy: k.vy[j], sp: k.speed[j], own: i, slow: pc[j] }, key = `${Math.floor(q.x / RADIUS)},${Math.floor(q.y / RADIUS)}`; P.push(q); if (!this.cells.has(key)) this.cells.set(key, []); this.cells.get(key).push(q); } for (let j = 0; j < k.n; j++) { const t = k.tick + j; if (!this.now.has(t)) this.now.set(t, []); this.now.get(t).push([i, j]); } });
    // 1 = all traffic along one axis (a street), near 0 = crossing traffic (a junction)
    let c = 0, s = 0, n = 0; for (const q of P) if (q.sp > 2 && V[q.own].quality > 0.3) { const a = 2 * Math.atan2(q.vy, q.vx); c += Math.cos(a); s += Math.sin(a); n++; } this.straight = n > 20 ? Math.hypot(c / n, s / n) : 0;
    const mv = P.filter((q) => q.sp > 2.5).map((q) => q.sp); this.typical = mv.length ? quantile(mv, 0.65) : 6;
  }
  /** Samples of any vehicle within r metres. */
  near(x, y, r) { const o = [], a = Math.floor((x - r) / RADIUS), b = Math.floor((x + r) / RADIUS), c = Math.floor((y - r) / RADIUS), d = Math.floor((y + r) / RADIUS); for (let i = a; i <= b; i++) for (let j = c; j <= d; j++) for (const q of this.cells.get(`${i},${j}`) || []) if (Math.hypot(q.x - x, q.y - y) <= r) o.push(q); return o; }
  spot(id, pts, dx, dy) {
    const out = { agree: 0, oppose: 0, cross: 0, same: null, opp: null, speed: this.typical, stop: 0 }, me = this.index.get(id) ?? -1, hit = new Set(); for (const [x, y] of pts) for (const q of this.near(x, y, RADIUS)) if (q.own !== me) hit.add(q); if (!hit.size) return out;
    const by = new Map(); for (const q of hit) { let o = by.get(q.own); if (!o) by.set(q.own, (o = { n: 0, ux: 0, uy: 0, ms: 0, slow: Infinity, d: Infinity })); if (q.sp > 1) { o.n++; o.ux += q.vx / q.sp; o.uy += q.vy / q.sp; o.ms += q.sp; } o.slow = Math.min(o.slow, q.slow); for (const [x, y] of pts) o.d = Math.min(o.d, Math.hypot(q.x - x, q.y - y)); }
    let vs = 0, st = 0; const all = [], S = [0, 0, 0], O = [0, 0, 0], sv = [];
    for (const o of by.values()) { const vote = Math.exp(-0.5 * (o.d / NEAR) ** 2); vs += vote; if (o.slow < 0.5) st += vote; if (!o.n) continue; const m = Math.hypot(o.ux, o.uy) + 1e-9, ux = o.ux / m, uy = o.uy / m, c = ux * dx + uy * dy, ms = o.ms / o.n; all.push(ms); if (c > 0.5) { out.agree += vote; S[0] += ux; S[1] += uy; S[2]++; sv.push(ms); } else if (c < -0.5) { out.oppose += vote; O[0] += ux; O[1] += uy; O[2]++; } else out.cross += vote; }
    out.stop = st / vs; if (S[2]) out.same = [S[0] / S[2], S[1] / S[2]]; if (O[2]) out.opp = [O[0] / O[2], O[1] / O[2]]; const ref = sv.length >= 2 ? sv : all; if (ref.length >= 2) out.speed = Math.max(quantile(ref, 0.8), 0.8 * this.typical); return out;
  }
  /** Vehicle ahead, and whether neighbours going our way are moving right now. */
  around(k, j, hx, hy) {
    let gap = 30, lead = 10, moving = 0, count = 0; const me = this.index.get(k.id) ?? -1;
    for (const [i, q] of this.now.get(k.tick + j) || []) { if (i === me) continue; const o = this.vehicles[i], rx = o.x[q] - k.x[j], ry = o.y[q] - k.y[j], ahead = rx * hx + ry * hy, off = Math.abs(ry * hx - rx * hy), sp = o.speed[q], [ox, oy] = this.heading.get(o.id); if (ahead > 0 && ahead < 30 && off < 1.9) { const g = ahead - (SIZE[k.cls][0] + SIZE[o.cls][0]) / 2; if (g < gap) { gap = Math.max(g, 0); lead = sp; } } if (Math.abs(ahead) < 25 && off < 9 && ox[q] * hx + oy[q] * hy > 0.5) { count++; if (sp > 2) moving++; } }
    return [gap, lead, count ? moving / count : 0, count];
  }
  /** In a queue nobody passes you. Around a stalled car everybody does. */
  overtaken(k, start, j, hx, hy) {
    const me = this.index.get(k.id) ?? -1, behind = new Set(), passed = new Set();
    for (let t = k.tick + start; t <= k.tick + j; t += 5) for (const [i, q] of this.now.get(t) || []) { if (i === me || passed.has(i)) continue; const o = this.vehicles[i], rx = o.x[q] - k.x[j], ry = o.y[q] - k.y[j], ahead = rx * hx + ry * hy; if (Math.abs(ahead) > 30 || Math.abs(ry * hx - rx * hy) > 8) continue; const [ox, oy] = this.heading.get(o.id); if (ahead < -1) behind.add(i); else if (ahead > 6 && behind.has(i) && o.speed[q] > 2.5 && ox[q] * hx + oy[q] * hy > 0.5) passed.add(i); }
    return passed.size;
  }
}

function unwrap(a) { let off = 0; for (let i = 1, p = a[0]; i < a.length; i++) { const v = a[i], d = v - p; p = v; if (Math.abs(d) >= Math.PI) { let m = ((((d + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) - Math.PI; if (m === -Math.PI && d > 0) m = Math.PI; off += m - d; } a[i] = v + off; } return a; }

/** All windows of all vehicles: features (n x 27), sequences (n x 32 x 6), and where each came from. */
export function collect(scene) {
  const F = [], S = [], where = [];
  for (const k of scene.vehicles) {
    const n = k.n; if (n < 9) continue; const [hx, hy] = scene.heading.get(k.id), ang = unwrap(Float64Array.from(hx, (v, i) => Math.atan2(hy[i], v))), yaw = gradient(ang).map((v) => v / DT), pc = scene.pace.get(k.id), run = new Float64Array(n); for (let i = 0; i < n; i++) run[i] = pc[i] < 0.4 ? (i ? run[i - 1] : 0) + DT : 0;
    const starts = []; for (let a = 0; a <= Math.max(n - WIN, 0); a += HOP) starts.push(a); if (n > WIN && starts.at(-1) !== n - WIN) starts.push(n - WIN);
    for (const a of starts) {
      const b = Math.min(a + WIN, n), L = b - a, mid = (a + b) >> 1, e = L >> 3; let dx = mean(hx.subarray(a, b)), dy = mean(hy.subarray(a, b)); const dn = Math.hypot(dx, dy) + 1e-9; dx /= dn; dy /= dn;
      const s = scene.spot(k.id, [a + e, mid, b - 1 - e].map((i) => [k.x[i], k.y[i]]), dx, dy), votes = Math.max(s.agree + s.oppose, 0.8); let [rx, ry] = s.oppose >= 1.2 && s.oppose > 2 * s.agree ? s.opp : s.agree >= 1 ? s.same : [dx, dy]; const rn = Math.hypot(rx, ry) + 1e-9; rx /= rn; ry /= rn;
      const tt = Float64Array.from({ length: L }, (_, i) => -1 + (2 * i) / (L - 1)), side = detrend2(tt, Float64Array.from(tt, (_, i) => (k.y[a + i] - k.y[mid]) * dx - (k.x[a + i] - k.x[mid]) * dy));
      const [gap, lead, flow, count] = scene.around(k, mid, dx, dy), v = k.speed.subarray(a, b), acc = k.acc.subarray(a, b), waited = rint(run[b - 1] / DT), passed = waited > 10 ? scene.overtaken(k, Math.max(b - 1 - Math.min(waited, 200), 0), b - 1, dx, dy) : 0;
      let peak = 0, drop = 0, ya = 0, still = 0; for (let i = 0; i < L; i++) { peak = Math.max(peak, v[i]); drop = Math.max(drop, peak - v[i]); if (v[i] > 1) ya += Math.abs(yaw[a + i]); if (pc[a + i] < 0.4) still++; }
      F.push(Float64Array.of(mean(v), min(v), max(v), std(v), max(v) / s.speed, min(acc), max(acc), drop, s.agree / votes, s.oppose / votes, Math.min(s.agree, 8), Math.min(s.oppose, 8), Math.abs(ang[b - 1] - ang[a]), ya / L, std(side), max(side) - min(side), still / L, Math.min(run[b - 1], 45), s.stop, Math.min(passed, 6), flow, Math.min(count, 8), gap, Math.min(lead, 20), Math.min(s.cross, 8), +(k.cls === 'bicycle' || k.cls === 'motorcycle'), +(k.cls === 'bus' || k.cls === 'truck')));
      const q = new Float32Array(WIN * 6); for (let w = 0; w < WIN; w++) { const i = L < WIN ? rint((w * (L - 1)) / (WIN - 1)) : w, j = a + i; [(k.vx[j] * rx + k.vy[j] * ry) / s.speed, (k.vy[j] * rx - k.vx[j] * ry) / s.speed, k.acc[j] / 3, v[i] > 1 ? yaw[j] : 0, side[i], v[i] / 10].forEach((z, c) => { q[w * 6 + c] = clip(z, -4, 4); }); }
      S.push(q); where.push({ k, a, b });
    }
  }
  return { F, S, where };
}
export { median };
