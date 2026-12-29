// Boxes from the network, and one identity per road user. Mirrors detector.py and tracker.py.
import { assign, clip } from './maths.js';

export const COCO = { 0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck' };
const IDS = [0, 1, 2, 3, 5, 7];
export const iou = (a, b) => { const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]); if (w <= 0 || h <= 0) return 0; const s = w * h; return s / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - s + 1e-9); };

/** out: raw YOLOv8 output, laid out [4 + 80, anchors]. Returns [{ box, score, cls }] in source pixels. */
export function decode(out, n, scale, W, H, conf = 0.12, thr = 0.6) {
  const cand = [];
  for (let i = 0; i < n; i++) {
    let s = 0, c = 0; for (const id of IDS) { const v = out[(4 + id) * n + i]; if (v > s) { s = v; c = id; } }
    if (s <= conf) continue;
    const x = out[i], y = out[n + i], w = out[2 * n + i], h = out[3 * n + i]; cand.push({ box: [x - w / 2, y - h / 2, x + w / 2, y + h / 2], score: s, cls: c, big: c === 2 || c === 5 || c === 7 });
  }
  cand.sort((a, b) => b.score - a.score); const keep = [];
  for (const q of cand) if (!keep.some((k) => k.big === q.big && iou(k.box, q.box) > thr)) keep.push(q);
  return keep.map((q) => ({ box: q.box.map((v, i) => clip(v / scale, 0, i % 2 ? H : W)), score: q.score, cls: q.cls }));
}

// The eight-state filter in tracker.py has no terms linking x, y, width and height, so it is four small ones.
class Tracklet {
  constructor(id, d, t) {
    this.id = id; const z = this.z(d.box); this.x = z; this.v = [0, 0, 0, 0]; const s = Math.max(z[3], 8);
    this.a = Array(4).fill((s * 0.1) ** 2); this.b = [0, 0, 0, 0]; this.c = Array(4).fill((s * 2) ** 2);
    this.hits = 1; this.last = t; this.votes = new Map([[d.cls, d.score]]); this.rows = [[t, ...d.box, d.score]];
  }
  z(b) { return [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]]; }
  predict(dt) {
    const s = Math.max(this.x[3], 8), k = s * s * dt * 10 * 0.35, q1 = 0.06 ** 2 * k, q2 = 0.9 ** 2 * k;
    for (let i = 0; i < 4; i++) { this.x[i] += this.v[i] * dt; const { a, b, c } = this; a[i] += 2 * dt * b[i] + dt * dt * c[i] + q1; b[i] += dt * c[i]; c[i] += q2; }
    this.x[2] = Math.max(this.x[2], 2); this.x[3] = Math.max(this.x[3], 2);
  }
  add(d, t) {
    const R = (0.05 * Math.max(this.x[3], 8) * (1.6 - Math.min(d.score, 1))) ** 2, z = this.z(d.box);
    for (let i = 0; i < 4; i++) { const S = this.a[i] + R, k0 = this.a[i] / S, k1 = this.b[i] / S, e = z[i] - this.x[i]; this.x[i] += k0 * e; this.v[i] += k1 * e; this.c[i] -= k1 * this.b[i]; this.a[i] -= k0 * this.a[i]; this.b[i] -= k0 * this.b[i]; }
    this.hits++; this.last = t; this.votes.set(d.cls, (this.votes.get(d.cls) || 0) + d.score); this.rows.push([t, ...d.box, d.score]);
  }
  get box() { const [x, y, w, h] = this.x; return [x - w / 2, y - h / 2, x + w / 2, y + h / 2]; }
  get cls() { let best = null, s = -1; for (const [c, v] of this.votes) if (v > s) { s = v; best = c; } return best; }
}
const group = (c) => (c === 0 ? 0 : c === 1 || c === 3 ? 1 : 2);

export class Tracker {
  constructor() { this.active = []; this.done = []; this.next = 1; this.t = null; }
  match(tracks, dets, floor) {
    if (!tracks.length || !dets.length) return [[], tracks, dets];
    const S = tracks.map((k) => { const p = k.box, g = group(k.cls), diag = Math.hypot(p[2] - p[0], p[3] - p[1]); return dets.map((d) => { if (group(d.cls) !== g) return -1; const dist = Math.hypot((p[0] + p[2] - d.box[0] - d.box[2]) / 2, (p[1] + p[3] - d.box[1] - d.box[3]) / 2); return Math.max(iou(p, d.box), 0.55 - (0.6 * dist) / (diag + 1e-6)); }); });
    const pairs = assign(S).filter(([r, c]) => S[r][c] >= floor), R = new Set(pairs.map((p) => p[0])), C = new Set(pairs.map((p) => p[1]));
    return [pairs.map(([r, c]) => [tracks[r], dets[c]]), tracks.filter((_, i) => !R.has(i)), dets.filter((_, i) => !C.has(i))];
  }
  step(t, dets) {
    const dt = this.t === null ? 0.1 : Math.max(t - this.t, 1e-3); this.t = t; for (const k of this.active) k.predict(dt);
    const [pairs, left, fresh] = this.match(this.active, dets.filter((d) => d.score >= 0.35), 0.18); for (const [k, d] of pairs) k.add(d, t);
    for (const [k, d] of this.match(left, dets.filter((d) => d.score < 0.35), 0.35)[0]) k.add(d, t);
    for (const d of fresh) if (d.score >= 0.45) this.active.push(new Tracklet(this.next++, d, t));
    const alive = []; for (const k of this.active) (t - k.last <= 1.2 ? alive : this.done).push(k); this.active = alive;
  }
  finish() { return dropRiders([...this.done, ...this.active].filter((k) => k.hits >= 5).sort((a, b) => a.id - b.id).map((k) => ({ id: k.id, cls: COCO[k.cls], t: k.rows.map((r) => r[0]), box: k.rows.map((r) => r.slice(1, 5)), score: k.rows.map((r) => r[5]) }))); }
}

/** YOLO sees a person and a motorcycle. A rider is not a pedestrian. */
function dropRiders(obs) {
  const bikes = obs.filter((o) => o.cls === 'motorcycle' || o.cls === 'bicycle').map((o) => new Map(o.t.map((t, i) => [t.toFixed(3), o.box[i]])));
  return obs.filter((o) => { if (o.cls !== 'person') return true; let n = 0; for (const B of bikes) o.t.forEach((t, i) => { const q = B.get(t.toFixed(3)), p = o.box[i]; if (q && (Math.min(p[2], q[2]) - Math.max(p[0], q[0])) / (p[2] - p[0] + 1e-6) > 0.5 && p[3] > q[1] && p[3] < q[3] + 0.15 * (q[3] - q[1])) n++; }); return n < 0.4 * o.t.length; });
}

/** Whole-picture shift between two small grey frames (Lucas-Kanade), in their pixels. */
export function shift(A, B, w, h) {
  let dx = 0, dy = 0;
  for (let it = 0; it < 4; it++) {
    let a = 0, b = 0, c = 0, p = 0, q = 0;
    for (let y = 6; y < h - 6; y += 2) for (let x = 6; x < w - 6; x += 2) {
      const i = y * w + x, gx = (A[i + 1] - A[i - 1]) / 2, gy = (A[i + w] - A[i - w]) / 2, X = clip(x + dx, 0, w - 2), Y = clip(y + dy, 0, h - 2), xi = X | 0, yi = Y | 0, fx = X - xi, fy = Y - yi, k = yi * w + xi;
      const v = (B[k] * (1 - fx) + B[k + 1] * fx) * (1 - fy) + (B[k + w] * (1 - fx) + B[k + w + 1] * fx) * fy, e = A[i] - v; if (Math.abs(e) > 40) continue; a += gx * gx; b += gx * gy; c += gy * gy; p += gx * e; q += gy * e;
    }
    const det = a * c - b * b; if (det < 1e-6) break; const ux = (c * p - b * q) / det, uy = (a * q - b * p) / det; dx += ux; dy += uy; if (Math.hypot(ux, uy) < 0.01) break;
  }
  return Math.hypot(dx, dy);
}
