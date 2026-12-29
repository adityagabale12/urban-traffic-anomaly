// From window scores to incidents a person can read. Mirrors incidents.py.
import { argmax, argmin, clip, max, mean, rint, sum } from './maths.js';
import { DT, SIZE } from './motion.js';
import { collect, pace, Scene } from './features.js';
import { JUDGES, LEARNED } from './judges.js';

const OTHER = 'unusual', MIN = { wrong_way: 1.6, stalled: 3, speeding: 0.8, hard_brake: 0.5, weaving: 2, [OTHER]: 2.4 };
const sorted = (a, ...keys) => a.map((e, i) => [e, i]).sort(([p, i], [q, j]) => { for (const k of keys) if (p[k] !== q[k]) return p[k] < q[k] ? -1 : 1; return i - j; }).map(([e]) => e);

function fromWindows(where, F, V, T) {
  const low = 0.55 * T, groups = new Map(), found = []; where.forEach((w, i) => { if (!groups.has(w.k.id)) groups.set(w.k.id, []); groups.get(w.k.id).push(i); });
  for (const idx of groups.values()) {
    const k = where[idx[0]].k, own = new Set(idx), best = new Map(), hot = idx.filter((i) => V[i].prob >= low), runs = [];
    for (const i of hot) best.set(i, 1 + argmax([1, 2, 3, 4, 5].map((c) => V[i].kinds[c] + 0.5 * ((own.has(i - 1) ? V[i - 1].kinds[c] : 0) + (own.has(i + 1) ? V[i + 1].kinds[c] : 0)))));
    let cur = []; for (const i of hot) { const p = cur.at(-1); if (cur.length && (where[i].a > where[p].b + 4 || best.get(i) !== best.get(p))) { runs.push(cur); cur = []; } cur.push(i); } if (cur.length) runs.push(cur);
    for (const run of runs) {
      const w = run.map((i) => V[i].prob), lasting = (where[run.at(-1)].b - where[run[0]].a) * DT >= 7 && mean(w) >= low + 0.04; if (max(w) < T && !lasting) continue;
      const kinds = LEARNED.map((_, c) => sum(run.map((i, n) => V[i].kinds[c] * w[n]))), c = 1 + argmax(kinds.slice(1)), kind = kinds[c] / sum(w) < 0.32 ? OTHER : LEARNED[c], [a, b] = trim(k, where[run[0]].a, where[run.at(-1)].b, kind);
      if (k.n < 12 && kind !== 'speeding') continue; if ((b - a) * DT < MIN[kind]) continue; if (run.length === 1 && kind !== 'hard_brake' && w[0] < T) continue;
      const top = run[argmax(w)], two = [...w].sort((p, q) => q - p).slice(0, 2), m = (where[top].a + where[top].b) >> 1, weak = run.some((i, n) => V[i].weak && w[n] >= T);
      found.push({ type: kind, track: k.id, cls: k.cls, start: k.t[a], end: k.t[b - 1], peak: k.t[m], confidence: weak ? 0.6 : mean(two), judges: Object.fromEntries(JUDGES.map((n, j) => [n, max(run.map((i) => V[i].judges[j]))])), features: F[top], at: [k.x[m], k.y[m]] });
    }
  }
  return oneBreakdown(join(found));
}
function trim(k, a, b, kind) {
  if (kind === 'stalled') { const slow = pace(k).map((v) => +(v < 0.5)); let p = -1, q = -1; for (let i = a; i < b; i++) if (slow[i]) { if (p < 0) p = i; q = i; } if (p >= 0) { a = p; b = q + 1; while (a > 0 && slow[a - 1]) a--; while (b < k.n && slow[b]) b++; } }
  if (kind === 'hard_brake') { const j = a + argmin(k.acc.subarray(a, b)); return [Math.max(j - 8, a), Math.min(j + 9, b)]; } return [a, b];
}
function join(found) {
  const out = []; for (const e of sorted(found, 'track', 'type', 'start')) { const p = out.at(-1); if (p && p.track === e.track && p.type === e.type && e.start - p.end < 3) { p.end = Math.max(p.end, e.end); if (e.confidence > p.confidence) Object.assign(p, { confidence: e.confidence, judges: e.judges, peak: e.peak, features: e.features }); } else out.push(e); } return out;
}
/** Everyone stuck behind a stalled car is stationary too: report the first one only. */
function oneBreakdown(found) {
  const out = [], st = found.filter((e) => e.type === 'stalled');
  for (const e of sorted(found, 'start')) { if (e.type === 'hard_brake' && st.some((p) => p.track === e.track && p.start - e.end > -1 && p.start - e.end < 4)) continue; if (e.type === 'stalled' && out.some((p) => p.type === 'stalled' && p.end > e.start && Math.hypot(p.at[0] - e.at[0], p.at[1] - e.at[1]) < 14)) continue; out.push(e); } return out;
}

// ---------------------------------------------------------------- between road users
export function nearMisses(tracks, horizon = 1.6) {
  const ticks = new Map(), hits = new Map(), put = (t, v) => { if (!ticks.has(t)) ticks.set(t, []); ticks.get(t).push(v); };
  for (const k of tracks) if (k.quality > 0.35) for (let j = 0; j < k.n; j += 2) { const t = k.tick + j; if (t % 2 === 0) put(t, [k, j]); else if (j + 1 < k.n) put(t + 1, [k, j + 1]); }
  for (const [tick, here] of ticks) for (let i = 0; i < here.length; i++) for (let q = i + 1; q < here.length; q++) {
    const [a, m] = here[i], [b, n] = here[q], px = b.x[n] - a.x[m], py = b.y[n] - a.y[m]; if (Math.hypot(px, py) >= 18) continue; const vx = b.vx[n] - a.vx[m], vy = b.vy[n] - a.vy[m], vv = vx * vx + vy * vy + 1e-6, sv = Math.sqrt(vv), tca = -(px * vx + py * vy) / vv; if (!(tca > 0.05 && tca < horizon && sv > 3.5)) continue;
    const sa = a.speed[m], sb = b.speed[n], miss = Math.hypot(px + vx * tca, py + vy * tca), nx = -vy / sv, ny = vx / sv, ext = (k, j, s) => { const ux = k.vx[j] / (s + 1e-6), uy = k.vy[j] / (s + 1e-6), [L, W] = SIZE[k.cls]; return (L / 2) * Math.abs(nx * ux + ny * uy) + (W / 2) * Math.abs(nx * uy - ny * ux); };
    if (miss >= (ext(a, m, sa) + ext(b, n, sb)) * 0.8 || (a.vx[m] * b.vx[n] + a.vy[m] * b.vy[n]) / (sa * sb + 1e-6) >= 0.8 || Math.max(sa, sb) <= 3 || sa <= (a.cls === 'person' ? 0.5 : 1.6) || sb <= (b.cls === 'person' ? 0.5 : 1.6)) continue;
    const key = `${a.id},${b.id}`; if (!hits.has(key)) hits.set(key, []); hits.get(key).push({ tick, tca, a, b });
  }
  const out = [];
  for (const h of hits.values()) {
    if (h.length < 3) continue; h.sort((p, q) => p.tick - q.tick); const { a, b } = h[0], worst = h.reduce((p, q) => (q.tca < p.tca ? q : p)), t0 = h[0].tick * DT, t1 = h.at(-1).tick * DT, [gap, react] = closest(a, b, t0, t1 + 2); if (gap > 2.5 || (gap > 0.8 && react < 2.5)) continue;
    const slow = max(a.speed) >= max(b.speed) ? b : a, soft = (k) => k.cls === 'person' || k.cls === 'bicycle', vul = soft(a) ? a : soft(b) ? b : slow, other = vul === a ? b : a, sure = clip(0.45 + 0.35 * (1 - worst.tca / horizon) + (0.1 * Math.min(h.length, 4)) / 2, 0, 0.97);
    out.push({ type: 'near_miss', track: other.id, other: vul.id, cls: other.cls, other_cls: vul.cls, start: t0 - 0.6, end: t1 + 0.8, peak: worst.tick * DT, confidence: sure, ttc: worst.tca, gap, judges: { rules: sure }, features: null });
  }
  const res = []; for (const e of sorted(out, 'start')) { const p = res.find((q) => (q.track === e.track || q.track === e.other || q.other === e.track || q.other === e.other) && e.start - q.end < 4); if (!p) { res.push({ ...e, times: 1 }); continue; } const times = p.times + 1, end = Math.max(p.end, e.end), start = p.start; if (e.gap < p.gap || (e.gap === p.gap && e.ttc < p.ttc)) Object.assign(p, e); Object.assign(p, { times, start, end }); } return res;
}
function extent(k, i, ux, uy) { const s = k.speed[i] + 1e-6, vx = k.vx[i] / s, vy = k.vy[i] / s; return Math.min(SIZE[k.cls][0] / 2 / Math.max(Math.abs(ux * vx + uy * vy), 1e-3), SIZE[k.cls][1] / 2 / Math.max(Math.abs(ux * vy - uy * vx), 1e-3)); }
function closest(a, b, t0, t1) {
  let gap = 99, react = 0; for (let t = rint(Math.max(a.t[0], b.t[0], t0) / DT), z = rint(Math.min(a.t[a.n - 1], b.t[b.n - 1], t1) / DT); t <= z; t++) { const i = t - a.tick, j = t - b.tick; if (i < 0 || j < 0 || i >= a.n || j >= b.n) continue; const dx = b.x[j] - a.x[i], dy = b.y[j] - a.y[i], d = Math.hypot(dx, dy) + 1e-6; gap = Math.min(gap, d - extent(a, i, dx / d, dy / d) - extent(b, j, dx / d, dy / d)); react = Math.max(react, -a.acc[i], -b.acc[j]); } return [Math.max(gap, 0), react];
}
function peopleOnRoad(scene) {
  const out = [];
  for (const k of scene.tracks) {
    if (k.cls !== 'person' || !scene.P.length || k.quality < 0.35) continue; const risky = [];
    for (let j = 0; j < k.n; j += 3) { if (new Set(scene.near(k.x[j], k.y[j], 1.2).map((q) => q.own)).size < 2) continue; for (const [i, q] of scene.now.get(k.tick + j) || []) { const o = scene.vehicles[i], rx = k.x[j] - o.x[q], ry = k.y[j] - o.y[q], sp = o.speed[q], ahead = (rx * o.vx[q] + ry * o.vy[q]) / (sp + 1e-6); if (sp > 3.5 && ahead > 0 && ahead < Math.min(3 * sp, 22) && Math.abs(ry * o.vx[q] - rx * o.vy[q]) / sp < 1.7) { risky.push([j, ahead / sp, o.id, o.cls]); break; } } }
    if (risky.length >= 4) { const [j, ttc, oid, ocls] = risky.reduce((p, q) => (q[1] < p[1] ? q : p)); if (ttc >= 2) continue; const sure = clip(0.4 + 0.08 * risky.length + 0.25 * (1 - ttc / 3), 0, 0.95); out.push({ type: 'person_on_road', track: k.id, other: oid, cls: 'person', other_cls: ocls, start: k.t[risky[0][0]], end: k.t[risky.at(-1)[0]], peak: k.t[j], confidence: sure, ttc, judges: { rules: sure }, features: null }); }
  }
  return out;
}
export async function find(tracks, ensemble, limit) {
  const scene = new Scene(tracks), { F, S, where } = collect(scene), V = where.length ? await ensemble.judge(F, S, limit, scene.straight) : [], ev = where.length ? fromWindows(where, F, V, ensemble.threshold) : [];
  return { events: sorted([...ev, ...nearMisses(tracks), ...peopleOnRoad(scene)], 'start'), scene, F, S, V };
}
