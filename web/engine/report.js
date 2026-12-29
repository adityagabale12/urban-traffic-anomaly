// Sightings in, everything the result page shows out. Mirrors analyse.py, insights.py and words.py.
import { argmin, clip, interp, max, mean, median, min, quantile, rint, round, searchLeft } from './maths.js';
import { calibrate, DT, fromMarked, HZ, SIZE, toTracks } from './motion.js';
import { I } from './features.js';
import { find } from './incidents.js';

const NAME = { car: 'car', motorcycle: 'two-wheeler', bicycle: 'bicycle', bus: 'bus', truck: 'truck', person: 'person' }, SOFT = new Set(['bicycle', 'motorcycle', 'person']);
const KIND = { near_miss: ['near miss', 'near misses'], wrong_way: ['wrong-side vehicle', 'wrong-side vehicles'], person_on_road: ['person walking in traffic', 'people walking in traffic'], stalled: ['vehicle stopped on the road', 'vehicles stopped on the road'], speeding: ['speeding vehicle', 'speeding vehicles'], weaving: ['vehicle zigzagging', 'vehicles zigzagging'], hard_brake: ['sudden braking', 'sudden brakings'], unusual: ['unusual movement', 'unusual movements'] };
const secs = (s) => { s = Math.max(1, rint(s)); return s === 1 ? '1 second' : s < 90 ? `${s} seconds` : `${rint(s / 60)} minutes`; };
function title(e) {
  const c = NAME[e.cls][0].toUpperCase() + NAME[e.cls].slice(1); if (e.type === 'near_miss') return `${c} and ${NAME[e.other_cls]} nearly collide`;
  return { wrong_way: `${c} on the wrong side`, stalled: `${c} stopped on the road`, speeding: `${c} speeding`, hard_brake: `${c} brakes suddenly`, weaving: `${c} zigzagging`, person_on_road: 'Person walking in traffic' }[e.type] || `${c} moving unusually`;
}
function headline(ev, seconds, n) {
  if (!n) return ['none', 'No moving traffic found in this video']; if (!ev.length) return ['clear', `Nothing dangerous seen in ${secs(seconds)}`];
  const p = Object.entries(KIND).map(([k, w]) => [ev.filter((e) => e.type === k).length, w]).filter(([m]) => m).map(([m, w]) => `${m} ${w[m === 1 ? 0 : 1]}`).slice(0, 3), t = p.length === 1 ? p[0] : `${p.slice(0, -1).join(', ')} and ${p.at(-1)}`;
  return [ev.some((e) => e.severity === 3) ? 'act' : 'watch', `${t[0].toUpperCase()}${t.slice(1)} in ${secs(seconds)}`];
}

// ---------------------------------------------------------------- the road itself
function markParked(T) { for (const k of T) k.parked = k.vehicle && k.n * DT > 4 && Math.hypot(quantile(k.x, 0.95) - quantile(k.x, 0.05), quantile(k.y, 0.95) - quantile(k.y, 0.05)) < 3; }
function flow(T, seconds) {
  const n = Math.max(Math.ceil(seconds), 1), B = Array.from({ length: n }, () => []), mv = [];
  for (const k of T) { if (!k.vehicle || k.parked) continue; const by = new Map(); for (let i = 0; i < k.n; i++) { const s = Math.floor(k.t[i]); if (k.speed[i] > 2.5) mv.push(k.speed[i]); if (s < n) { const q = by.get(s) || [0, 0]; q[0] += k.speed[i]; q[1]++; by.set(s, q); } } for (const [s, [a, b]] of by) B[s].push(a / b); }
  const free = mv.length ? quantile(mv, 0.65) : 8, state = B.map((b) => { if (!b.length) return 'empty'; const r = mean(b) / free; return r < 0.25 && b.length >= 4 ? 'jammed' : r < 0.55 && b.length >= 3 ? 'slow' : 'moving'; }), busy = state.filter((s) => s !== 'empty'), share = (f) => round(busy.filter(f).length / Math.max(busy.length, 1), 3);
  return { vehicles: B.map((b) => b.length), speed: B.map((b) => (b.length ? round(mean(b) * 3.6, 1) : null)), state, free_speed: round(free * 3.6, 1), share_slow: share((s) => s !== 'moving'), share_jammed: share((s) => s === 'jammed') };
}
function speeds(T, limit) {
  const v = T.filter((k) => k.vehicle && k.quality > 0.3 && !k.parked).map((k) => quantile(k.speed, 0.7) * 3.6).filter((x) => x > 5); if (v.length < 5) return null;
  const m = Math.ceil((max(v) + 10) / 10) - 1, hist = Array(m).fill(0); for (const x of v) hist[Math.min(Math.floor(x / 10), m - 1)]++;
  return { vehicles: v.length, median: round(median(v)), p85: round(quantile(v, 0.85)), top: round(max(v)), hist, bins: hist.map((_, i) => i * 10).concat(m * 10), ...(limit ? { over: v.filter((x) => x > limit * 1.05).length } : {}) };
}
/** How long would someone on foot wait for a safe gap at the busiest cross-section? */
function crossing(T, scene, seconds, walk = 1) {
  const V = T.filter((k) => k.vehicle && max(k.speed) > 3 && k.quality > 0.15); if (V.length < 6 || seconds < 20 || !scene.P.length) return null;
  const E = V.map((k) => { const x = k.x[k.n - 1] - k.x[0], y = k.y[k.n - 1] - k.y[0], l = Math.hypot(x, y); return [x / l, y / l, l]; }).filter((e) => e[2] > 8); if (E.length < 5) return null;
  let ax = 0, ay = 0; for (const [x, y] of E) { const s = Math.sign(x * E[0][0] + y * E[0][1]); ax += (x * s) / E.length; ay += (y * s) / E.length; } const m = Math.hypot(ax, ay); if (m < 0.8) return null; ax /= m; ay /= m;
  const S = V.map((k) => [Float64Array.from(k.x, (x, i) => x * ax + k.y[i] * ay), Float64Array.from(k.x, (x, i) => k.y[i] * ax - x * ay), k.t]), all = Float64Array.from(S.flatMap(([s]) => [...s])).sort(); let best = null;
  for (let q = 0; q < 9; q++) { const line = quantile(all, 0.2 + q * 0.075), c = []; for (const [s, d, t] of S) for (let i = 0; i + 1 < s.length; i++) if (Math.sign(s[i] - line) !== Math.sign(s[i + 1] - line)) { c.push([t[i], d[i]]); break; } if (!best || c.length > best.length) best = c; }
  if (best.length < 5) return null; const times = best.map((c) => c[0]).sort((a, b) => a - b), lat = best.map((c) => c[1]), width = clip(quantile(lat, 0.95) - quantile(lat, 0.05) + 3.2, 3.5, 30), need = width / walk + 1.5, next = [...times, seconds + need], grid = []; for (let g = 0; g < seconds - 1; g += 0.25) grid.push(g);
  const ok = grid.map((g) => next[searchLeft(next, g)] - g >= need), waits = []; let w = 0; for (let i = ok.length - 1; i >= 0; i--) { w = ok[i] ? 0 : w + 0.25; waits.push(w); } const safe = []; for (let i = 0; i < ok.length; i++) if (ok[i] && !ok[i - 1]) { let j = i; while (ok[j]) j++; safe.push([round(grid[i], 1), round(grid[Math.min(j, grid.length - 1)], 1)]); }
  return { safe, width: round(width, 1), need: round(need, 1), safe_share: round(ok.filter(Boolean).length / ok.length, 3), typical_wait: round(mean(waits), 1), longest_wait: round(max(waits), 1), per_minute: round((times.length / seconds) * 60, 1), gaps: safe.length };
}

// ---------------------------------------------------------------- one incident
function finish(e, by, scene, limit, seconds) {
  const k = by.get(e.track), f = e.features, j = argmin(Float64Array.from(k.t, (t) => Math.abs(t - e.peak))), v = Array.from(k.speed).filter((_, i) => k.t[i] >= e.start && k.t[i] <= e.end), kmh = (x) => rint(x * 3.6), F = { speed: kmh(v.length ? median(v) : k.speed[j]) }, T = e.type;
  if (T === 'wrong_way' && f) { const [hx, hy] = scene.heading.get(k.id), ids = new Set(scene.near(k.x[j], k.y[j], 3).map((q) => q.own)); F.others = [...ids].filter((i) => { const o = scene.vehicles[i], x = o.x[o.n - 1] - o.x[0], y = o.y[o.n - 1] - o.y[0], n = Math.hypot(x, y) + 1e-6; return o.id !== k.id && (x * hx[j] + y * hy[j]) / n < -0.5; }).length; F.agree = round(f[I.agree], 2); }
  else if (T === 'stalled' && f) { const a = searchLeft(k.t, e.start), b = searchLeft(k.t, e.end), [hx, hy] = scene.heading.get(k.id), h = Math.min(a, k.n - 1); F.overtaken = scene.overtaken(k, a, Math.min(b, k.n - 1), hx[h], hy[h]); F.cut = k.t[k.n - 1] > seconds - 1.5 || e.start < 1; }
  else if (T === 'speeding' && f) Object.assign(F, { speed: kmh(v.length ? quantile(v, 0.75) : max(k.speed)), usual: kmh(f[I.speed_max] / Math.max(f[I.speed_vs_others], 0.1)), limit });
  else if (T === 'hard_brake') Object.assign(F, { from: kmh(max(k.speed.subarray(Math.max(j - 12, 0), j + 3))), to: kmh(min(k.speed.subarray(j, Math.min(j + 14, k.n)))) });
  else if (T === 'weaving' && f) F.swing = round(f[I.side_swing], 1);
  else if (T === 'near_miss' || T === 'person_on_road') { F.ttc = Math.max(round(e.ttc, 1), 0.1); if (e.gap !== undefined) { F.gap = round(e.gap, 1); F.times = e.times || 1; } }
  const weak = SOFT.has(e.cls) || SOFT.has(e.other_cls), severity = { wrong_way: 3, near_miss: weak || (F.gap ?? 1) < 0.5 ? 3 : 2, person_on_road: 2, stalled: 2, speeding: limit && F.speed > 1.4 * limit ? 3 : 2, weaving: 2 }[T] || 1, at = (t) => round(clip(t, 0, seconds), 2);
  return { type: T, track: e.track, ...(e.other !== undefined ? { other: e.other, other_cls: e.other_cls } : {}), cls: e.cls, start: at(e.start), end: at(e.end), peak: at(e.peak), confidence: round(e.confidence, 3), judges: Object.fromEntries(Object.entries(e.judges).map(([n, s]) => [n, round(s, 3)])), facts: F, severity, title: title(e) };
}
/** Drop what the camera could not see well enough to accuse anybody of. */
function keep(ev, by, ground, limit) {
  let out = ev.filter((e) => {
    const k = by.get(e.track), F = e.facts; if (k.quality < 0.3) return false; if (e.type === 'stalled' && k.parked && (F.overtaken || 0) < 2) return false;
    if (e.type === 'hard_brake') { const o = k.obs, b = o.box[argmin(o.t.map((t) => Math.abs(t - e.peak)))]; if (F.from - F.to < 12 || ground.blur((b[0] + b[2]) / 2, b[3]) > 0.3) return false; }
    return !(e.type === 'speeding' && limit && ground.source !== 'marked' && F.speed < 1.25 * limit && F.speed < 1.45 * F.usual);
  });
  const fast = out.filter((e) => e.type === 'speeding').sort((a, b) => b.facts.speed - a.facts.speed); if (fast.length > 6) out = [...out.filter((e) => e.type !== 'speeding'), ...fast.slice(0, 6)];
  return out.sort((a, b) => a.start - b.start).map((e, i) => ({ ...e, id: i + 1 }));
}
const pack = (k) => { const c = [0, 1, 2, 3].map((q) => k.obs.box.map((b) => b[q])), box = [], map = []; for (let i = 0; i < k.n; i++) { for (const v of c) box.push(rint(interp(k.t[i], k.obs.t, v))); if (i % 2 === 0) map.push(round(k.x[i], 1), round(k.y[i], 1)); } return { id: k.id, cls: k.cls, tick: rint(k.t[0] * HZ), parked: k.parked, quality: round(k.quality, 2), box, speed: Array.from(k.speed, (s) => rint(s * 3.6)), map }; };

/** clip: { width, height, fps, seconds }. obs: what the tracker saw. */
export async function explain(clipInfo, obs, shake, ensemble, limit = null, marks = null) {
  const { width: W, height: H, fps, seconds } = clipInfo, ground = marks ? fromMarked(marks.corners, marks.width, marks.length) : calibrate(obs, W, H), T = toTracks(obs, ground, W, H); markParked(T);
  const { events, scene } = await find(T, ensemble, limit), by = new Map(T.map((k) => [k.id, k])), incidents = keep(events.map((e) => finish(e, by, scene, limit, seconds)), by, ground, limit), live = T.filter((k) => !k.parked), moving = live.filter((k) => k.vehicle).length, [level, head] = headline(incidents, seconds, moving), notes = [];
  if (shake > 1.5) notes.push('The camera moves in this video. Speeds and directions can be wrong. A fixed or steady camera works best.');
  if (ground.source === 'flat') notes.push('The camera looks straight down or shows too few vehicles, so distances use one average scale.');
  if (seconds < 20) notes.push('Short clip. With fewer vehicles to compare against, unusual driving is harder to spot.'); else if (moving < 6) notes.push('Very little traffic in view, so there is not much to compare each vehicle against.');
  const counts = {}; for (const c of Object.keys(SIZE)) { const n = live.filter((k) => k.cls === c).length; if (n) counts[c] = n; }
  return { clip: { width: W, height: H, fps: round(fps, 3), seconds: round(seconds, 2) }, level, headline: head, limit, notes, road: { source: ground.source, marks, shake: round(shake, 2), horizon: ground.horizon === null ? null : round(ground.horizon), height: ground.source === 'estimated' ? round(ground.H[0][0] / ground.H[2][1], 2) : null }, model: { threshold: ensemble.threshold, weights: ensemble.m.coef.map((c) => round(c, 2)), bias: round(ensemble.m.bias, 2) }, counts, parked: T.length - live.length, incidents, flow: flow(T, seconds), speed: speeds(T, limit), crossing: crossing(T, scene, seconds), tracks: T.map(pack) };
}
