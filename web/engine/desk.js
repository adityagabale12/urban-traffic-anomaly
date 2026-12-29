// The website's stand-in for the Python server: same questions, answered inside the visitor's own browser.
import { evidence, poster, Reader } from './reader.js';

const MAX_MIN = 10, jobs = new Map(), urls = new Map(), kept = new Map(), state = { list: null, live: null, running: null };

// ---------------------------------------------------------------- storage: IndexedDB, or memory when the browser refuses
let base; const db = () => (base ??= new Promise((ok) => { try { const q = indexedDB.open('traffic-anomaly-lab', 1); q.onupgradeneeded = () => q.result.createObjectStore('kv'); q.onsuccess = () => ok(q.result); q.onerror = q.onblocked = () => ok(null); } catch { ok(null); } }));
const tx = async (mode, f) => { const d = await db(); if (!d) throw new Error('no storage'); return new Promise((ok, no) => { const t = d.transaction('kv', mode), q = f(t.objectStore('kv')); t.oncomplete = () => ok(q?.result); t.onerror = t.onabort = () => no(t.error); }); };
const read = async (k) => kept.get(k) ?? (await tx('readonly', (s) => s.get(k)).catch(() => undefined));
const write = async (k, v) => { try { await tx('readwrite', (s) => s.put(v, k)); kept.delete(k); } catch { kept.set(k, v); } };
const range = (id) => IDBKeyRange.bound(`${id}/`, `${id}/\uffff`);

async function list() {
  if (!state.list) state.list = (async () => {
    const all = (await tx('readonly', (s) => s.getAll(IDBKeyRange.bound('check:', 'check:\uffff'))).catch(() => [])) || [], busy = (await navigator.locks?.query().catch(() => null))?.held?.some((l) => l.name === 'traffic-anomaly-lab');
    for (const c of all) if ((c.status === 'waiting' || c.status === 'working') && !busy) { Object.assign(c, { status: 'failed', error: 'The page was closed before this analysis finished. Add the recording again.' }); write(`check:${c.id}`, c); } return new Map(all.map((c) => [c.id, c]));
  })(); return state.list;
}
const save = async (c) => { (await list()).set(c.id, c); await write(`check:${c.id}`, c); };

export const checks = async () => [...(await list()).values()].sort((a, b) => b.created - a.created).map((c) => ({ ...c }));
export async function check(id) { const c = (await list()).get(id); if (!c) throw new Error('That recording is not in this browser. Analyses are stored only on the device where they were made.'); return { ...c }; }
async function hold(id, what) { const k = `${id}/${what}`; if (!urls.has(k)) { const b = await read(k); if (b) urls.set(k, URL.createObjectURL(b)); } }
const drop = (id, part = '') => { for (const [k, u] of urls) if (k.startsWith(`${id}/${part}`)) { URL.revokeObjectURL(u); urls.delete(k); } };
export const url = (id, what) => urls.get(`${id}/${what}`) || '';
export async function result(id) { const d = await read(`${id}/result`); if (!d) throw new Error('The result is no longer in this browser. Add the recording again.'); await Promise.all(['video', 'frame.jpg', ...d.incidents.map((e) => `shots/${e.id}.jpg`)].map((w) => hold(id, w))); return structuredClone(d); }
export async function feedback(id, n, correct) { const d = await read(`${id}/result`); d.incidents.find((e) => e.id === n).feedback = correct; await write(`${id}/result`, d); }
export async function remove(id) { jobs.get(id)?.abort(); jobs.delete(id); (await list()).delete(id); drop(id); for (const k of [...kept.keys()]) if (k === `check:${id}` || k.startsWith(`${id}/`)) kept.delete(k); await tx('readwrite', (s) => { s.delete(`check:${id}`); s.delete(range(id)); }).catch(() => {}); }
export async function verdicts() { const by = {}; for (const c of await checks()) if (c.status === 'done') for (const e of (await read(`${c.id}/result`))?.incidents || []) if (typeof e.feedback === 'boolean') { const q = (by[e.type] ??= { type: e.type, right: 0, total: 0 }); q.total++; q.right += +e.feedback; } return Object.values(by).sort((a, b) => b.total - a.total); }

// ---------------------------------------------------------------- the engine, one worker kept warm
let engine; const flags = new URLSearchParams(location.search);
class Engine {
  constructor() { this.w = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' }); this.wait = {}; this.hear = {}; this.w.onmessage = ({ data }) => { this.hear[data.type]?.(data); if (data.type === 'failed') { console.error(data.message); const e = new Error(data.plain ? data.message : 'The analysis stopped unexpectedly. Reload the page and try again, or use a shorter recording.'); for (const p of Object.values(this.wait)) p[1](e); this.wait = {}; } else if (this.wait[data.type]) { const [ok] = this.wait[data.type]; delete this.wait[data.type]; ok(data); } }; this.w.onerror = (e) => { console.error(e.message); for (const p of Object.values(this.wait)) p[1](new Error('The analysis engine could not start in this browser. Use a current version of Chrome, Edge, Firefox or Safari.')); this.wait = {}; engine = null; }; }
  tell(m, move = []) { this.w.postMessage(m, move); } ask(m, reply, move) { return new Promise((ok, no) => { this.wait[reply] = [ok, no]; this.tell(m, move); }); }
  load(f) { this.hear.loading = f; return (this.up ??= this.ask({ type: 'load', threads: +flags.get('threads') || Math.min(6, Math.max(1, Math.ceil((navigator.hardwareConcurrency || 2) * 0.6))), gpu: flags.get('gpu') ?? 'auto' }, 'ready')); }
}
const start = (f) => { engine ??= new Engine(); return engine.load(f).catch((e) => { engine = null; throw e; }); };

const awake = async () => { while (document.hidden) await new Promise((ok) => document.addEventListener('visibilitychange', ok, { once: true })); };

export async function upload(form, onProgress) {
  const file = form.get('file'), limit = +form.get('limit') || null; if (typeof DecompressionStream === 'undefined') throw new Error('This browser is too old to run the analysis. Use a current version of Chrome, Edge, Firefox or Safari.');
  onProgress(1); const r = await Reader.open(file); if (r.seconds > MAX_MIN * 60) { r.close(); throw new Error(`This video is over ${MAX_MIN} minutes. Trim it to the part you care about.`); } if (r.seconds < 2) { r.close(); throw new Error('This video is under 2 seconds, which is too short to compare vehicles.'); }
  const c = { id: Array.from(crypto.getRandomValues(new Uint8Array(5)), (b) => b.toString(16).padStart(2, '0')).join(''), place: form.get('place').trim().slice(0, 80) || 'My road', filmed: form.get('filmed') || '', limit_kmh: limit, created: Date.now(), status: 'waiting', progress: 0, seconds: r.seconds, kinds: {} };
  await save(c); const stop = new AbortController(); jobs.set(c.id, stop); const before = state.running; state.running = (async () => { await before; if (stop.signal.aborted) return r.close(); const go = () => work(c, r, file, stop); await (navigator.locks ? navigator.locks.request('traffic-anomaly-lab', go) : go()); })(); return { ...c };
}

async function work(c, r, file, stop) {
  let lock; const off = stop.signal, at = (p, stage) => Object.assign(c, { progress: p, stage });
  try {
    c.status = 'working'; at(0.01, 'Loading the models'); await save(c); try { lock = await navigator.wakeLock?.request('screen'); } catch { /* battery saver */ }
    await start(({ p, mb }) => { if (c.progress < 0.1) at(0.01 + 0.07 * p, `Downloading the models, ${Math.round(p * mb)} of ${Math.round(mb)} MB. This happens once.`); });
    at(0.08, 'Detection and tracking'); const run = c.id; engine.tell({ type: 'start', run }); let sent = 0, seen = 0, wake = null, dead = null, last = -1, prev = -1;
    engine.hear.failed = () => { dead = true; wake?.(); }; engine.hear.seen = (m) => { if (m.run !== run) return; seen++; last = m.t; c.backend = m.backend; at(0.08 + 0.82 * Math.min(m.t / r.seconds, 1), 'Detection and tracking'); paint(c.id, m); wake?.(); };
    const room = async (n) => { while (sent - seen > n && !dead && !off.aborted) await new Promise((ok) => { wake = ok; }); };
    const broken = engine.ask({ type: 'noop' }, 'never'); broken.catch(() => {});  // rejects if the worker reports a failure
    for (const t of r.times()) { if (off.aborted || c.enough || dead) break; if (document.hidden) { c.stage = 'Paused while this tab is in the background'; await awake(); } const f = await r.grab(t); if (f.t <= prev + 1e-4) continue; prev = f.t; sent++; engine.tell({ type: 'frame', ...f, w: r.w, h: r.h, scale: r.scale, W: r.W, H: r.H }, [f.buf]); await room(1); }
    await room(0); delete engine.wait.never; if (off.aborted) return; if (dead) await broken; if (!seen) throw new Error('No picture could be read from this video.');
    at(0.91, 'Trajectory analysis and scoring'); const clip = { width: r.W, height: r.H, fps: r.fps, seconds: c.enough ? last + 0.1 : r.seconds }, { obs, shake, result } = await engine.ask({ type: 'finish', clip, limit: c.limit_kmh }, 'done'); if (off.aborted) return;
    at(0.95, 'Extracting event frames'); await write(`${c.id}/obs`, { clip, obs, shake }); await write(`${c.id}/video`, file); await write(`${c.id}/frame.jpg`, await poster(r)); await settle(c, r, result);
  } catch (e) { if (!off.aborted) { console.error(e); Object.assign(c, { status: 'failed', error: e.message }); await save(c); } } finally { r.close(); lock?.release().catch(() => {}); jobs.delete(c.id); if (state.live?.id === c.id) state.live = null; }
}
async function settle(c, r, result) {
  await tx('readwrite', (s) => s.delete(IDBKeyRange.bound(`${c.id}/shots/`, `${c.id}/shots/\uffff`))).catch(() => {}); drop(c.id, 'shots/'); for (const e of result.incidents) await write(`${c.id}/shots/${e.id}.jpg`, await evidence(r, result, e)); await write(`${c.id}/result`, result);
  const kinds = {}; for (const e of result.incidents) kinds[e.type] = (kinds[e.type] || 0) + 1; Object.assign(c, { status: 'done', progress: 1, error: null, stage: '', seconds: result.clip.seconds, level: result.level, headline: result.headline, kinds, vehicles: Object.entries(result.counts).reduce((a, [k, n]) => a + (k === 'person' ? 0 : n), 0), limit_kmh: result.limit }); await save(c);
}
export async function adjust(id, { limit, marks }) {
  await state.running; const c = (await list()).get(id), saved = await read(`${id}/obs`), file = await read(`${id}/video`); if (!saved || !file) throw new Error('The recording is no longer in this browser. Add it again.'); await start(() => {}); const { result: out } = await engine.ask({ type: 'explain', ...saved, limit, marks }, 'done'), r = await Reader.open(file); try { await settle(c, r, out); } finally { r.close(); } return result(id);
}
/** Finish now, with what has been read so far. */
export async function enough(id) { const c = (await list()).get(id); if (c) c.enough = true; }

// ---------------------------------------------------------------- live picture while it works
export const watch = (id, canvas) => { state.live = { id, canvas }; };
function paint(id, m) {
  const v = state.live; if (v?.id !== id || !v.canvas.isConnected) return; const { canvas: q } = v, c = q.getContext('2d'); if (q.width !== m.w || q.height !== m.h) { q.width = m.w; q.height = m.h; } c.putImageData(new ImageData(new Uint8ClampedArray(m.buf), m.w, m.h), 0, 0); c.font = '600 12px Plex, sans-serif'; c.textBaseline = 'bottom';
  for (const { id: n, box: b } of m.boxes) { for (const [w, col] of [[3, 'rgba(0,0,0,.6)'], [1.4, '#fff']]) { c.lineWidth = w; c.strokeStyle = col; c.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]); } c.strokeStyle = 'rgba(0,0,0,.7)'; c.lineWidth = 3; c.strokeText(n, b[0], b[1] - 1); c.fillStyle = '#fff'; c.fillText(n, b[0], b[1] - 1); }
}
addEventListener('beforeunload', (e) => { if (jobs.size) e.preventDefault(); });
