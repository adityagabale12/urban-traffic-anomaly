// The whole analysis, off the page's own thread. Nothing here can send a video anywhere: pixels come in, boxes and numbers go out.
import { decode, shift, Tracker } from './vision.js';
import { Ensemble } from './judges.js';
import { explain } from './report.js';
import { median } from './maths.js';

let ort, net, spare, reserve, eager, judges, job, backend = '';
const say = (type, more = {}, move = []) => postMessage({ type, ...more }, move), here = (p) => new URL(p, import.meta.url).href;

/** Large files are shipped gzipped under a neutral name, so every static host serves them the same way. */
async function fetchAll(names) {
  const size = await (await fetch(here('./models/sizes.json'))).json(), total = names.reduce((a, n) => a + size[n], 0); let got = 0, last = 0;
  return Promise.all(names.map(async (n) => {
    const r = await fetch(here(`./models/${n}`)); if (!r.ok) throw new Error('The models could not be downloaded. Check your connection and try again.');
    const rd = r.body.getReader(), parts = []; for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length; if (got - last > 2e5) { last = got; say('loading', { p: Math.min(got / total, 1), mb: total / 1e6 }); } }
    const b = new Blob(parts), h = new Uint8Array(await b.slice(0, 2).arrayBuffer()); return h[0] === 31 && h[1] === 139 ? new Response(b.stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer() : b.arrayBuffer();
  }));
}

async function load({ threads, gpu }) {
  if (judges) return;
  let use = false; eager = gpu === 'force'; if (gpu && gpu !== 'off' && navigator.gpu) try { const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }); use = !!a && (eager || !(a.info?.isFallbackAdapter ?? a.isFallbackAdapter)); } catch { /* no usable graphics chip */ }
  const core = use ? 'ort-wasm-simd-threaded.asyncify' : 'ort-wasm-simd-threaded', [wasm, yolo, gru, bin, meta] = await fetchAll([use ? 'runtime-gpu.bin' : 'runtime.bin', 'yolov8n.bin', 'sequence.bin', 'trees.bin', 'ensemble.json']);
  ort = await import(use ? './vendor/ort.webgpu.min.mjs' : './vendor/ort.wasm.min.mjs'); Object.assign(ort.env.wasm, { wasmBinary: wasm, wasmPaths: { mjs: here(`./vendor/${core}.mjs`) }, numThreads: self.crossOriginIsolated ? threads : 1 }); ort.env.logLevel = 'error';
  const cpu = { executionProviders: ['wasm'], graphOptimizationLevel: 'all', logSeverityLevel: 3 }, g = await ort.InferenceSession.create(new Uint8Array(gru), cpu);
  net = await ort.InferenceSession.create(new Uint8Array(yolo), cpu); backend = `processor (${ort.env.wasm.numThreads} thread${ort.env.wasm.numThreads > 1 ? 's' : ''})`;
  if (use) try { spare = await ort.InferenceSession.create(new Uint8Array(yolo), { executionProviders: ['webgpu'], graphOptimizationLevel: 'all', logSeverityLevel: 3 }); } catch { spare = null; }
  judges = new Ensemble(bin, JSON.parse(new TextDecoder().decode(meta)), async (x, n) => { const o = await g.run({ x: new ort.Tensor('float32', x, [n, 32, 6]) }); return g.outputNames.map((k) => o[k].data); });
}

const infer = async (s, blob, dims) => { const o = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', blob, dims) }), t = o[s.outputNames[0]], data = await t.getData(); return [data, t.dims[2]]; };
/** The graphics chip is used only if it gives the same answer as the processor on a real frame, and gives it sooner. */
async function audition(blob, dims) {
  const s = spare; spare = null; let ok = false;
  try {
    const t0 = performance.now(), [a, n] = await infer(net, blob, dims), cpu = performance.now() - t0; const soon = (q) => Promise.race([q, new Promise((_, no) => setTimeout(() => no(new Error('slow')), 12000))]); await soon(infer(s, blob, dims)); const t1 = performance.now(), [b] = await soon(infer(s, blob, dims)), gpu = performance.now() - t1; ok = eager || gpu < cpu;
    for (let i = 0; i < n && ok; i++) { let top = 0; for (let c = 4; c < 84; c++) { const p = a[c * n + i], q = b[c * n + i]; if (!(Math.abs(p - q) < 0.03)) ok = false; if (p > top) top = p; } if (top > 0.1) for (let c = 0; c < 4; c++) if (!(Math.abs(a[c * n + i] - b[c * n + i]) < 1.5)) ok = false; }
  } catch { ok = false; }
  if (ok) { reserve = [net, backend]; net = s; backend = 'graphics chip'; }
}

async function frame({ t, buf, w, h, scale, W, H }) {
  const px = new Uint8ClampedArray(buf), pw = Math.ceil(w / 32) * 32, ph = Math.ceil(h / 32) * 32, N = pw * ph, blob = new Float32Array(3 * N).fill(114 / 255);
  for (let y = 0; y < h; y++) for (let x = 0, i = y * w * 4, o = y * pw; x < w; x++, i += 4, o++) { blob[o] = px[i] / 255; blob[N + o] = px[i + 1] / 255; blob[2 * N + o] = px[i + 2] / 255; }
  if (spare) await audition(blob, [1, 3, ph, pw]);
  let got; try { got = await infer(net, blob, [1, 3, ph, pw]); } catch (e) { if (!reserve) throw e; [net, backend] = reserve; reserve = null; got = await infer(net, blob, [1, 3, ph, pw]); }  // the graphics driver gave up: carry on without it
  const [out, n] = got; job.track.step(t, decode(out, n, scale, W, H));
  if (job.n++ % 5 === 0) { const a = w >> 1, b = h >> 1, g = new Float32Array(a * b); for (let y = 0; y < b; y++) for (let x = 0; x < a; x++) { let s = 0; for (const o of [0, 4, w * 4, w * 4 + 4]) { const i = (y * 2 * w + x * 2) * 4 + o; s += 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2]; } g[y * a + x] = s / 4; } if (job.grey) job.shake.push((shift(job.grey, g, a, b) * 2) / scale); job.grey = g; }
  say('seen', { run: job.run, t, w, h, buf, backend, boxes: job.track.active.filter((k) => k.last === t && k.hits > 2).map((k) => ({ id: k.id, box: k.rows.at(-1).slice(1, 5).map((v) => v * scale) })) }, [buf]);
}

const does = {
  noop: () => {},
  load: async (m) => { await load(m); say('ready'); },
  start: ({ run }) => { job = { run, track: new Tracker(), shake: [], grey: null, n: 0 }; },
  frame,
  finish: async ({ clip, limit }) => { const obs = job.track.finish(), shake = job.shake.length ? median(job.shake) : 0; job = null; say('done', { obs, shake, result: await explain(clip, obs, shake, judges, limit) }); },
  explain: async ({ clip, obs, shake, limit, marks }) => say('done', { result: await explain(clip, obs, shake, judges, limit, marks) }),
};
let line = Promise.resolve();
onmessage = ({ data }) => { line = line.then(() => does[data.type](data)).catch((e) => say('failed', { message: e.message || String(e), plain: e.constructor === Error })); };
