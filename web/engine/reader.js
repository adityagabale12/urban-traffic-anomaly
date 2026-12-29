// Frames at ten per second from any video this browser can play, with exact timestamps.
import { rint } from './maths.js';

const CANT = 'This browser cannot play this video. iPhones often record HEVC, which only some browsers open. Try Safari or Edge, or set the phone to record in the Most Compatible format and film again.';
const on = (v, name) => new Promise((ok, no) => { v.addEventListener(name, ok, { once: true }); v.addEventListener('error', () => no(new Error(CANT)), { once: true }); });

export class Reader {
  static async open(file) {
    const r = new Reader(), v = (r.v = document.createElement('video')); Object.assign(v, { muted: true, playsInline: true, preload: 'auto' }); v.src = r.url = URL.createObjectURL(file);
    try {
      if (v.readyState < 2) await Promise.race([on(v, 'loadeddata'), new Promise((_, no) => setTimeout(() => no(new Error(CANT)), 25000))]); if (!v.videoWidth) throw new Error(CANT);
      if (!isFinite(v.duration)) { v.currentTime = 1e7; await on(v, 'durationchange').catch(() => {}); if (!isFinite(v.duration)) throw new Error('This video does not say how long it is. Convert it to MP4 and add it again.'); }
      r.W = v.videoWidth; r.H = v.videoHeight; r.seconds = v.duration; r.scale = 640 / Math.max(r.W, r.H); r.w = rint(r.W * r.scale); r.h = rint(r.H * r.scale);
      r.c = Object.assign(document.createElement('canvas'), { width: r.w, height: r.h }).getContext('2d', { willReadFrequently: true, alpha: false }); r.c.imageSmoothingQuality = 'low'; await r.rate(); return r;
    } catch (e) { r.close(); throw e; }
  }

  /** Move to time t. Returns the true time of the picture now showing, or null if the browser will not say. */
  seek(t) {
    const { v } = this; return new Promise((ok, no) => {
      let media = null, there = false, timer, call; const bad = () => end(no, new Error(CANT)), end = (f, x) => { clearTimeout(timer); if (call !== undefined) v.cancelVideoFrameCallback(call); v.removeEventListener('seeked', at); v.removeEventListener('error', bad); f(x); };
      const at = () => { there = true; if (media !== null || !v.requestVideoFrameCallback) end(ok, media); else timer = setTimeout(() => end(ok, null), 150); };
      call = v.requestVideoFrameCallback?.((_, m) => { call = undefined; media = m.mediaTime; if (there) end(ok, media); }); v.addEventListener('seeked', at); v.addEventListener('error', bad); v.currentTime = Math.min(t, this.seconds);
    });
  }

  /** Frame rate, from the spacing of real frames: a few neighbours for a first guess, then a long baseline. */
  async rate() {
    this.fps = 30; this.t0 = 0; const first = await this.seek(0); if (first === null) return; this.t0 = first; const T = [first];
    for (let t = first, i = 0; T.length < 6 && i < 80; i++) { t += 0.006; const m = await this.seek(t); if (m !== null && m > T.at(-1) + 1e-4) { T.push(m); t = m; } }
    if (T.length < 4) return; const gaps = T.slice(1).map((m, i) => m - T[i]).sort((a, b) => a - b), gap = gaps[gaps.length >> 1], far = await this.seek(Math.min(first + 3, this.seconds * 0.9)); this.fps = far > first + 4 * gap ? rint((far - first) / gap) / (far - first) : 1 / gap; if (!(this.fps >= 1 && this.fps <= 240)) this.fps = 30;
  }

  /** Every sample time, a little inside its frame so that rounding never lands on the one before. */
  *times() { const step = Math.max(1, rint(this.fps / 10)) / this.fps; for (let i = 0; this.t0 + i * step < this.seconds - 0.2 / this.fps; i++) yield this.t0 + i * step; }
  async grab(t) { const m = await this.seek(t + 0.4 / this.fps); this.c.drawImage(this.v, 0, 0, this.w, this.h); return { t: m ?? t, buf: this.c.getImageData(0, 0, this.w, this.h).data.buffer }; }
  async still(t, max = 1920) { await this.seek(t); const s = Math.min(1, max / Math.max(this.W, this.H)), c = document.createElement('canvas'); c.width = rint(this.W * s); c.height = rint(this.H * s); c.getContext('2d').drawImage(this.v, 0, 0, c.width, c.height); return [c, s]; }
  close() { this.v.removeAttribute('src'); this.v.load(); URL.revokeObjectURL(this.url); }
}

const jpeg = (c, q) => new Promise((ok) => c.toBlob(ok, 'image/jpeg', q));
export const poster = async (r) => jpeg((await r.still(r.seconds * 0.3, 1280))[0], 0.85);

/** One evidence picture per event, heads of people on foot blurred. */
export async function evidence(r, result, e) {
  const [f, s] = await r.still(e.peak), c = f.getContext('2d'), tick = rint(e.peak * 10), at = (k, j) => k.box.slice(4 * j, 4 * j + 4).map((v) => v * s);
  for (const k of result.tracks) { const j = tick - k.tick; if (k.cls !== 'person' || j < 0 || j >= k.speed.length) continue; const [x, y, x2, y2] = at(k, j).map((v) => Math.max(Math.round(v), 0)), w = x2 - x, h = Math.max((y2 - y) >> 2, 4); if (w < 2) continue; const t = document.createElement('canvas'); t.width = 3; t.height = 2; t.getContext('2d').drawImage(f, x, y, w, h, 0, 0, 3, 2); c.imageSmoothingEnabled = true; c.drawImage(t, 0, 0, 3, 2, x, y, w, h); }
  const B = [e.track, e.other].map((id) => result.tracks.find((k) => k.id === id)).filter(Boolean).map((k) => at(k, Math.max(0, Math.min(tick - k.tick, k.speed.length - 1)))), W = f.width, H = f.height, x1 = Math.min(...B.map((b) => b[0])), y1 = Math.min(...B.map((b) => b[1])), x2 = Math.max(...B.map((b) => b[2])), y2 = Math.max(...B.map((b) => b[3]));
  const cw = Math.min(Math.max((x2 - x1) * 2.6, ((y2 - y1) * 2.6 * 16) / 9, W * 0.42), W), ch = Math.min((cw * 9) / 16, H), ox = Math.max(0, Math.min((x1 + x2 - cw) / 2, W - cw)), oy = Math.max(0, Math.min((y1 + y2 - ch) / 2, H - ch)), k = 960 / cw, o = document.createElement('canvas'); o.width = 960; o.height = Math.round(ch * k); const d = o.getContext('2d'); d.imageSmoothingQuality = 'high'; d.drawImage(f, ox, oy, cw, ch, 0, 0, 960, o.height);
  for (const b of B) for (const [w, col] of [[7, '#fff'], [3, '#C82023']]) { d.lineWidth = w; d.strokeStyle = col; d.strokeRect((b[0] - ox) * k - 5, (b[1] - oy) * k - 5, (b[2] - b[0]) * k + 10, (b[3] - b[1]) * k + 10); } return jpeg(o, 0.88);
}
