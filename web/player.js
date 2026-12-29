// Camera view with overlay, and the synchronised ground-plane reconstruction.
import { TYPE, ticks } from './plots.js';

export class Player {
  constructor(root, src, r) {
    Object.assign(this, { r, show: 'flagged', listeners: [] });
    this.screen = root.querySelector('.screen'); this.v = root.querySelector('video'); this.cv = this.screen.querySelector('canvas'); this.c = this.cv.getContext('2d');
    this.range = root.querySelector('input[type=range]'); this.out = root.querySelector('output'); this.btn = root.querySelector('[data-play]');
    // a small file held in memory can be scrubbed anywhere, even from a host without range requests
    if (r.small) fetch(src).then((q) => (q.ok ? q.blob() : Promise.reject())).then((b) => { this.v.src = URL.createObjectURL(b); }).catch(() => { this.v.src = src; });
    else this.v.src = src;
    this.v.onloadedmetadata = () => { if (this.want !== undefined) this.v.currentTime = this.want; };
    this.v.onerror = () => this.screen.classList.add('broken');
    this.v.onplay = this.v.onpause = () => { this.btn.textContent = this.v.paused ? 'Play' : 'Pause'; };
    this.btn.onclick = this.cv.onclick = () => (this.v.paused ? this.v.play().catch(() => {}) : this.v.pause());
    root.querySelectorAll('[data-step]').forEach((b) => (b.onclick = () => { this.v.pause(); this.seek(this.v.currentTime + +b.dataset.step); }));
    root.querySelector('[data-rate]').onchange = (e) => { this.v.playbackRate = +e.target.value; };
    this.range.oninput = () => this.seek(+this.range.value);
    this.ro = new ResizeObserver(() => this.size()); this.ro.observe(this.cv);
    const loop = () => { if (!root.isConnected) { this.ro.disconnect(); return; } this.paint(this.v.currentTime); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  }

  seek(t) { this.want = Math.max(0, Math.min(t, this.r.clip.seconds - 0.05)); this.v.currentTime = this.want; this.last = null; }

  size() {
    const q = this.cv.getBoundingClientRect(), d = Math.min(devicePixelRatio || 1, 2);
    this.cv.width = q.width * d; this.cv.height = q.height * d; this.k = (q.width / this.r.clip.width) * d; this.d = d; this.last = null;
  }

  paint(t) {
    const key = `${t}|${this.show}|${this.cv.width}`; if (key === this.last) return; this.last = key;
    this.range.value = t; this.out.textContent = `t = ${t.toFixed(1)} s`;
    const c = this.c, d = this.d; c.setTransform(1, 0, 0, 1, 0, 0); c.clearRect(0, 0, this.cv.width, this.cv.height);
    const hot = new Map();
    for (const e of this.r.incidents) if (t >= e.start - 0.4 && t <= e.end + 0.8) { if (e.other) hot.set(e.other, hot.get(e.other) || e); hot.set(e.track, e); }
    for (const k of this.r.tracks) {
      const j = t * 10 - k.tick, n = k.speed.length; if (j < 0 || j > n - 1) continue;
      const i = Math.min(Math.floor(j), n - 2), u = j - i, b = [0, 1, 2, 3].map((q) => (k.box[4 * i + q] * (1 - u) + k.box[4 * i + 4 + q] * u) * this.k), e = hot.get(k.id);
      if (!e && (this.show === 'flagged' || k.parked)) { if (!k.parked) this.rect(b, 'rgba(255,255,255,.85)', 1); continue; }
      const col = e ? TYPE[e.type][1] : '#fff';
      this.rect(b, col, e ? 2.6 : 1.2);
      this.tag(b, e ? `${k.id}  ${TYPE[e.type][0]}` : `${k.id}  ${k.cls === 'person' ? 'ped' : k.quality > 0.3 ? `${k.speed[Math.round(j)]} km/h` : k.cls}`, col, !!e);
    }
    void d;
    for (const f of this.listeners) f(t, hot);
  }

  rect(b, col, w) { const c = this.c, d = this.d; c.lineWidth = (w + 1.6) * d; c.strokeStyle = 'rgba(0,0,0,.55)'; c.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]); c.lineWidth = w * d; c.strokeStyle = col; c.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]); }

  tag(b, text, col, strong) {
    const c = this.c, d = this.d, s = 13 * d; c.font = `${strong ? 600 : 500} ${s}px Plex, sans-serif`;
    const w = c.measureText(text).width + 8 * d, h = s * 1.35, x = Math.max(0, Math.min(b[0], this.cv.width - w)), y = b[1] - h < 0 ? b[3] : b[1] - h;
    c.fillStyle = strong ? col : 'rgba(255,255,255,.92)'; c.fillRect(x, y, w, h); c.fillStyle = strong ? '#fff' : '#14161A'; c.textBaseline = 'middle'; c.fillText(text, x + 4 * d, y + h * 0.54);
  }
}

const DIM = { person: [0.6, 0.6], bicycle: [1.8, 0.6], motorcycle: [2.0, 0.8], car: [4.2, 1.8], bus: [11, 2.6], truck: [8, 2.5] };

/** Direction of travel at each point, taken over at least 3 m so that a waiting vehicle keeps its heading. */
function headings(p) {
  const n = p.length, d = (a, b) => [p[b][0] - p[a][0], p[b][1] - p[a][1]];
  return p.map((_, i) => { for (let w = 2; w < 2 * n; w = Math.ceil(w * 1.5)) { const v = d(Math.max(0, i - w), Math.min(n - 1, i + w)); if (Math.hypot(...v) > 3) return v; } return d(0, n - 1); });
}

/** Plan view in metres with proper axes. */
export class Plan {
  constructor(canvas, r) {
    Object.assign(this, { cv: canvas, r, c: canvas.getContext('2d') });
    this.tracks = r.tracks.filter((k) => k.quality > 0.12 || k.parked).map((k) => { const p = []; for (let i = 0; i < k.map.length; i += 2) p.push([k.map[i], k.map[i + 1]]); return { ...k, p, dir: headings(p) }; });
    const q = this.tracks.filter((k) => !k.parked && k.quality > 0.25).flatMap((k) => k.p), use = q.length > 10 ? q : this.tracks.flatMap((k) => k.p);
    const lim = (i) => { const s = use.map((a) => a[i]).sort((a, b) => a - b); return [s[Math.floor(s.length * 0.01)] ?? 0, s[Math.floor(s.length * 0.99)] ?? 1]; };
    const X = lim(0), Y = lim(1); this.turn = Y[1] - Y[0] > 1.15 * (X[1] - X[0]); this.b = this.turn ? [Y, X] : [X, Y];
    new ResizeObserver(() => this.size()).observe(canvas);
  }

  xy([x, y]) { const [u, v] = this.turn ? [y, x] : [x, y]; return [this.ox + (u - this.cx) * this.k, this.oy + (this.turn ? 1 : -1) * (v - this.cy) * this.k]; }

  size() {
    const q = this.cv.getBoundingClientRect(), d = Math.min(devicePixelRatio || 1, 2); if (!q.width) return;
    this.cv.width = q.width * d; this.cv.height = q.height * d; this.d = d;
    const L = 44 * d, B = 40 * d, T = 6 * d, R = 6 * d, W = this.cv.width - L - R, H = this.cv.height - B - T, [A, C] = this.b;
    this.k = Math.min(W / (A[1] - A[0] + 8), H / (C[1] - C[0] + 8)); this.cx = (A[0] + A[1]) / 2; this.cy = (C[0] + C[1]) / 2; this.ox = L + W / 2; this.oy = T + H / 2;
    const g = document.createElement('canvas'); g.width = this.cv.width; g.height = this.cv.height; const c = g.getContext('2d');
    c.fillStyle = '#fff'; c.fillRect(0, 0, g.width, g.height); c.save(); c.beginPath(); c.rect(L, T, W, H); c.clip();
    c.lineWidth = 1 * d; c.strokeStyle = 'rgba(20,22,26,.2)';
    for (const k of this.tracks) if (!k.parked) { c.beginPath(); k.p.forEach((p, i) => c[i ? 'lineTo' : 'moveTo'](...this.xy(p))); c.stroke(); }
    c.restore(); c.strokeStyle = c.fillStyle = '#14161A'; c.lineWidth = d; c.strokeRect(L, T, W, H); c.font = `${13 * d}px Plex, sans-serif`;
    const hw = W / 2 / this.k, hh = H / 2 / this.k, s = this.turn ? 1 : -1;
    c.textAlign = 'center'; c.textBaseline = 'top';
    for (const v of ticks(this.cx - hw, this.cx + hw, 6)) { const x = this.ox + (v - this.cx) * this.k; c.beginPath(); c.moveTo(x, T + H); c.lineTo(x, T + H - 5 * d); c.moveTo(x, T); c.lineTo(x, T + 5 * d); c.stroke(); c.fillText(+v.toFixed(1), x, T + H + 5 * d); }
    c.fillText(this.turn ? 'distance from camera (m)' : 'x (m)', L + W / 2, T + H + 22 * d); c.textAlign = 'right'; c.textBaseline = 'middle';
    for (const v of ticks(this.cy - hh, this.cy + hh, 5)) { const y = this.oy + s * (v - this.cy) * this.k; c.beginPath(); c.moveTo(L, y); c.lineTo(L + 5 * d, y); c.moveTo(L + W, y); c.lineTo(L + W - 5 * d, y); c.stroke(); c.fillText(+v.toFixed(1), L - 5 * d, y); }
    c.save(); c.translate(10 * d, T + H / 2); c.rotate(-Math.PI / 2); c.textAlign = 'center'; c.fillText(this.turn ? 'lateral (m)' : 'y (m)', 0, 0); c.restore();
    this.clip = [L, T, W, H]; this.g = g; this.draw(this.t || 0, this.hot || new Map());
  }

  draw(t, hot) {
    this.t = t; this.hot = hot; if (!this.g) return;
    const c = this.c, d = this.d; c.setTransform(1, 0, 0, 1, 0, 0); c.drawImage(this.g, 0, 0); c.save(); c.beginPath(); c.rect(...this.clip); c.clip();
    for (const k of this.tracks) {
      const j = (t * 10 - k.tick) / 2; if (j < 0 || j > k.p.length - 1) continue;
      const i = Math.min(Math.floor(j), k.p.length - 2); if (i < 0) continue;
      const u = j - i, a = this.xy(k.p[i]), b = this.xy(k.p[i + 1]), x = a[0] + (b[0] - a[0]) * u, y = a[1] + (b[1] - a[1]) * u, e = hot.get(k.id), o = this.xy([0, 0]), v = this.xy(k.dir[i]), ang = Math.atan2(v[1] - o[1], v[0] - o[0]);
      const col = e ? TYPE[e.type][1] : '#14161A';
      if (e) { c.strokeStyle = col; c.lineWidth = 2.2 * d; c.beginPath(); k.p.slice(0, i + 2).forEach((s, m) => c[m ? 'lineTo' : 'moveTo'](...this.xy(s))); c.stroke(); }
      const [L, W] = DIM[k.cls] || DIM.car, l = Math.max(L * this.k, 7 * d), w = Math.max(W * this.k, 4 * d);
      c.save(); c.translate(x, y); c.rotate(ang); c.fillStyle = e ? col : k.parked ? '#fff' : '#9AA0A8'; c.strokeStyle = col; c.lineWidth = d;
      c.beginPath(); if (k.cls === 'person') c.arc(0, 0, Math.max(w / 2, 3 * d), 0, 7); else { c.moveTo(-l / 2, -w / 2); c.lineTo(l / 2 - w * 0.4, -w / 2); c.lineTo(l / 2, 0); c.lineTo(l / 2 - w * 0.4, w / 2); c.lineTo(-l / 2, w / 2); c.closePath(); }
      c.fill(); c.stroke(); c.restore();
      if (e) { c.font = `600 ${13 * d}px Plex, sans-serif`; c.fillStyle = col; c.textAlign = 'left'; c.textBaseline = 'bottom'; c.fillText(k.id, x + 6 * d, y - w / 2 - 2 * d); }
    }
    c.restore();
  }
}
