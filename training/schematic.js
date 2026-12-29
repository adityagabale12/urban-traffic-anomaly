// Plan view of a simulated junction, drawn plainly. Used only to record the simulated example.
const TAU = Math.PI * 2, SIZE = { person: [0.6, 0.6], bicycle: [1.8, 0.6], motorcycle: [2, 0.8], car: [4.2, 1.8], bus: [11, 2.6], truck: [8, 2.5] };
const FILL = { person: '#14161A', bicycle: '#7C848E', motorcycle: '#5D646E', car: '#C4C9CF', bus: '#8D959F', truck: '#A3AAB3' };

export class Schematic {
  constructor(canvas, data, metres) { this.cv = canvas; this.d = data; this.c = canvas.getContext('2d'); this.k = canvas.width / metres; }

  draw(t) {
    const { c, k, d, cv } = this, { lane, lanes, box: b } = d.road, half = lane * lanes, F = 120;
    c.setTransform(1, 0, 0, 1, 0, 0); c.fillStyle = '#FAFAF9'; c.fillRect(0, 0, cv.width, cv.height); c.setTransform(k, 0, 0, -k, cv.width / 2, cv.height / 2);
    c.fillStyle = '#E4E6E8'; c.fillRect(-F, -half, 2 * F, 2 * half); c.fillRect(-half, -F, 2 * half, 2 * F);
    c.strokeStyle = '#14161A'; c.lineWidth = 0.12; for (const s of [-1, 1]) for (const u of [-1, 1]) { c.beginPath(); c.moveTo(s * F, u * half); c.lineTo(s * half, u * half); c.lineTo(s * half, u * F); c.stroke(); }
    const { green, gap, arms, offset } = d.signal, one = green + gap, T = (t + offset) % (one * arms), on = Math.floor(T / one);
    for (let a = 0; a < 4; a++) {
      c.save(); c.rotate((a * Math.PI) / 2); c.strokeStyle = '#6A717B'; c.lineWidth = 0.12; c.beginPath(); c.moveTo(-F, 0); c.lineTo(-b - 4.6, 0); c.stroke();
      c.strokeStyle = '#9BA2AB'; c.setLineDash([2.4, 3]); for (let i = 1; i < lanes; i++) for (const s of [-1, 1]) { c.beginPath(); c.moveTo(-F, s * i * lane); c.lineTo(-b - 4.6, s * i * lane); c.stroke(); } c.setLineDash([]);
      c.fillStyle = '#fff'; for (let y = -half + 0.7; y < half - 0.3; y += 1.15) c.fillRect(-b - 3.2, y, 3, 0.6);
      c.fillStyle = a !== on ? '#C0272D' : T % one < green ? '#2E8B57' : '#E0A100'; c.fillRect(-b - 4.7, 0.15, 0.55, half - 0.3); c.restore();
    }
    const f = t * 5;
    for (const q of d.tracks) {
      const j = f - q.t0, p = q.p; if (j < 0 || j >= p.length / 3 - 1) continue;
      const i = Math.floor(j), u = j - i; let da = p[3 * i + 5] - p[3 * i + 2]; da = ((((da + Math.PI) % TAU) + TAU) % TAU) - Math.PI;
      const [L, W] = SIZE[q.cls]; c.save(); c.translate(p[3 * i] + (p[3 * i + 3] - p[3 * i]) * u, p[3 * i + 1] + (p[3 * i + 4] - p[3 * i + 1]) * u); c.rotate(p[3 * i + 2] + da * u);
      c.fillStyle = FILL[q.cls]; c.strokeStyle = '#14161A'; c.lineWidth = 0.13; c.beginPath();
      if (q.cls === 'person') c.arc(0, 0, 0.4, 0, TAU); else { const n = Math.min(W * 0.45, L * 0.25); c.moveTo(-L / 2, -W / 2); c.lineTo(L / 2 - n, -W / 2); c.lineTo(L / 2, 0); c.lineTo(L / 2 - n, W / 2); c.lineTo(-L / 2, W / 2); c.closePath(); }
      c.fill(); c.stroke(); c.restore();
    }
  }
}
