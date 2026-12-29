// The four models and the referee. Mirrors rules.py, trees.py and models.py.
import { clip, interp, max, ramp } from './maths.js';
import { I } from './features.js';

export const LEARNED = ['normal', 'wrong_way', 'stalled', 'speeding', 'hard_brake', 'weaving'], JUDGES = ['rules', 'forest', 'sequence', 'classifier'];

export function rules(f, limit) {
  const g = (n) => f[I[n]], v = g('speed_mean'), kmh = v * 3.6, o = [0, 0, 0, 0, 0, 0];
  o[1] = v > 1.5 ? ramp(g('oppose'), 0.7, 0.95) * ramp(g('n_oppose'), 0.8, 2.2) : 0;
  const alone = ramp(g('lead_gap'), 7, 14) * (1 - ramp(g('stop_share'), 0.05, 0.3)) * Math.max(ramp(g('n_agree'), 0.8, 2), 0.8 * g('flow_now')) * (1 - ramp(g('cross'), 0.3, 1.5));
  o[2] = ramp(g('still_share'), 0.7, 1) * ramp(g('still_seconds'), 2, 5) * Math.max(ramp(g('overtaken'), 0.5, 2), alone * (0.3 + 0.35 * ramp(g('still_seconds'), 5, 20)));
  o[3] = g('n_agree') >= 1 ? ramp(g('speed_vs_others'), 1.4, 1.75) * ramp(v, 7.5, 9.5) : 0; if (limit) o[3] = Math.max(kmh > 0.9 * limit ? o[3] * 0.7 : 0, ramp(kmh, limit * 1.05, limit * 1.3));
  o[4] = ramp(-g('acc_min'), 3.4, 5.2) * ramp(g('speed_drop'), 3, 5.5);
  o[5] = g('turn_total') < 0.6 ? ramp(g('side_swing'), 1.3, 2.5) * ramp(v, 2.5, 4) : 0; return o;
}
/** Evidence that needs no vote: [certain, worth a look]. */
export function plainFacts(f, straight) {
  const g = (n) => f[I[n]], wrong = g('oppose') > 0.94 && g('n_oppose') > 2.5 && g('speed_mean') > 2 && g('turn_total') < 0.8, still = g('still_seconds') > 8;
  return [wrong || (still && g('overtaken') >= 3 && g('flow_now') >= 0.6 && g('stop_share') < 0.25 && g('still_share') > 0.95), still && g('lead_gap') > 14 && g('n_agree') > 2.5 && g('stop_share') < 0.03 && g('flow_count') < 2 && straight > 0.8];
}

/** Trees as flat arrays: a node's left child is the next node, `next` holds the right child, or the leaf row. */
class Trees {
  constructor(buf, m) { const at = (T, k) => new T(buf, m[k][0], m[k][1]); this.feat = at(Uint8Array, 'feat'); this.thr = at(Float32Array, 'thr'); this.next = at(Uint32Array, 'next'); this.root = at(Uint32Array, 'root'); this.leaf = at(Float32Array, 'leaf'); this.w = m.width; }
  run(f) { const x = Float32Array.from(f), o = new Float64Array(this.w), { feat, thr, next, leaf, root, w } = this; for (let n of root) { while (feat[n] !== 255) n = x[feat[n]] <= thr[n] ? n + 1 : next[n]; for (let c = 0; c < w; c++) o[c] += leaf[next[n] * w + c]; } return o.map((v) => v / root.length); }
}
const calibrate = (v, [q, p]) => clip(-Math.log10(Math.max(1 - interp(v, q, p), 1e-4)) / 4, 0, 1);

export class Ensemble {
  /** run(x, n) must return [redrawn sequences, codes] from sequence.onnx. */
  constructor(buf, meta, run) { this.m = meta; this.run = run; this.rf = new Trees(buf, meta.rf); this.iso = new Trees(buf, meta.iso); this.threshold = meta.threshold; }
  async sequenceError(S) {
    const { seq_mean: mu, seq_std: sd, seq_weight: w, code_mean: cm, code_inv: ci } = this.m, out = [];
    for (let p = 0; p < S.length; p += 512) {
      const n = Math.min(512, S.length - p), x = new Float32Array(n * 192); for (let i = 0; i < n; i++) for (let j = 0; j < 192; j++) x[i * 192 + j] = Math.fround(Math.fround(S[p + i][j] - mu[j % 6]) / sd[j % 6]);
      const [y, code] = await this.run(x, n), C = cm.length;
      for (let i = 0; i < n; i++) { let e = 0; for (let j = 0; j < 192; j++) e += ((y[i * 192 + j] - x[i * 192 + j]) ** 2 / 32) * w[j % 6]; let q = 0; for (let a = 0; a < C; a++) for (let b = 0; b < C; b++) q += (code[i * C + a] - cm[a]) * ci[a][b] * (code[i * C + b] - cm[b]); out.push(e + q / C); }
    }
    return out;
  }
  async judge(F, S, limit, straight) {
    const err = await this.sequenceError(S), { coef, bias } = this.m;
    return F.map((f, i) => {
      const r = rules(f, limit), rf = this.rf.run(f), J = [max(r), calibrate(2 ** (-this.iso.run(f)[0] / this.m.iso_c), this.m.iso_table), calibrate(err[i], this.m.seq_table), 1 - rf[0]];
      let p = 1 / (1 + Math.exp(-(J[0] * coef[0] + J[1] ** 3 * coef[1] + J[2] ** 3 * coef[2] + J[3] * coef[3] + bias))); const [sure, look] = plainFacts(f, straight), weak = look && !sure && p < this.threshold; if (sure || look) p = Math.max(p, this.threshold + 0.005);
      if (limit && f[I.speed_mean] * 3.6 > 1.15 * limit) p = Math.max(p, r[3]);
      return { judges: J, prob: p, kinds: [...rf].map((v, c) => (c ? v + 0.6 * r[c] : v)), weak };
    });
  }
}
