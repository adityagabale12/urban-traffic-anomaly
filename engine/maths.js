// The few numpy routines the engine needs, with numpy's conventions.
export const clip = (v, a, b) => Math.min(Math.max(v, a), b);
export const ramp = (x, a, b) => clip((x - a) / (b - a), 0, 1);
export const sum = (a) => { let s = 0; for (const v of a) s += v; return s; };
export const mean = (a) => sum(a) / a.length;
export const max = (a) => { let m = -Infinity; for (const v of a) if (v > m) m = v; return m; };
export const min = (a) => { let m = Infinity; for (const v of a) if (v < m) m = v; return m; };
export const argmax = (a) => { let k = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[k]) k = i; return k; };
export const argmin = (a) => { let k = 0; for (let i = 1; i < a.length; i++) if (a[i] < a[k]) k = i; return k; };
export const std = (a) => { const m = mean(a); let s = 0; for (const v of a) s += (v - m) ** 2; return Math.sqrt(s / a.length); };
/** Round half to even, as numpy and Python do. */
export const rint = (v) => { const f = Math.floor(v), d = v - f; return d < 0.5 ? f : d > 0.5 ? f + 1 : f % 2 === 0 ? f : f + 1; };
export const round = (v, n = 0) => { const p = 10 ** n; return rint(+(v * p).toPrecision(14)) / p; };
export function quantile(a, q) { const s = Float64Array.from(a).sort(), k = q * (s.length - 1), i = Math.floor(k); return i + 1 < s.length ? s[i] + (s[i + 1] - s[i]) * (k - i) : s[i]; }
export const median = (a) => quantile(a, 0.5);
export function interp(x, xp, fp) {
  if (x <= xp[0]) return fp[0]; const n = xp.length; if (x >= xp[n - 1]) return fp[n - 1];
  let a = 0, b = n - 1; while (b - a > 1) { const m = (a + b) >> 1; if (xp[m] <= x) a = m; else b = m; }
  return fp[a] + ((fp[b] - fp[a]) * (x - xp[a])) / (xp[b] - xp[a]);
}
export function gradient(a, h = 1) { const n = a.length, g = new Float64Array(n); if (n < 2) return g; g[0] = (a[1] - a[0]) / h; g[n - 1] = (a[n - 1] - a[n - 2]) / h; for (let i = 1; i < n - 1; i++) g[i] = (a[i + 1] - a[i - 1]) / (2 * h); return g; }
export const searchLeft = (a, v) => { let l = 0, r = a.length; while (l < r) { const m = (l + r) >> 1; if (a[m] < v) l = m + 1; else r = m; } return l; };
/** Weighted straight line y = slope * x + icpt. */
export function line(x, y, w) {
  let sw = 0, mx = 0, my = 0; for (let i = 0; i < x.length; i++) { const q = w ? w[i] : 1; sw += q; mx += q * x[i]; my += q * y[i]; } mx /= sw; my /= sw;
  let a = 0, b = 0; for (let i = 0; i < x.length; i++) { const q = w ? w[i] : 1, d = x[i] - mx; a += q * d * (y[i] - my); b += q * d * d; } return [a / b, my - (a / b) * mx];
}
export function solve(A, b) {  // Gaussian elimination with pivoting, small systems only
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) { let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r; [M[c], M[p]] = [M[p], M[c]]; for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c] / M[c][c]; if (f) for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; } }
  return M.map((r, i) => r[n] / r[i]);
}
/** Residual of y after removing the best parabola in x. */
export function detrend2(x, y) {
  const s = [0, 0, 0, 0, 0], t = [0, 0, 0]; for (let i = 0; i < x.length; i++) { let p = 1; for (let k = 0; k < 5; k++) { s[k] += p; if (k < 3) t[k] += p * y[i]; p *= x[i]; } }
  const [c, b, a] = solve([[s[0], s[1], s[2]], [s[1], s[2], s[3]], [s[2], s[3], s[4]]], t); return Float64Array.from(y, (v, i) => v - (a * x[i] * x[i] + b * x[i] + c));
}
/** Assignment with the largest total score (Hungarian method on a rectangular matrix). */
export function assign(S) {
  const R = S.length, C = R ? S[0].length : 0; if (!R || !C) return []; if (R > C) return assign(S[0].map((_, j) => S.map((r) => r[j]))).map(([a, b]) => [b, a]);
  const u = new Float64Array(R + 1), v = new Float64Array(C + 1), p = new Int32Array(C + 1), way = new Int32Array(C + 1);
  for (let i = 1; i <= R; i++) {
    p[0] = i; let j0 = 0; const m = new Float64Array(C + 1).fill(Infinity), used = new Uint8Array(C + 1);
    do { used[j0] = 1; const i0 = p[j0]; let d = Infinity, j1 = 0; for (let j = 1; j <= C; j++) if (!used[j]) { const c = -S[i0 - 1][j - 1] - u[i0] - v[j]; if (c < m[j]) { m[j] = c; way[j] = j0; } if (m[j] < d) { d = m[j]; j1 = j; } } for (let j = 0; j <= C; j++) if (used[j]) { u[p[j]] += d; v[j] -= d; } else m[j] -= d; j0 = j1; } while (p[j0]);
    do { const j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
  }
  const out = []; for (let j = 1; j <= C; j++) if (p[j]) out.push([p[j] - 1, j - 1]); return out.sort((a, b) => a[0] - b[0]);
}
