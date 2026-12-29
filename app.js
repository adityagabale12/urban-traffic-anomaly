import * as api from './api.js';
import { TYPE, axis, frame, glyph, live, mark, path } from './plots.js';
import { Plan, Player } from './player.js';
import { LANGS, letter } from './letters.js';
import { methodsPage } from './methods.js';

const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
const view = $('#view'), dlg = $('#dlg');
export const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const CLS = { car: 'car', motorcycle: 'two-wheeler', bicycle: 'bicycle', bus: 'bus', truck: 'truck', person: 'pedestrian' };
const ORDER = Object.keys(TYPE);
let visit = 0;  // guards against a slow page painting over a newer one

const when = (f) => { const d = f && new Date(f); return !d || isNaN(d) ? '' : `${d.toLocaleDateString('en-IN', { day: '2-digit', month: 'short', year: 'numeric' })}, ${d.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })}`; };
const total = (kinds) => Object.values(kinds || {}).reduce((a, b) => a + b, 0);
/** 95% interval for a Poisson rate (Byar's approximation), events per 10 minutes. */
export function rate(n, seconds) {
  const T = seconds / 600, lo = n ? n * (1 - 1 / (9 * n) - 1.96 / (3 * Math.sqrt(n))) ** 3 : 0, m = n + 1, hi = m * (1 - 1 / (9 * m) + 1.96 / (3 * Math.sqrt(m))) ** 3;
  return [n / T, lo / T, hi / T].map((v) => v.toFixed(1));
}
function toast(msg) { const t = $('#toast'); t.textContent = msg; clearTimeout(toast.t); toast.t = setTimeout(() => (t.textContent = ''), 4200); }
document.addEventListener('pointermove', (e) => {
  const t = e.target.closest?.('[data-tip]'), tip = $('#tip'); if (!t) { tip.hidden = true; return; }
  tip.textContent = t.dataset.tip; tip.hidden = false; const r = tip.getBoundingClientRect();
  tip.style.left = `${Math.min(e.clientX + 14, innerWidth - r.width - 8)}px`; tip.style.top = `${Math.max(e.clientY - r.height - 12, 8)}px`;
});

// ---------------------------------------------------------------- routing
const routes = { recordings, sites, methods: async (me) => { const x = await api.exam(); if (me === visit) methodsPage(view, x); } };
async function route() {
  const raw = location.hash.slice(1), name = raw.startsWith('check-') || routes[raw] ? raw : 'recordings', me = ++visit;
  if (dlg.open) dlg.close();
  $$('.top nav a').forEach((a) => (a.dataset.tab === name ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current')));
  try { await (name.startsWith('check-') ? analysis(name.slice(6), me) : routes[name](me)); }
  catch (e) { if (me === visit) view.innerHTML = `<div class="page working"><h1>This page could not be loaded</h1><p class="prose" style="margin:12px 0 20px">${esc(e.message)}</p><a class="btn" href="#recordings">Back to recordings</a></div>`; }
}
addEventListener('hashchange', () => { route(); scrollTo(0, 0); });

// ---------------------------------------------------------------- recordings
function rows(list, start = 1) {
  return list.map((c, i) => {
    const done = c.status === 'done', n = total(c.kinds), top = ORDER.filter((k) => c.kinds?.[k]);
    const find = done ? (n ? top.map((k) => `${glyph(k)}${c.kinds[k]} ${low(k)}`).join('<br>') : 'none') : c.status === 'failed' ? esc(c.error) : `<div class="bar"><i style="width:${c.progress * 100}%"></i></div>`;
    return `<tr><td>${start + i}</td><td class="l"><a href="#check-${c.id}">${esc(c.place)}</a>${c.note ? `<br><span class="soft">${esc(c.note)}</span>` : ''}</td><td class="l hide-s">${esc(when(c.filmed)) || 'not given'}</td><td>${c.seconds ? c.seconds.toFixed(0) : ''}</td><td class="hide-s">${c.vehicles ?? ''}</td><td class="l">${find}</td></tr>`;
  }).join('');
}
const table = (body) => `<div class="scroll"><table><thead><tr><th>No.</th><th class="l">Site</th><th class="l hide-s">Recorded</th><th>Duration (s)</th><th class="hide-s">Vehicles tracked</th><th class="l">Events detected</th></tr></thead><tbody>${body}</tbody></table></div>`;

async function recordings(me) {
  const [mine, ex, x, ts] = await Promise.all([api.checks(), api.samples(), api.exam().catch(() => ({})), api.diagram().catch(() => null)]);
  if (me !== visit) return;
  const U = x.evaluation?.unseen, pc = (v) => `${(v * 100).toFixed(0)}%`, major = U && Object.entries(U.events.per_type).filter(([k]) => k !== 'hard_brake').reduce((a, [, v]) => [a[0] + v.found, a[1] + v.total], [0, 0]), st = x.staged?.per_kind;
  view.innerHTML = `<div class="page"><div class="front"><div>
      <h1>Trajectory-based detection of traffic anomalies from a single uncalibrated roadside camera</h1><p class="by">Aditya Gabale</p>
      <div class="prose"><p>Road users are detected and tracked in ordinary video, projected onto the ground plane without prior calibration, and described by 27 kinematic and contextual features measured against the other vehicles that used the same location. Four independent models, namely deterministic rules, an isolation forest, a GRU autoencoder and a random forest, score each 3.2 s of motion. A logistic meta-model combines them.</p>
      ${U ? `<p>On simulated road layouts withheld from training, ${pc(U.events.precision)} of raised alarms are correct. The system recovers ${major[0]} of ${major[1]} wrong-way, stationary, speeding and weaving events, with ${U.events.false_per_quiet_minute.toFixed(2)} false alarms per minute of normal traffic, against ${U.version_one.false_per_quiet_minute.toFixed(0)} for a threshold baseline. Harsh braking is harder and is recovered in ${U.events.per_type.hard_brake.found} of ${U.events.per_type.hard_brake.total} cases.${st ? ` In real footage with staged events it recovers ${st.wrong_way.found} of ${st.wrong_way.total} wrong-way and ${st.stalled.found} of ${st.stalled.total} stopping events.` : ''}</p>` : ''}</div>
      <div class="row">${api.VIEW ? '' : '<button class="btn solid" data-act="add">Analyse a video</button>'}<a class="btn${api.VIEW ? ' solid' : ''}" href="#check-${ex[0]?.id}">Open reference recording</a><a class="btn" href="#methods">Read the method</a></div>${api.SITE && !api.VIEW ? '<p class="soft" style="margin-top:14px;max-width:62ch">Choose a video of traffic from a fixed camera, up to 10 minutes long. The analysis runs in this browser, so the video never leaves your device.</p>' : ''}</div>
    <figure style="margin:0"><svg class="plot" id="hero" role="img" aria-label="Time-space diagram"></svg><figcaption><b>Figure 1.</b> Time–space diagram of one approach to a signalised junction, 150 s of simulated mixed traffic. Each line is one vehicle and its slope is its speed. Flat segments are the queue at red. Coloured trajectories were flagged by the system from noisy observations.</figcaption></figure></div>
    ${mine.length ? `<section class="sec"><div class="head"><h2>Your recordings</h2><span class="soft">${api.SITE ? 'Stored in this browser only' : 'Stored on this computer only'}</span></div><div id="mine">${table(rows(mine))}</div></section>` : ''}
    <section class="sec"><div class="head"><h2>Reference recordings</h2><span class="soft">${api.SITE ? 'Finished examples, ready to open' : 'Supplied with the software'}</span></div>${table(rows(ex))}</section></div>`;
  if (ts) live($('#hero'), () => hero($('#hero'), ts));
  if (mine.some((c) => c.status === 'waiting' || c.status === 'working')) follow(me);
}
function hero(svg, d) {
  const h = Math.max(300, Math.min(400, svg.clientWidth * 0.62)), p = frame(svg, { x: [0, d.seconds], y: [0, d.length], h, xl: 'time (s)', yl: 'distance along approach (m)' });
  const flag = new Map(d.events.map((e) => [e.track, e.type])), used = [...new Set(flag.values())];
  const line = (k) => path(k.p.map((s, i) => [p.X(k.t0 + i * d.dt), p.Y(s)]));
  svg.innerHTML = `${d.red.map(([a, b]) => `<path d="M${p.X(a)} ${p.Y(d.stop)}H${p.X(Math.min(b, d.seconds))}" stroke="#C0272D" stroke-width="4"/>`).join('')}
    ${d.tracks.filter((k) => !flag.has(k.id)).map((k) => `<path d="${line(k)}" fill="none" stroke="#14161A" stroke-width=".9" opacity=".62"/>`).join('')}
    ${d.tracks.filter((k) => flag.has(k.id)).map((k) => `<path d="${line(k)}" fill="none" stroke="${TYPE[flag.get(k.id)][1]}" stroke-width="2.4"/>`).join('')}${p.axes}
    ${used.map((t, i) => `<g transform="translate(${p.L + 10} ${p.T + 16 + i * 19})"><rect x="-5" y="-12" width="150" height="18" fill="#fff" opacity=".9"/><path d="M0 -3h22" stroke="${TYPE[t][1]}" stroke-width="2.6"/><text x="28" y="2">${TYPE[t][0]}</text></g>`).join('')}`;
}
async function follow(me) {
  await new Promise((r) => setTimeout(r, 1500)); if (me !== visit) return;
  try { const m = await api.checks(); if (me !== visit) return; $('#mine').innerHTML = table(rows(m)); if (m.some((c) => c.status === 'waiting' || c.status === 'working')) follow(me); } catch { follow(me); }
}

// ---------------------------------------------------------------- new analysis
function addDialog(file) {
  dlg.className = '';
  if (!file) { $('#file').click(); return; }
  const local = new Date((file.lastModified || Date.now()) - new Date().getTimezoneOffset() * 60000).toISOString().slice(0, 16), url = URL.createObjectURL(file);
  let last = {}; try { last = JSON.parse(localStorage.getItem('lab-form') || '{}'); } catch { /* first visit */ }
  dlg.innerHTML = `<h2 id="dlg-title">Analyse a video</h2><video class="pre" src="${url}" muted controls></video><form>
    <label class="field">Site<input name="place" id="place" required maxlength="80" placeholder="Karve Road, Nal Stop junction, north approach" value="${esc(last.place)}"></label>
    <label class="field">Recorded<small>Used to compare hours of the day at one site.</small><input name="filmed" id="filmed" type="datetime-local" value="${local}"></label>
    <label class="field">Posted speed limit, km/h<small>Leave empty if unknown. Excess speed is then judged relative to other traffic.</small><input name="limit" id="limit" type="number" min="5" max="160" value="${esc(last.limit)}"></label>
    <p class="soft">The camera must be fixed. Oblique views from 3 to 10 m height give the best ground-plane estimate.</p>${api.SITE ? '<p class="soft">The analysis runs in this browser. The video is not uploaded.</p>' : ''}
    <p class="note" role="alert" hidden></p><div class="row"><button class="btn solid">Run analysis</button><button type="button" class="btn" data-close>Cancel</button></div></form>`;
  dlg.showModal(); dlg.addEventListener('close', () => URL.revokeObjectURL(url), { once: true });
  $('form', dlg).onsubmit = async (e) => {
    e.preventDefault(); const f = new FormData(e.target), b = $('.btn.solid', dlg), err = $('.note', dlg);
    try { localStorage.setItem('lab-form', JSON.stringify({ place: f.get('place'), limit: f.get('limit') })); } catch { /* private window */ }
    f.append('file', file); b.disabled = true; err.hidden = true;
    try { const c = await api.upload(f, (p) => { b.textContent = p < 1 ? `Reading file, ${Math.round(p * 100)}%` : 'Opening recording'; }); dlg.close(); location.hash = `check-${c.id}`; }
    catch (x) { err.textContent = x.message; err.hidden = false; b.disabled = false; b.textContent = 'Run analysis'; }
  };
}
$('#file').onchange = (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) addDialog(f); };
$('#add').onclick = () => addDialog(); $('#add').hidden = api.VIEW;
document.addEventListener('click', (e) => { if (e.target.closest('[data-close]')) dlg.close(); if (e.target.closest('[data-act=add]')) addDialog(); });
let deep = 0;
addEventListener('dragenter', (e) => { if (!api.VIEW && e.dataTransfer?.types.includes('Files')) { deep++; $('#drop').hidden = false; } });
addEventListener('dragleave', () => { if (deep && !--deep) $('#drop').hidden = true; });
addEventListener('dragover', (e) => e.preventDefault());
addEventListener('drop', (e) => { e.preventDefault(); deep = 0; $('#drop').hidden = true; const f = e.dataTransfer?.files[0]; if (f && !api.VIEW) addDialog(f); });

// ---------------------------------------------------------------- analysis
async function analysis(id, me) {
  const c = await api.check(id); if (me !== visit) return;
  if (c.status !== 'done') return working(c, me);
  const r = await api.result(id); if (me === visit) study(c, r);
}
async function working(c, me) {
  if (c.status === 'failed') {
    view.innerHTML = `<div class="page working"><h1>The analysis did not complete</h1><p class="prose" style="margin:12px 0 20px">${esc(c.error)}</p><div class="row"><button class="btn solid" data-act="add">Choose another recording</button><button class="btn" id="del">Delete this entry</button></div></div>`;
    $('#del').onclick = async () => { await api.remove(c.id); location.hash = 'recordings'; }; return;
  }
  view.innerHTML = `<div class="page working${api.SITE ? ' wide' : ''}"><h1>${esc(c.place)}</h1><div class="bar" role="progressbar" aria-valuemin="0" aria-valuemax="100"><i></i></div><p id="say" style="font-weight:600"></p><p class="soft" id="left"></p>${api.SITE ? `<figure id="livebox" hidden><canvas id="live"></canvas><figcaption>Current frame with the road users being tracked. Runs on this device’s <span id="chip">processor</span>.</figcaption></figure><p class="prose" style="margin-top:18px">Keep this tab open and in front. The analysis pauses while the tab is in the background, and stops if it is closed.</p><div class="row" style="margin-top:14px"><button class="btn" id="enough" disabled>Finish now with what has been read</button><button class="btn" id="cancel">Cancel</button></div>` : '<p style="margin-top:22px"><a href="#recordings">Return to recordings</a>. Processing continues in the background.</p>'}</div>`;
  if (api.SITE) { api.watch(c.id, $('#live')); $('#enough').onclick = (e) => { e.target.disabled = true; api.enough(c.id); }; $('#cancel').onclick = async () => { await api.remove(c.id); location.hash = 'recordings'; }; }
  let t0 = performance.now(), p0 = c.progress;
  for (let k = c; ; k = await api.check(c.id)) {
    if (me !== visit) return; if (k.status === 'done' || k.status === 'failed') return analysis(c.id, me);
    const p = k.progress; $('.bar i').style.width = `${p * 100}%`; $('.bar').setAttribute('aria-valuenow', Math.round(p * 100));
    $('#say').textContent = k.status === 'waiting' ? 'Queued behind another recording' : k.stage ? k.stage : p < 0.88 ? 'Detection and tracking' : p < 0.92 ? 'Trajectory analysis and scoring' : 'Extracting event frames';
    if (api.SITE) { if (p < 0.081) { t0 = performance.now(); p0 = p; } $('#livebox').hidden = !k.backend; if (k.backend) $('#chip').textContent = k.backend; if (!k.enough) $('#enough').disabled = (p - 0.08) / 0.82 * k.seconds < 10 || p > 0.9; }
    const spent = (performance.now() - t0) / 1000, v = (p - p0) / spent; $('#left').textContent = `${Math.round(p * 100)}%${v > 0 && spent > 4 ? `, about ${Math.ceil((1 - p) / v)} s remaining` : ''}`;
    await new Promise((s) => setTimeout(s, api.SITE ? 300 : 900));
  }
}

const span = (e) => `${e.start.toFixed(1)}–${e.end.toFixed(1)}`;
const speedOf = (e) => (e.type === 'hard_brake' ? `${e.facts.from} → ${e.facts.to}` : e.facts.speed);
const low = (k) => TYPE[k][0].toLowerCase().replace('ttc', 'TTC');
const J = [['rules', 'Rules'], ['forest', 'Isolation forest'], ['sequence', 'GRU autoencoder'], ['classifier', 'Random forest']];
function describe(e) {
  const f = e.facts, who = `Track ${e.track} (${CLS[e.cls]})`, d = (e.end - e.start).toFixed(1);
  return {
    wrong_way: () => `${who} travelled against the prevailing direction for ${d} s at a median of ${f.speed} km/h. ${f.others ? `The ${f.others} other vehicles observed within 3 m of its position moved the opposite way.` : ''}`,
    stalled: () => `${who} remained stationary for ${d} s${f.cut ? ' and beyond the end of the recording' : ''}. ${f.overtaken ? `${f.overtaken} vehicles passed it during that time.` : 'No vehicle passed it, so a wait for a signal outside the view cannot be excluded.'}`,
    speeding: () => `${who} reached ${f.speed} km/h. ${f.limit ? `The posted limit is ${f.limit} km/h. ` : ''}The local reference speed is ${f.usual} km/h.`,
    hard_brake: () => `${who} slowed from ${f.from} to ${f.to} km/h with a deceleration above the 4.2 m/s² harsh-braking criterion.`,
    weaving: () => `${who} oscillated laterally by ${f.swing} m about its own smoothed path at ${f.speed} km/h.`,
    near_miss: () => `${who} and track ${e.other} (${CLS[e.other_cls]}) were on a collision course with a minimum time to collision of ${f.ttc} s and passed with a clearance of ${f.gap} m.${f.times > 1 ? ` ${f.times - 1} further conflict${f.times > 2 ? 's' : ''} involved the same road users.` : ''}`,
    person_on_road: () => `Track ${e.track} (pedestrian) was within the vehicle lane with track ${e.other} (${CLS[e.other_cls]}) ${f.ttc} s away.`,
  }[e.type]?.() ?? `${who} departed from the learned pattern of normal motion without matching a known event type.`;
}

function study(c, r) {
  const n = r.incidents.length, v = Date.now().toString(36), mv = r.tracks.filter((k) => !k.parked), ev = [...r.incidents].sort((a, b) => a.start - b.start), H = r.road;
  const kinds = {}; ev.forEach((e) => (kinds[e.type] = (kinds[e.type] || 0) + 1));
  const [q, lo, hi] = rate(n, r.clip.seconds), veh = Object.entries(r.counts).filter(([k]) => k !== 'person').reduce((a, [, b]) => a + b, 0);
  const cal = { marked: 'reference rectangle', estimated: 'estimated from vehicle heights', flat: 'uniform scale' }[H.source];
  view.innerHTML = `<div class="page study"><aside class="toc"><ol><li><a href="#s1" data-to="s1">1  Synchronised views</a></li><li><a href="#s2" data-to="s2">2  Detected events</a></li><li><a href="#s3" data-to="s3">3  Time–space diagram</a></li><li><a href="#s4" data-to="s4">4  Traffic state</a></li><li><a href="#s5" data-to="s5">5  Calibration and data quality</a></li>${n ? '<li><a href="#s6" data-to="s6">Appendix: notice to the authority</a></li>' : ''}</ol>
      <dl><dt>Tracks</dt><dd>${mv.length}</dd><dt>Events</dt><dd>${n}</dd><dt>Threshold</dt><dd>${r.model?.threshold ?? ''}</dd><dt>Labelled</dt><dd id="lab"></dd></dl></aside>
  <article><h1>${esc(c.place)}</h1>
    <dl class="meta"><div><dt>Recorded</dt><dd>${esc(when(c.filmed)) || 'not given'}</dd></div><div><dt>Duration</dt><dd>${r.clip.seconds.toFixed(1)} s</dd></div><div><dt>Source</dt><dd>${r.clip.width} × ${r.clip.height}, ${r.clip.fps.toFixed(0)} fps</dd></div><div><dt>Vehicles tracked</dt><dd>${veh}</dd></div><div><dt>Posted limit</dt><dd>${r.limit ? `${r.limit} km/h` : 'not given'}</dd></div><div><dt>Ground plane</dt><dd>${cal}</dd></div></dl>
    <div class="prose" style="margin-top:16px"><p><b>Finding.</b> ${n ? `${n} event${n > 1 ? 's were' : ' was'} detected in ${r.clip.seconds.toFixed(0)} s: ${Object.entries(kinds).map(([k, m]) => `${m} × ${low(k)}`).join(', ')}. This corresponds to ${q} events per 10 min (95% interval ${lo} to ${hi}).` : `No event exceeded the detection threshold in ${r.clip.seconds.toFixed(0)} s. The 95% upper bound on the event rate is ${hi} per 10 min.`}</p>${c.about ? `<p>${esc(c.about)}</p>` : ''}</div>

    <section id="s1"><h2>1  Synchronised views</h2><div id="player"><div class="pair"><div class="panel"><p class="tag">(a) Camera</p><div class="screen" style="aspect-ratio:${r.clip.width}/${r.clip.height}"><video playsinline muted preload="auto"></video><canvas></canvas></div></div><div class="panel" id="planbox"><p class="tag">(b) Ground plane</p><canvas class="ground" id="plan"></canvas></div></div>
      <div class="transport"><button class="btn" data-play>Play</button><button class="btn" data-step="-0.1" aria-label="Back 0.1 seconds">−0.1 s</button><button class="btn" data-step="0.1" aria-label="Forward 0.1 seconds">+0.1 s</button><output>t = 0.0 s</output><input type="range" min="0" max="${r.clip.seconds}" step="0.05" value="0" aria-label="Time"><label>Rate <select data-rate><option value="0.25">0.25×</option><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select></label><div class="seg" role="group" aria-label="Overlay"><button data-m="flagged" aria-pressed="true">Flagged</button><button data-m="all" aria-pressed="false">All tracks</button></div></div></div>
      <figure><svg class="plot" id="raster" role="img" aria-label="Event raster"></svg><figcaption><b>Figure 1.</b> (a) Recording with tracked road users. (b) The same instant on the reconstructed ground plane. Below, events by type against time. Select an event to inspect it.</figcaption></figure></section>

    <section id="s2"><h2>2  Detected events</h2>${n ? `<p class="cap"><b>Table 1.</b> Events exceeding the decision threshold, in order of occurrence. <i>p</i> is the combined score of the meta-model. Columns R, IF, AE and RF give the individual model scores.${ev.some((e) => e.type === 'stalled' && e.confidence < 0.7) ? ' A stationary vehicle with <i>p</i> = 0.60 was raised by a single criterion, standing alone on a clear road, and needs review.' : ''}${ev.some((e) => e.type === 'near_miss' || e.type === 'person_on_road') ? ' Conflicts between road users carry a geometric score instead of the model score.' : ''}</p><div class="scroll"><table id="events"><thead><tr><th>No.</th><th class="l">Type</th><th>Track</th><th class="l">Class</th><th>Interval (s)</th><th>Speed (km/h)</th><th>Severity</th><th><i>p</i></th><th>R</th><th>IF</th><th>AE</th><th>RF</th><th class="l">Reviewer</th></tr></thead><tbody>${ev.map((e, i) => `<tr class="pick" data-n="${e.id}"><td>${i + 1}</td><td class="l">${glyph(e.type)}${TYPE[e.type][0]}</td><td>${e.track}${e.other ? `, ${e.other}` : ''}</td><td class="l">${CLS[e.cls]}</td><td>${span(e)}</td><td>${speedOf(e)}</td><td>${e.severity}</td><td>${e.confidence.toFixed(2)}</td>${J.map(([k]) => `<td>${e.judges[k] === undefined ? '–' : e.judges[k].toFixed(2)}</td>`).join('')}<td class="l"><span class="verify"><button data-v="1" data-tip="Label as true positive">TP</button><button data-v="0" data-tip="Label as false positive">FP</button></span></td></tr>`).join('')}</tbody></table></div><div id="detail"></div>` : `<p class="prose">No trajectory window exceeded the decision threshold.</p>`}
      ${r.notes.map((t) => `<p class="note">${esc(t)}</p>`).join('')}</section>

    <section id="s3"><h2>3  Time–space diagram</h2><figure><svg class="plot" id="tsd" role="img" aria-label="Time-space diagram"></svg><figcaption id="tsdcap"></figcaption></figure></section>

    <section id="s4"><h2>4  Traffic state</h2><div class="pair even"><figure><svg class="plot" id="hist" role="img" aria-label="Speed distribution"></svg><figcaption id="histcap"></figcaption></figure><figure><svg class="plot" id="flow" role="img" aria-label="Vehicles in view and mean speed"></svg><figcaption><b>Figure 5.</b> Vehicles in view per second. Shaded seconds have a mean speed below 55% of free-flow speed (${r.flow.free_speed} km/h), ${(r.flow.share_slow * 100).toFixed(0)}% of occupied time.</figcaption></figure>
      <figure><p class="cap"><b>Table 2.</b> Composition of the observed traffic.</p><table><thead><tr><th class="l">Class</th><th>Count</th><th>Share</th><th>Flow (per hour)</th></tr></thead><tbody>${Object.entries(r.counts).sort((a, b) => b[1] - a[1]).map(([k, m]) => `<tr><td class="l">${CLS[k]}</td><td>${m}</td><td>${((m / Object.values(r.counts).reduce((a, b) => a + b, 0)) * 100).toFixed(0)}%</td><td>${Math.round((m / r.clip.seconds) * 3600)}</td></tr>`).join('') || '<tr><td class="l">none</td><td>0</td><td></td><td></td></tr>'}</tbody></table></figure>
      <figure>${r.crossing ? `<svg class="plot" id="gap" role="img" aria-label="Pedestrian gap acceptance"></svg><figcaption><b>Figure 6.</b> Gap acceptance for pedestrians at the busiest cross-section. Filled intervals permit a crossing of ${r.crossing.width} m at 1.0 m/s, which needs a gap of ${r.crossing.need} s. Mean delay ${r.crossing.typical_wait} s, maximum ${r.crossing.longest_wait} s, crossing opportunity ${(r.crossing.safe_share * 100).toFixed(0)}% of the time.</figcaption>` : `<p class="soft">Pedestrian gap acceptance needs a single uninterrupted cross-section with at least five vehicles, which this recording does not provide.</p>`}</figure></div></section>

    <section id="s5"><h2>5  Calibration and data quality</h2><div class="prose"><p>${H.source === 'estimated' ? `The ground plane was estimated from the growth of vehicle height with image row. The fit gives a camera height of ${H.height} m and a horizon at image row ${H.horizon}. Speeds carry a typical scale error of 10% and an error of up to 21% in nine of ten camera set-ups.` : H.source === 'marked' ? `The ground plane was set by a reference${H.marks ? ` rectangle of ${H.marks.width} × ${H.marks.length} m` : ''}. Speeds do not depend on assumed vehicle size.` : 'The view did not support a perspective estimate, so one average scale was applied. Absolute speeds are indicative only.'} Measured camera displacement is ${H.shake ?? 0} px between samples. Events are reported only for tracks with a positional quality above 0.3.</p></div>
      <div class="row" style="margin-top:12px">${api.VIEW ? '' : '<button class="btn" id="calib">Set reference rectangle</button>'}${c.demo ? '' : '<button class="btn" id="csv1">Export events (CSV)</button><button class="btn" id="csv2">Export trajectories (CSV)</button><button class="btn" id="print">Print report</button><button class="btn" id="del">Delete recording</button>'}</div></section>
    ${n ? appendix(c) : ''}${c.credit ? `<p class="soft" style="margin-top:34px">${esc(c.credit)}</p>` : ''}</article></div>`;

  r.small = !!c.demo;
  const player = new Player($('#player'), api.media(c, 'video'), r), plan = new Plan($('#plan'), r);
  player.listeners.push((t, hot) => plan.draw(t, hot)); view.player = player;
  const fit = () => { $('#plan').style.height = `${Math.max(230, $('.screen').clientHeight)}px`; }; fit(); live($('#raster'), () => { fit(); raster(); });
  $$('[data-to]').forEach((a) => (a.onclick = (e) => { e.preventDefault(); $(`#${a.dataset.to}`).scrollIntoView(); }));
  $$('.seg [data-m]').forEach((b) => (b.onclick = () => { player.show = b.dataset.m; player.last = null; $$('.seg [data-m]').forEach((x) => x.setAttribute('aria-pressed', x === b)); }));

  const cursors = [];  // vertical lines that follow the video in every time plot
  player.listeners.push((t) => cursors.forEach((f) => f(t)));
  const cursor = (svg, p) => { const l = document.createElementNS('http://www.w3.org/2000/svg', 'path'); l.setAttribute('stroke', '#14161A'); l.setAttribute('stroke-width', '1'); l.setAttribute('stroke-dasharray', '4 3'); l.setAttribute('d', `M0 ${p.T}V${p.B}`); svg.append(l); const f = (t) => { const x = p.X(t); l.setAttribute('visibility', x < p.L || x > p.R ? 'hidden' : 'visible'); l.setAttribute('transform', `translate(${x} 0)`); }; const i = cursors.findIndex((q) => q.svg === svg); f.svg = svg; if (i >= 0) cursors[i] = f; else cursors.push(f); f(player.v.currentTime || 0); };
  const seekable = (svg, get) => { svg.style.cursor = 'crosshair'; svg.onclick = (e) => { if (e.target.closest('[data-n]')) return; const b = svg.getBoundingClientRect(), p = get(); if (p) player.seek(p.invX(((e.clientX - b.left) / b.width) * p.w)); }; };

  function raster() {
    const types = ORDER.filter((k) => kinds[k]), svg = $('#raster'); if (!types.length) types.push('unusual');
    const p = (raster.p = frame(svg, { x: [0, r.clip.seconds], y: [0, types.length], h: 58 + types.length * 24, left: 168, xl: 'time (s)', yt: types.map((k, i) => [types.length - i - 0.5, n ? TYPE[k][0] : 'no events']) }));
    svg.innerHTML = p.axes + ev.map((e) => { const y = p.Y(types.length - types.indexOf(e.type) - 0.5); return `<g data-n="${e.id}" style="cursor:pointer" data-tip="${TYPE[e.type][0]}, track ${e.track}, ${span(e)} s"><rect x="${p.X(e.start) - 6}" y="${y - 11}" width="${Math.max(p.X(e.end) - p.X(e.start), 2) + 12}" height="22" fill="transparent"/><path d="M${p.X(e.start)} ${y}H${p.X(e.end)}" stroke="${TYPE[e.type][1]}" stroke-width="3"/>${mark(e.type, p.X(e.start), y, 6)}</g>`; }).join('');
    cursor(svg, p); seekable(svg, () => raster.p); $$('[data-n]', svg).forEach((g) => (g.onclick = () => pick(+g.dataset.n)));
  }

  function pick(id, go = true) {
    const e = ev.find((x) => x.id === id); if (!e) return;
    $$('#events tr').forEach((t) => t.classList.toggle('on', +t.dataset.n === id)); if (go) { player.v.pause(); player.seek(e.peak); }
    const others = e.other ? r.tracks.find((k) => k.id === e.other) : null, k = r.tracks.find((q) => q.id === e.track);
    $('#detail').innerHTML = `<div class="detail"><div><h3>${glyph(e.type)} Event ${ev.indexOf(e) + 1}: ${low(e.type)}</h3><p class="prose" style="margin-top:6px">${esc(describe(e))}</p>
      <figure><svg class="plot" id="prof" role="img" aria-label="Speed profile"></svg><svg class="plot" id="acc" role="img" aria-label="Acceleration profile"></svg><figcaption><b>Figure 2.</b> Speed (top) and along-track acceleration (bottom) of track ${e.track}${others ? `, with track ${e.other} dashed` : ''}. The shaded interval is the detected event.${e.type === 'hard_brake' ? ' The dotted line marks −4.2 m/s².' : ''}</figcaption></figure></div>
      <div><img src="${api.media(c, `shots/${e.id}.jpg`, v)}" alt="Frame at ${e.peak.toFixed(1)} s"><p class="cap" style="margin-top:6px">Frame at <i>t</i> = ${e.peak.toFixed(1)} s. Heads of pedestrians are blurred.</p>
      <div class="votes"><p class="cap"><b>Table 1${String.fromCharCode(97 + ev.indexOf(e) % 26)}.</b> Contribution of each model.</p><table><thead><tr><th class="l">Model</th><th class="l">Score</th><th></th><th>Weight</th></tr></thead><tbody>${J.map(([q2, nm], i) => { const s = e.judges[q2]; return `<tr><td class="l">${nm}</td><td class="l"><span class="lv"><i style="width:${(s || 0) * 100}%"></i></span></td><td>${s === undefined ? '–' : s.toFixed(2)}</td><td>${r.model?.weights?.[i]?.toFixed(2) ?? ''}</td></tr>`; }).join('')}</tbody></table>${e.features === undefined && ['near_miss', 'person_on_road'].includes(e.type) ? '<p class="soft" style="margin-top:6px">Conflicts between road users are found geometrically, from time to collision, not by the learned models.</p>' : ''}</div></div></div>`;
    const t0 = Math.max(0, e.start - 4), t1 = Math.min(r.clip.seconds, e.end + 4), pts = (q2) => q2.speed.map((s, i) => [(q2.tick + i) / 10, s]).filter(([t]) => t >= t0 && t <= t1);
    const acc = (q2) => { const s = q2.speed; return s.map((_, i) => { const a = Math.max(0, i - 3), b = Math.min(s.length - 1, i + 3); return [(q2.tick + i) / 10, (s[b] - s[a]) / 3.6 / ((b - a) / 10 || 1)]; }).filter(([t]) => t >= t0 && t <= t1); };
    const draw = (sel, get, yl, h, sym) => { const svg = $(sel); if (!svg) return; const A = get(k), B = others ? get(others) : [], all = [...A, ...B].map((q2) => q2[1]); let y0 = Math.min(0, ...all), y1 = Math.max(...all, sym ? 2 : 10); if (sym) { y1 = Math.max(y1, 2) * 1.1; y0 = Math.min(y0, -2) * 1.1; } else y1 *= 1.1;
      const p = frame(svg, { x: [t0, t1], y: [y0, y1], h, xl: sym ? 'time (s)' : '', yl }), L = (a) => path(a.map(([t, s]) => [p.X(t), p.Y(s)]));
      svg.innerHTML = `<rect x="${p.X(e.start)}" y="${p.T}" width="${Math.max(p.X(e.end) - p.X(e.start), 1)}" height="${p.B - p.T}" fill="${TYPE[e.type][1]}" opacity=".13"/>${sym ? `<path class="grid" d="M${p.L} ${p.Y(0)}H${p.R}"/>` : ''}${sym && e.type === 'hard_brake' ? `<path d="M${p.L} ${p.Y(-4.2)}H${p.R}" stroke="#14161A" stroke-dasharray="1 4"/>` : ''}${!sym && r.limit && r.limit < y1 ? `<path d="M${p.L} ${p.Y(r.limit)}H${p.R}" stroke="#B00020" stroke-dasharray="7 4"/><text x="${p.R - 6}" y="${p.Y(r.limit) - 5}" text-anchor="end">limit</text>` : ''}${B.length ? `<path d="${L(B)}" fill="none" stroke="#14161A" stroke-width="1.4" stroke-dasharray="6 4"/>` : ''}<path d="${L(A)}" fill="none" stroke="${TYPE[e.type][1]}" stroke-width="2"/>${p.axes}`; cursor(svg, p); seekable(svg, () => p); };
    cursors.splice(0, cursors.length, ...cursors.filter((q2) => q2.svg.isConnected));
    live($('#prof'), () => draw('#prof', pts, 'speed (km/h)', 176, false)); live($('#acc'), () => draw('#acc', acc, 'accel. (m/s²)', 160, true));
  }

  // reviewer labels
  const tally = () => { const L = ev.filter((e) => typeof e.feedback === 'boolean'), t = L.filter((e) => e.feedback).length; $('#lab').textContent = L.length ? `${t} of ${L.length} TP` : 'none'; $$('#events tr[data-n]').forEach((tr) => { const e = ev.find((x) => x.id === +tr.dataset.n); tr.classList.toggle('rej', e.feedback === false); $$('.verify button', tr).forEach((b) => b.setAttribute('aria-pressed', e.feedback === (b.dataset.v === '1'))); }); };
  $$('#events tr[data-n]').forEach((tr) => (tr.onclick = async (x) => {
    const b = x.target.closest('.verify button'); if (!b) return pick(+tr.dataset.n);
    const e = ev.find((q2) => q2.id === +tr.dataset.n), val = b.dataset.v === '1', next = e.feedback === val ? null : val;
    try { if (!c.demo) await api.feedback(c.id, e.id, next); } catch (er) { toast(er.message); return; }
    e.feedback = next; tally(); view.redraft?.();
  })); tally();

  tsd(); hist(); flow(); gap(); if (n) { pick(ev.reduce((a, b) => (b.severity > a.severity ? b : a)).id, false); player.want = ev.reduce((a, b) => (b.severity > a.severity ? b : a)).peak; draft(c, r); }

  function tsd() {
    const svg = $('#tsd'), { u, use, total: all } = axis(r.tracks), pos = use.map((k) => { const s = []; for (let i = 0; i < k.map.length; i += 2) s.push(k.map[i] * u[0] + k.map[i + 1] * u[1]); return s; });
    if (!use.length) { svg.remove(); $('#tsdcap').textContent = 'No trajectory is long enough to draw a time–space diagram.'; return; }
    const lo2 = Math.min(...pos.flat()), hi2 = Math.max(...pos.flat()), flag = new Map(); ev.forEach((e) => flag.set(e.track, e));
    $('#tsdcap').innerHTML = `<b>Figure 3.</b> Trajectories projected on the principal axis of motion (${use.length} of ${all} tracks aligned with it). Slope is speed. Horizontal segments are stationary vehicles, and a slope of opposite sign to its neighbours is travel in the opposite direction. Click to move the recording to that time.`;
    let p; live(svg, () => {
      p = frame(svg, { x: [0, r.clip.seconds], y: [0, Math.max(hi2 - lo2, 5)], h: Math.max(300, Math.min(430, svg.clientWidth * 0.4)), xl: 'time (s)', yl: 'distance along road (m)' });
      const L = (k, s) => path(s.map((q2, i) => [p.X((k.tick + 2 * i) / 10), p.Y(q2 - lo2)]));
      svg.innerHTML = use.map((k, i) => (flag.has(k.id) ? '' : `<path d="${L(k, pos[i])}" fill="none" stroke="#14161A" stroke-width="1" opacity="${k.quality > 0.5 ? 0.7 : 0.35}" data-tip="Track ${k.id}, ${CLS[k.cls]}"/>`)).join('') + use.map((k, i) => { const e = flag.get(k.id); return e ? `<g data-n="${e.id}" style="cursor:pointer" data-tip="Track ${k.id}, ${TYPE[e.type][0]}"><path d="${L(k, pos[i])}" fill="none" stroke="transparent" stroke-width="12"/><path d="${L(k, pos[i])}" fill="none" stroke="${TYPE[e.type][1]}" stroke-width="2.6"/></g>` : ''; }).join('') + p.axes;
      cursor(svg, p); $$('[data-n]', svg).forEach((g) => (g.onclick = () => { pick(+g.dataset.n); $('#s2').scrollIntoView(); }));
    }); seekable(svg, () => p);
  }
  function hist() {
    const svg = $('#hist'), s = r.speed; if (!s) { svg.remove(); $('#histcap').textContent = 'Fewer than five vehicles were measured well enough for a speed distribution.'; return; }
    $('#histcap').innerHTML = `<b>Figure 4.</b> Distribution of vehicle speeds, <i>N</i> = ${s.vehicles}. Median ${s.median} km/h, 85th percentile <i>V</i><sub>85</sub> = ${s.p85} km/h.${r.limit ? ` ${s.over} of ${s.vehicles} exceed the limit of ${r.limit} km/h by more than 5%.` : ''}`;
    live(svg, () => { const p = frame(svg, { x: [0, s.bins.at(-1)], y: [0, Math.max(...s.hist) * 1.15], h: 240, xl: 'speed (km/h)', yl: 'vehicles' }); const V = (x, t, y, d) => `<path d="M${p.X(x)} ${p.T}V${p.B}" stroke="${d ? '#B00020' : '#14161A'}" stroke-width="1.3" stroke-dasharray="${d || '2 3'}"/><text x="${p.X(x) + (p.X(x) > p.R - 60 ? -5 : 5)}" y="${y}" text-anchor="${p.X(x) > p.R - 60 ? 'end' : 'start'}">${t}</text>`;
      svg.innerHTML = s.hist.map((m, i) => `<rect x="${p.X(s.bins[i])}" y="${p.Y(m)}" width="${p.X(s.bins[i + 1]) - p.X(s.bins[i])}" height="${p.B - p.Y(m)}" fill="#C9CDD2" stroke="#14161A" stroke-width=".8" data-tip="${s.bins[i]} to ${s.bins[i + 1]} km/h: ${m}"/>`).join('') + V(s.p85, 'V85', p.T + 15) + (r.limit && r.limit < s.bins.at(-1) ? V(r.limit, 'limit', p.T + 31, '7 4') : '') + p.axes; });
  }
  function flow() {
    const svg = $('#flow'), y = r.flow.vehicles; let p;
    live(svg, () => { p = frame(svg, { x: [0, r.clip.seconds], y: [0, Math.max(4, ...y) * 1.12], h: 240, xl: 'time (s)', yl: 'vehicles in view' }); const pts = y.flatMap((m, i) => [[p.X(i), p.Y(m)], [p.X(Math.min(i + 1, r.clip.seconds)), p.Y(m)]]);
      svg.innerHTML = r.flow.state.map((s, i) => (s === 'slow' || s === 'jammed' ? `<rect x="${p.X(i)}" y="${p.T}" width="${p.X(Math.min(i + 1, r.clip.seconds)) - p.X(i) + 0.4}" height="${p.B - p.T}" fill="${s === 'jammed' ? '#C9CDD2' : '#E6E8EA'}"/>` : '')).join('') + `<path d="${path(pts)}" fill="none" stroke="#14161A" stroke-width="1.5"/>${p.axes}`; cursor(svg, p); }); seekable(svg, () => p);
  }
  function gap() {
    const svg = $('#gap'), x = r.crossing; if (!svg) return; let p;
    live(svg, () => { p = frame(svg, { x: [0, r.clip.seconds], y: [0, 1], h: 110, xl: 'time (s)', yt: [] }); svg.innerHTML = x.safe.map(([a, b]) => `<rect x="${p.X(a)}" y="${p.T}" width="${p.X(b) - p.X(a)}" height="${p.B - p.T}" fill="#0072B2"/>`).join('') + p.axes; cursor(svg, p); }); seekable(svg, () => p);
  }

  if ($('#calib')) $('#calib').onclick = () => calibrate(c, r);
  if (c.demo) return;
  const save = (name, lines) => { const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([lines.join('\n')], { type: 'text/csv' })); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000); };
  $('#csv1').onclick = () => save(`events_${c.id}.csv`, ['no,type,track,other_track,class,start_s,end_s,peak_s,severity,p,rules,isolation_forest,autoencoder,random_forest,label', ...ev.map((e, i) => [i + 1, e.type, e.track, e.other ?? '', e.cls, e.start, e.end, e.peak, e.severity, e.confidence, ...J.map(([k]) => e.judges[k] ?? ''), e.feedback === true ? 'TP' : e.feedback === false ? 'FP' : ''].join(','))]);
  $('#csv2').onclick = () => save(`trajectories_${c.id}.csv`, ['track,class,quality,t_s,x_m,y_m,speed_kmh', ...r.tracks.flatMap((k) => { const o = []; for (let i = 0; i < k.map.length / 2; i++) o.push([k.id, k.cls, k.quality, ((k.tick + 2 * i) / 10).toFixed(1), k.map[2 * i], k.map[2 * i + 1], k.speed[Math.min(2 * i, k.speed.length - 1)]].join(',')); return o; })]);
  $('#print').onclick = () => print();
  $('#del').onclick = () => { dlg.className = ''; dlg.innerHTML = `<h2 id="dlg-title">Delete this recording?</h2><p>The stored copy, event frames and results for ${esc(c.place)} are removed from this ${api.SITE ? 'browser' : 'computer'}. The original file is not touched.</p><div class="row"><button class="btn solid" id="yes">Delete recording</button><button class="btn" data-close>Keep it</button></div>`; dlg.showModal(); $('#yes').onclick = async () => { try { await api.remove(c.id); dlg.close(); toast('Recording deleted'); location.hash = 'recordings'; } catch (x) { toast(x.message); } }; };
}

// ---------------------------------------------------------------- appendix: the notice
function appendix(c) {
  let me = {}; try { me = JSON.parse(localStorage.getItem('lab-notice') || '{}'); } catch { /* fine */ }
  const d = c.filmed ? new Date(c.filmed) : null, date = d && !isNaN(d) ? d.toLocaleDateString('en-IN', { day: '2-digit', month: '2-digit', year: 'numeric' }) : '';
  return `<section id="s6"><h2>Appendix: notice to the authority</h2><p class="prose">A formal notice generated from Table 1, for submission to the traffic police or the municipal corporation. Events labelled FP are omitted. The text can be edited.</p><div class="write"><div>
    <div class="seg" role="group" aria-label="Language" style="margin-bottom:16px">${Object.entries(LANGS).map(([k, [name]], i) => `<button data-l="${k}" lang="${k}" aria-pressed="${!i}">${name}</button>`).join('')}</div>
    <label class="field">Addressee<input id="f-office" placeholder="Traffic Police, Deccan Division" value="${esc(me.office)}"></label><label class="field">Date of recording<input id="f-date" value="${date}"></label><label class="field">Name<input id="f-name" autocomplete="name" value="${esc(me.name)}"></label><label class="field">Telephone<input id="f-phone" autocomplete="tel" inputmode="tel" value="${esc(me.phone)}"></label><button class="btn solid" id="copy">Copy notice</button></div>
    <textarea id="draft" aria-label="Notice" spellcheck="false"></textarea></div></section>`;
}
function draft(c, r) {
  let lang = 'en'; const box = $('#draft'), val = (k) => $(`#f-${k}`).value.trim();
  const write = () => { box.value = letter(lang, c, r, { office: val('office'), date: val('date'), name: val('name'), phone: val('phone') }); box.lang = lang; box.style.height = 'auto'; box.style.height = `${box.scrollHeight + 6}px`; };
  view.redraft = write;
  $$('[data-l]').forEach((b) => (b.onclick = () => { lang = b.dataset.l; $$('[data-l]').forEach((x) => x.setAttribute('aria-pressed', x === b)); write(); }));
  for (const k of ['office', 'date', 'name', 'phone']) $(`#f-${k}`).onchange = () => { try { localStorage.setItem('lab-notice', JSON.stringify({ office: val('office'), name: val('name'), phone: val('phone') })); } catch { /* fine */ } write(); };
  $('#copy').onclick = async () => { try { await navigator.clipboard.writeText(box.value); toast('Notice copied'); } catch { box.select(); toast('Press Ctrl+C to copy the selected text'); } };
  write(); document.fonts?.ready.then(write);
}

// ---------------------------------------------------------------- reference rectangle
function calibrate(c, r) {
  const W = r.clip.width, H = r.clip.height, m = r.road.marks; let P = m ? m.corners.map((p) => [...p]) : [[0.42, 0.45], [0.6, 0.45], [0.78, 0.86], [0.2, 0.86]].map(([x, y]) => [x * W, y * H]);
  dlg.className = 'wide';
  dlg.innerHTML = `<h2 id="dlg-title">Reference rectangle</h2><p>Place the four corners on a rectangle of known size on the road surface. The homography from image to ground plane is then computed directly, and vehicle size is no longer assumed. A traffic lane is usually 3.0 to 3.5 m wide.</p>
    <div class="plane"><img src="${api.media(c, 'frame.jpg')}" alt="Frame from the recording"><svg viewBox="0 0 ${W} ${H}"><polygon fill="rgba(213,94,0,.2)" stroke="#D55E00" stroke-width="${W / 320}"/>${P.map((_, i) => `<circle data-i="${i}" r="${W / 75}" fill="#fff" stroke="#14161A" stroke-width="${W / 300}" tabindex="0" role="slider" aria-label="Corner ${i + 1}"/>`).join('')}</svg></div>
    <form><div class="three"><label class="field">Width, m<input id="m-w" type="number" min="1" max="60" step="0.1" value="${m?.width || 7}" required></label><label class="field">Length along road, m<input id="m-l" type="number" min="1" max="300" step="0.5" value="${m?.length || 20}" required></label><label class="field">Posted limit, km/h<input id="m-k" type="number" min="5" max="160" value="${r.limit || ''}"></label></div>
    <p class="note" role="alert" hidden></p><div class="row"><button class="btn solid">Recompute</button>${m ? '<button type="button" class="btn" id="m-auto">Revert to estimate</button>' : ''}<button type="button" class="btn" data-close>Cancel</button></div></form>`;
  const svg = $('svg', dlg), poly = $('polygon', svg), dots = $$('circle', svg);
  const draw = () => { poly.setAttribute('points', P.map((p) => p.join()).join(' ')); dots.forEach((d, i) => { d.setAttribute('cx', P[i][0]); d.setAttribute('cy', P[i][1]); }); };
  const at = (e) => { const b = svg.getBoundingClientRect(); return [Math.max(0, Math.min(W, ((e.clientX - b.left) / b.width) * W)), Math.max(0, Math.min(H, ((e.clientY - b.top) / b.height) * H))]; };
  let held = -1;
  svg.onpointerdown = (e) => { const [x, y] = at(e); held = P.map((p, i) => [Math.hypot(p[0] - x, p[1] - y), i]).sort((a, q) => a[0] - q[0])[0][1]; svg.setPointerCapture(e.pointerId); svg.onpointermove(e); };
  svg.onpointermove = (e) => { if (held >= 0) { P[held] = at(e); draw(); } }; svg.onpointerup = svg.onpointercancel = () => { held = -1; };
  dots.forEach((d, i) => (d.onkeydown = (e) => { const s = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key]; if (s) { e.preventDefault(); P[i] = [P[i][0] + (s[0] * W) / 200, P[i][1] + (s[1] * W) / 200]; draw(); } }));
  draw(); dlg.showModal();
  const go = async (marks) => {
    const err = $('.note', dlg), b = $('.btn.solid', dlg);
    if (c.demo) { err.textContent = 'Reference recordings are fixed. Add your own recording to calibrate it.'; err.hidden = false; return; }
    b.disabled = true; b.textContent = 'Recomputing';
    try { const next = await api.adjust(c.id, { limit: +$('#m-k').value || null, marks }); dlg.close(); toast(marks ? 'Ground plane recomputed from the reference rectangle' : 'Estimated ground plane restored'); study(c, next); }
    catch (x) { err.textContent = x.message; err.hidden = false; b.disabled = false; b.textContent = 'Recompute'; }
  };
  $('form', dlg).onsubmit = (e) => { e.preventDefault(); go({ corners: P, width: +$('#m-w').value, length: +$('#m-l').value }); };
  if ($('#m-auto')) $('#m-auto').onclick = () => go(null);
}

// ---------------------------------------------------------------- sites
async function sites(me) {
  const own = (await api.checks()).filter((c) => c.status === 'done'), all = own.length ? own : (await api.samples()).filter((c) => c.status === 'done'); if (me !== visit) return;
  const by = new Map(); for (const c of all) { const k = c.place.trim().toLowerCase(); by.set(k, [...(by.get(k) || []), c]); }
  const S = [...by.values()].map((cs) => { const kinds = {}; let n = 0, T = 0; const hour = new Map(); for (const c of cs) { const k = total(c.kinds); n += k; T += c.seconds || 0; for (const [t, q] of Object.entries(c.kinds || {})) kinds[t] = (kinds[t] || 0) + q; const d = new Date(c.filmed); if (c.filmed && !isNaN(d)) { const h = hour.get(d.getHours()) || [0, 0]; hour.set(d.getHours(), [h[0] + k, h[1] + (c.seconds || 0)]); } } return { cs, kinds, n, T, hour }; }).sort((a, b) => b.n / b.T - a.n / a.T);
  view.innerHTML = `<div class="page" style="padding-block:34px 60px"><h1>Sites</h1><p class="prose" style="margin:10px 0 24px">Event rates by site, with 95% Poisson intervals (Byar's approximation). Short recordings give wide intervals. Two sites or two hours should be called different only when their intervals do not overlap.${own.length ? '' : api.VIEW ? ' The table shows the reference recordings.' : ' The table shows the reference recordings until you add your own.'}</p>
    <p class="cap"><b>Table 1.</b> Observed event rates per 10 min of recording.</p><div class="scroll"><table><thead><tr><th class="l">Site</th><th>Recordings</th><th>Observed (min)</th><th>Events</th><th>Rate</th><th>95% interval</th><th class="l">Composition</th></tr></thead><tbody>${S.map((s) => { const [q, lo, hi] = rate(s.n, s.T); return `<tr><td class="l">${esc(s.cs[0].place)}<br><span class="soft">${s.cs.map((c, i) => `<a href="#check-${c.id}">${esc(when(c.filmed)) || `recording ${i + 1}`}</a>`).join('; ')}</span></td><td>${s.cs.length}</td><td>${(s.T / 60).toFixed(1)}</td><td>${s.n}</td><td>${q}</td><td>${lo} to ${hi}</td><td class="l">${Object.entries(s.kinds).map(([k, m]) => `${glyph(k)}${m} ${low(k)}`).join('<br>') || 'none'}</td></tr>`; }).join('')}</tbody></table></div>
    ${S.map((s, i) => !s.hour.size ? `<p class="soft" style="margin-top:22px">${esc(s.cs[0].place)}: no recording time was given, so the rate cannot be shown by hour.</p>` : `<figure style="margin-top:34px"><svg class="plot" data-h="${i}" role="img" aria-label="Event rate by hour"></svg><figcaption><b>Figure ${i + 1}.</b> ${esc(s.cs[0].place)}. Event rate by hour of day with 95% intervals.${s.hour.size < 2 ? ' One hour has been sampled so far. Record the same site at other hours to compare them.' : ''}</figcaption></figure>`).join('')}</div>`;
  S.forEach((s, i) => s.hour.size && live($(`[data-h="${i}"]`), () => { const svg = $(`[data-h="${i}"]`), pts = [...s.hour].map(([h, [n, T]]) => [h, ...rate(n, T).map(Number)]), top = Math.max(5, ...pts.map((p) => p[3])), p = frame(svg, { x: [0, 24], y: [0, top * 1.08], h: 210, xl: 'hour of day', yl: 'events per 10 min', xt: [0, 3, 6, 9, 12, 15, 18, 21, 24].map((v) => [v, String(v).padStart(2, '0')]) });
    svg.innerHTML = p.axes + pts.map(([h, q, lo, hi]) => { const x = p.X(h + 0.5); return `<g data-tip="${h}:00 to ${h + 1}:00, ${q} (${lo} to ${hi})"><path d="M${x} ${p.Y(lo)}V${p.Y(hi)}M${x - 5} ${p.Y(lo)}h10M${x - 5} ${p.Y(hi)}h10" stroke="#14161A" stroke-width="1.3" fill="none"/><circle cx="${x}" cy="${p.Y(q)}" r="5" fill="#14161A"/><rect x="${x - 12}" y="${p.T}" width="24" height="${p.B - p.T}" fill="transparent"/></g>`; }).join(''); }));
}

route();
