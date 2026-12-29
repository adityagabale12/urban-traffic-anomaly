// One door to the data. The same pages run on the local app, which asks the Python server,
// and on the public website, where engine/desk.js does the work inside the visitor's browser.

// A page marked data-view only shows the finished examples, for hosts that cannot carry the models.
const root = document.documentElement;
export const VIEW = root.hasAttribute('data-view'), SITE = VIEW || root.hasAttribute('data-site');
const desk = SITE && !VIEW ? await import('./engine/desk.js') : null;
const cache = new Map();

async function get(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || 'This page could not be loaded. Check that the program is still running.');
  return r.json();
}
async function send(method, url, body) {
  const r = await fetch(url, { method, headers: body ? { 'Content-Type': 'application/json' } : {}, body: body && JSON.stringify(body) });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || 'That did not work. Try again.');
  return r.status === 204 ? null : r.json();
}
const once = (url) => { if (!cache.has(url)) cache.set(url, get(url).catch((e) => { cache.delete(url); throw e; })); return cache.get(url); };

export const samples = () => once('demo/checks.json');
export const diagram = () => once('demo/diagram.json');
export const checks = async () => (VIEW ? [] : SITE ? desk.checks() : get('api/checks'));
export const exam = async () => (SITE ? { ...(await once('demo/exam.json')), feedback: VIEW ? [] : await desk.verdicts() } : get('api/exam'));
const isSample = async (id) => (await samples()).find((s) => s.id === id);

export async function check(id) { const s = await isSample(id); if (!s && VIEW) throw new Error('There is no recording at this address.'); return s || (SITE ? desk.check(id) : get(`api/checks/${id}`)); }
export async function result(id) {
  const s = await isSample(id);
  return s ? structuredClone(await once(`demo/${id}/result.json`)) : SITE ? desk.result(id) : get(`api/checks/${id}/result`);
}
export const media = (c, what, v = '') => (c.sample && c.demo ? `demo/${c.id}/${what === 'video' ? c.video : what}` : SITE ? desk.url(c.id, what) : `api/checks/${c.id}/${what}${v && `?v=${v}`}`);
export const remove = (id) => (SITE ? desk.remove(id) : send('DELETE', `api/checks/${id}`));
export const adjust = (id, body) => (SITE ? desk.adjust(id, body) : send('POST', `api/checks/${id}/adjust`, body));
export const feedback = (id, n, correct) => (SITE ? desk.feedback(id, n, correct) : send('PUT', `api/checks/${id}/incidents/${n}`, { correct }));
export const watch = (id, canvas) => desk?.watch(id, canvas);
export const enough = (id) => desk?.enough(id);

export function upload(form, onProgress) {
  if (SITE) return desk.upload(form, onProgress);
  return new Promise((ok, no) => {
    const x = new XMLHttpRequest();
    x.open('POST', 'api/checks');
    x.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    x.onload = () => {
      let d = {}; try { d = JSON.parse(x.responseText); } catch { /* not json */ }
      if (x.status === 201) ok(d); else no(new Error(typeof d.detail === 'string' ? d.detail : 'The video could not be added. Try a different file.'));
    };
    x.onerror = () => no(new Error('The program is not responding. Check that it is still running, then try again.'));
    x.send(form);
  });
}
