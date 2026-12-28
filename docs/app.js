import { find, Gpu } from './gpu.js';
import { View } from './view.js';

const $ = id => document.getElementById(id), stage = $('stage'), canvas = $('view'), slider = $('z');
const W = 1024, H = 576, MOST = 8, PITCH = 2e-3, LAMBDA = 638e-6;
const say = t => { $('state').textContent = t; };
const touch = matchMedia('(pointer: coarse)').matches, still = matchMedia('(prefers-reduced-motion: reduce)').matches;

const SETS = {   // distances in mm for glass 1024 wide, how much each picture counts, and its share of the light
  gates: { count: 7, z: [15, 20, 25, 30, 35, 40, 60], weight: [1, 1, 1, 1, 1.2, 1.5, 2.5], light: .03, steps: 200, inside: true },
  horse: { count: 8, z: [15, 20, 25, 30, 35, 40, 45, 50], light: .06, steps: 200 },
};

let view, card, solver, solverN = 0, worker;
let pics = [], spec = {}, words = '', size = 0, run = 0;   // what is asked for
let z = [], shots = [], ready = false, inside = false;     // what is solved
let at = 0, moving = !still, clock = 0, shown = null, looking = false, look = [0, 0], filming = null, hold = false;

/* pictures */

const sheet = () => Object.assign(document.createElement('canvas'), { width: W, height: H });

function drawWord(word) {
  const c = sheet(), g = c.getContext('2d'), face = s => `bold ${s}px Georgia, "Times New Roman", serif`;
  g.fillStyle = '#000'; g.fillRect(0, 0, W, H);
  g.font = face(100);
  const m = g.measureText(word), s = Math.min(100 * W * .86 / Math.max(m.width, 1), 330);
  g.font = face(s); g.fillStyle = '#fff'; g.textAlign = 'center'; g.textBaseline = 'alphabetic';
  const n = g.measureText(word);
  g.fillText(word, W / 2, H / 2 + (n.actualBoundingBoxAscent - n.actualBoundingBoxDescent) / 2);
  return c;
}

const flip = c => { const g = c.getContext('2d'), d = g.getImageData(0, 0, W, H), b = c.box || [0, 0, W, H]; for (let y = b[1]; y < b[1] + b[3]; y++) for (let x = b[0]; x < b[0] + b[2]; x++) { const i = (y * W + x) * 4; d.data[i] = d.data[i + 1] = d.data[i + 2] = 255 - d.data[i]; } g.putImageData(d, 0, 0); };

// Grey, stretched to the full range, and turned to a negative if the background is bright.
async function drawFile(file) {
  const img = await createImageBitmap(file), c = sheet(), g = c.getContext('2d', { willReadFrequently: true });
  const s = Math.min(W / img.width, H / img.height), w = Math.max(1, Math.round(img.width * s)), h = Math.max(1, Math.round(img.height * s)), x = (W - w) >> 1, y = (H - h) >> 1;
  g.drawImage(img, x, y, w, h);
  const d = g.getImageData(x, y, w, h), p = d.data, grey = new Float32Array(w * h), count = new Uint32Array(256);
  let clear = 0, ink = 0;
  for (let i = 0; i < grey.length; i++) if (p[4 * i + 3] < 128) clear++; else ink += p[4 * i] + p[4 * i + 1] + p[4 * i + 2];
  const paper = clear > grey.length * .02 && ink / (3 * (grey.length - clear || 1)) < 90 ? 255 : 0;   // dark logo on nothing
  for (let i = 0; i < grey.length; i++) { const a = p[4 * i + 3] / 255; grey[i] = (.299 * p[4 * i] + .587 * p[4 * i + 1] + .114 * p[4 * i + 2]) * a + paper * (1 - a); count[Math.min(255, grey[i] | 0)]++; }
  let lo = 0, hi = 255, run = 0; while (lo < 255 && (run += count[lo]) < grey.length * .01) lo++;
  run = 0; while (hi > 0 && (run += count[hi]) < grey.length * .003) hi--;
  if (hi - lo < 8) { lo = 0; hi = 255; }
  let edge = 0, edges = 0;
  for (let i = 0; i < grey.length; i++) { const v = Math.max(0, Math.min(255, (grey[i] - lo) / (hi - lo) * 255)), px = i % w, py = (i / w) | 0; p[4 * i] = p[4 * i + 1] = p[4 * i + 2] = v; p[4 * i + 3] = 255; if (px < 3 || py < 3 || px >= w - 3 || py >= h - 3) { edge += v; edges++; } }
  g.fillStyle = '#000'; g.fillRect(0, 0, W, H); g.putImageData(d, x, y);
  c.box = [x, y, w, h];
  if (edge / edges > 165) flip(c);
  return c;
}

async function drawSet(name) {
  return Promise.all(Array.from({ length: SETS[name].count }, async (_, k) => {
    const img = new Image(); img.src = `pics/${name}${k}.jpg`; await img.decode();
    const c = sheet(); c.getContext('2d').drawImage(img, 0, 0, W, H); return c;
  }));
}

function target(c, n) {   // n x n bytes, the picture in the middle 9/16
  const h = n / 16 * 9, y0 = (n - h) / 2, out = new Uint8Array(n * n), t = Object.assign(document.createElement('canvas'), { width: n, height: h }), g = t.getContext('2d');
  g.imageSmoothingQuality = 'high'; g.drawImage(c, 0, 0, n, h);
  const p = g.getImageData(0, 0, n, h).data;
  for (let i = 0; i < n * h; i++) out[y0 * n + i] = p[4 * i];
  return out;
}

/* solving */

class Cpu {   // same calls as Gpu, answered by a worker
  constructor(n) { this.n = n; this.w = new Worker(new URL('./cpu.js', import.meta.url)); this.wait = new Map(); this.id = 0; this.w.onmessage = ({ data: [id, r] }) => { this.wait.get(id)(r); this.wait.delete(id); }; for (const f of ['set', 'step', 'idle', 'stats', 'settle', 'look', 'phase']) this[f] = (...a) => new Promise(r => { this.wait.set(++this.id, r); this.w.postMessage([this.id, f, f === 'set' ? [{ ...a[0], n }, a[1]] : a]); }); }
  free() { this.w.terminate(); }
}

async function engine(n) {
  if (solver && solverN === n) return solver;
  solver?.free(); solver = null;
  solver = card ? await Gpu.make(card.device, n) : new Cpu(n); solverN = n;
  return solver;
}

function noise(n) {
  let s = 1; const a = new Float32Array(n * n);
  for (let i = 0; i < a.length; i++) { s = s + 0x6D2B79F5 | 0; let t = Math.imul(s ^ s >>> 15, 1 | s); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; a[i] = ((t ^ t >>> 14) >>> 0) / 4294967296 - .5; }
  return a;
}

const spread = K => { const gap = K > 1 ? Math.min(12, 45 / (K - 1)) : 0; return Array.from({ length: K }, (_, k) => (K > 1 ? 15 : 30) + gap * k); };

function exposure(d) {   // straight line between the pictures
  if (d <= z[0]) return shots[0];
  for (let k = 1; k < z.length; k++) if (d <= z[k]) { const f = (d - z[k - 1]) / (z[k] - z[k - 1]); return shots[k - 1] * (1 - f) + shots[k] * f; }
  return shots[z.length - 1];
}

const clearing = () => { view.screen(new Uint8Array(4), 2, 2); shown = null; };
let chain = Promise.resolve();   // one solve at a time, a newer one stops the older
function solve() { const mine = ++run; chain = chain.then(() => mine === run && work(mine)).catch(e => { console.error(e); say('that broke. reload the page to try again.'); }); return chain; }

async function work(mine) {
  await found; if (mine !== run || !pics.length) return;
  ready = false; controls(); filming?.stop(); clearing();
  let n = size || (card ? 1024 : 256);
  const K = pics.length, base = spec.z?.length === K ? spec.z : spread(K);
  for (;;) {
    say(card ? 'getting your graphics card ready.' : 'no webgpu here, so this runs on the processor. it takes a while.');
    const s = await engine(n); if (mine !== run) return;
    z = base.map(d => d * n / 1024); shots = z.map(() => 0); at = 0; clock = 0; marks();
    await s.set({ z, want: pics.map(p => target(p, n)), weight: spec.weight?.length === K ? spec.weight : z.map(() => 1), light: spec.light || .06, y0: n / 32 * 7, y1: n / 32 * 25, pitch: PITCH, lambda: LAMBDA }, noise(n));
    const most = spec.steps || 160;
    // three warm up steps at full speed, three to see how fast this machine is
    let ms = 0, total = most, t0 = performance.now();
    const speed = i => .5 * (.05 + .95 * .5 * (1 + Math.cos(Math.PI * i / total)));
    const warm = card ? 3 : 1;
    for (let i = 0; i < warm; i++) await s.step(speed(i)); await s.idle();
    const t1 = performance.now(); for (let i = warm; i < 2 * warm; i++) await s.step(speed(i)); await s.idle();
    ms = (performance.now() - t1) / warm;
    if (card && !size && n > 512 && ms > 110) { n = 512; continue; }   // too slow, use smaller glass
    total = Math.round(Math.max(card ? 60 : 24, Math.min(most, (card ? 15000 : 24000) / ms)));
    const w = Math.min(n, W); let last = 0;
    for (let i = 2 * warm; i < total; i++) {
      await s.step(speed(i));
      if (performance.now() - last > (card ? 45 : 1200)) {
        const st = await s.stats(); shots = st.map(q => q[0]);
        const px = await s.look(z[0], shots[0], w); if (mine !== run) return;
        view.screen(px, w, w / 16 * 9); shown = null; last = performance.now();
        say(`solving, step ${i + 1} of ${total}`);
      } else if (i % 3 === 0) await s.idle();
      if (mine !== run) return;
    }
    await s.settle(); shots = (await s.stats()).map(q => q[0]); await s.idle();
    const took = (performance.now() - t0) / 1000, list = [];
    for (let k = 0; k < K; k++) { list.push(await s.look(z[k], shots[k], w)); if (mine !== run) return; }
    view.pictures(list, w, w / 16 * 9, z);
    ready = true; at = 0; clock = 0; shown = null; fogged = false; view.solved = n; controls();
    say(`${K === 1 ? 'one picture' : K + ' pictures'} in one glass ${(n * PITCH).toFixed(1)} mm wide. ${total} steps took ${took < 10 ? took.toFixed(1) : Math.round(took)} s on your ${card ? 'graphics card' : 'processor'}.`);
    const deep = card ? 72 : 20; view.fogRoom(256, 144, deep);
    for (let i = 0; i < deep; i++) {
      const d = z[0] + (z[K - 1] - z[0]) * (i + .5) / deep, px = await s.look(d, exposure(d), 256); if (mine !== run) return;
      view.fogSlice(i, px);
    }
    fogged = true; if (spec.inside) inside = true; clock = 0; controls();
    return;
  }
}
let fogged = false;

/* the page */

function controls() {
  $('inside').disabled = !fogged || !ready || z.length < 2; if ($('inside').disabled) inside = false;
  $('flat').setAttribute('aria-pressed', !inside); $('inside').setAttribute('aria-pressed', inside); stage.classList.toggle('in', inside);
  $('film').disabled = $('holo').disabled = !ready || !fogged; if (!ready) { fogged = false; $('film').disabled = true; $('inside').disabled = true; $('saved').hidden = true; }
  $('film').textContent = filming ? 'recording' : 'make a video'; if (filming) $('film').disabled = true;
  $('play').textContent = moving ? 'pause' : 'play'; $('play').disabled = z.length < 2;
  $('link').hidden = !words;
  slider.disabled = z.length < 2 || !!filming;
}

function marks() {
  const [a, b] = [z[0], z[z.length - 1]];
  $('ticks').replaceChildren(...z.map(d => { const i = document.createElement('i'), f = b > a ? (d - a) / (b - a) : .5; i.style.left = `calc(7px + ${f} * (100% - 14px))`; return i; }));
  document.querySelectorAll('#list .mm').forEach((e, k) => { e.textContent = `${+z[k].toFixed(1)} mm`; });
}

function thumbs() {
  $('list').replaceChildren(...pics.map((c, k) => {
    const li = document.createElement('li'), b = document.createElement('button'), t = document.createElement('canvas'), u = document.createElement('div');
    t.width = 312; t.height = 176; t.getContext('2d').drawImage(c, 0, 0, 312, 176);
    b.className = 'pic'; b.type = 'button'; b.setAttribute('aria-label', `move the screen to picture ${k + 1}`); b.append(t); b.onclick = () => { if (ready) { moving = false; at = z.length > 1 ? (z[k] - z[0]) / (z[z.length - 1] - z[0]) : 0; controls(); } };
    u.className = 'under';
    const mm = Object.assign(document.createElement('span'), { className: 'mm' }), inv = Object.assign(document.createElement('button'), { type: 'button', textContent: 'invert' }), del = Object.assign(document.createElement('button'), { type: 'button', textContent: 'remove' });
    inv.setAttribute('aria-label', `invert picture ${k + 1}`); del.setAttribute('aria-label', `remove picture ${k + 1}`);
    inv.onclick = () => { flip(c); thumbs(); solve(); };
    del.onclick = () => { pics.splice(k, 1); own(); };
    u.append(mm, inv); if (pics.length > 1) u.append(del); li.append(b, u); return li;
  }));
}
function own() { spec = { mine: true }; words = ''; $('words').value = ''; inside = false; thumbs(); solve(); }

let asked = 0;   // the last thing someone asked for wins, however long its files took to load
function use(list, s, w = '') { asked++; pics = list; spec = s; words = w; inside = false; $('words').value = w; thumbs(); solve(); }
function speak(text) {
  const all = text.trim().split(/\s+/).filter(Boolean), list = all.slice(0, MOST); if (!list.length) { $('words').focus(); return; }
  if (all.length > MOST) list[MOST - 1] = all.slice(MOST - 1).join(' ');
  use(list.map(drawWord), {}, text.trim()); stage.scrollIntoView({ block: 'nearest', behavior: still ? 'auto' : 'smooth' });
}
async function take(files) {
  const good = [], room = () => MOST - (spec.mine ? pics.length : 0); let bad = 0; asked++;
  for (const f of files) { if (good.length >= room()) break; try { good.push(await drawFile(f)); } catch { bad++; } }
  if (!good.length) { say(bad ? "your browser can't read that file. a jpg or png will work." : `${MOST} pictures is the most this page does. remove one first.`); return; }
  use([...(spec.mine ? pics : []), ...good].slice(0, MOST), { mine: true });
}
const load = async name => { const mine = ++asked, list = await drawSet(name); if (mine === asked) use(list, SETS[name]); };

$('say').onsubmit = e => { e.preventDefault(); speak($('words').value); };
$('choose').onclick = () => $('files').click();
$('files').onchange = e => { take([...e.target.files]); e.target.value = ''; };
document.querySelectorAll('[data-set]').forEach(b => { b.onclick = () => load(b.dataset.set).catch(() => say("couldn't load those pictures. check your connection.")); });
for (const t of ['dragenter', 'dragover']) addEventListener(t, e => { if (e.dataTransfer?.types.includes('Files')) { e.preventDefault(); stage.classList.add('over'); } });
addEventListener('dragleave', e => { if (!e.relatedTarget) stage.classList.remove('over'); });
addEventListener('drop', e => { stage.classList.remove('over'); if (e.dataTransfer?.files.length) { e.preventDefault(); take([...e.dataTransfer.files]); } });
addEventListener('paste', e => { const f = [...(e.clipboardData?.files || [])]; if (f.length) take(f); });
$('play').onclick = () => { moving = !moving; if (moving) clock = back(at); controls(); };
$('flat').onclick = () => { inside = false; shown = null; if (moving) clock = back(at); controls(); };
$('inside').onclick = () => { inside = true; look = [0, 0]; if (moving) clock = back(at); controls(); };
slider.oninput = () => { moving = false; at = slider.value / 1000; controls(); };
$('size').onchange = e => { size = +e.target.value; solve(); };
$('link').onclick = async () => { const u = `${location.origin}${location.pathname}#say=${encodeURIComponent(words)}`; try { await navigator.clipboard.writeText(u); say('link copied. whoever opens it gets your words.'); } catch { history.replaceState(null, '', u); say('the link is in the address bar now.'); } };
addEventListener('hashchange', () => { const t = said(); if (t) { $('words').value = t; speak(t); } });
const said = () => { try { return decodeURIComponent((location.hash.match(/^#say=(.*)$/) || [])[1] || '').slice(0, 80); } catch { return ''; } };

let grab = null;
canvas.onpointerdown = e => { if (inside) { grab = [e.clientX, e.clientY, ...look]; canvas.setPointerCapture(e.pointerId); } };
canvas.onpointermove = e => { if (grab) { look = [Math.max(-1.25, Math.min(1.25, grab[2] + (e.clientX - grab[0]) / canvas.clientWidth * 2.6)), Math.max(-.12, Math.min(.7, grab[3] + (e.clientY - grab[1]) / canvas.clientHeight * 1.4))]; hold = true; } };
canvas.onpointerup = canvas.onpointercancel = () => { grab = null; };

/* the walk. seconds in, 0 to 1 along the slider out */

const ease = f => f * f * (3 - 2 * f), length = () => inside ? 2.4 + 1.15 * (z.length - 1) + 1.8 : 1.9 * z.length;
function where(t) {
  const K = z.length, all = z[K - 1] - z[0];
  if (inside) { const go = 1.15 * (K - 1) + 1.2; return ease(Math.max(0, Math.min(1, (t - 1.2) / go))); }
  const k = Math.min(K - 1, Math.floor(t / 1.9)), f = Math.max(0, (t - k * 1.9 - 1) / .9);
  return k + 1 < K ? (z[k] + (z[k + 1] - z[k]) * ease(f) - z[0]) / all : 1;
}
const swing = t => { const n = length(), r = t % (2 * n); return r < n ? r : 2 * n - r; };   // there and back
function back(a) { let best = 0, err = 9; for (let t = 0; t < length(); t += .05) { const e = Math.abs(where(t) - a); if (e < err - 1e-4) { err = e; best = t; } } return best; }

async function screen(d) {
  looking = true; const w = Math.min(solverN, W), mine = run;
  try { const px = await solver.look(d, exposure(d), w); if (mine === run && ready) { view.screen(px, w, w / 16 * 9); shown = d; } } finally { looking = false; }
}

let before = 0, visible = true;
new IntersectionObserver(e => { visible = e[e.length - 1].isIntersecting; }).observe(stage);
function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min(.1, (now - before) / 1000); before = now;
  if (!visible && !filming) return;
  if (ready && z.length > 1 && (moving || filming)) { clock += dt; at = where(filming ? Math.min(clock, length()) : swing(clock)); if (filming && clock > length() + .1) filming.stop(); }
  const d = z.length ? z[0] + (z[z.length - 1] - z[0]) * at : 0;
  if (document.activeElement !== slider || moving) slider.value = at * 1000;
  if (z.length) { $('mm').textContent = `${d.toFixed(1)} mm`; slider.setAttribute('aria-valuetext', `${d.toFixed(1)} mm`); }
  if (ready) document.querySelectorAll('#list .pic').forEach((e, k) => e.classList.toggle('on', Math.abs(z[k] - d) < .4));
  if (ready && !inside && !looking && d !== shown) screen(d);
  if (ready || !inside) { const sway = hold || still ? 0 : Math.sin(now / 2600) * .05; view.draw(inside && ready, d, [look[0] + sway, look[1]], now / 1000); }
}

/* taking it away */

const save = (blob, name) => { const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: name }); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 60000); };

$('film').onclick = () => {
  const type = ['video/mp4;codecs=avc1.640028', 'video/mp4;codecs=avc1.42E01F', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm'].find(t => window.MediaRecorder?.isTypeSupported(t));
  if (!type) { say("this browser can't record video. chrome, edge and safari can."); return; }
  const was = [canvas.width, canvas.height]; if (card && !touch) { canvas.width = 1920; canvas.height = 1080; }
  const r = new MediaRecorder(canvas.captureStream(60), { mimeType: type, videoBitsPerSecond: 16e6 }), parts = [], ext = type.includes('mp4') ? 'mp4' : 'webm';
  r.ondataavailable = e => { if (e.data.size) parts.push(e.data); };
  let done = false;
  filming = { stop() { if (!done) { done = true; r.stop(); } } };
  r.onstop = () => {
    filming = null; [canvas.width, canvas.height] = was; clock = 0; controls();
    const blob = new Blob(parts, { type: type.split(';')[0] }), a = $('saved');
    URL.revokeObjectURL(a.href); a.href = URL.createObjectURL(blob); a.download = `shero.${ext}`; a.hidden = !ready;
    if (!ready) return;
    say(ext === 'mp4' ? 'the video is ready.' : 'the video is ready. it is a webm, which x does not take. chrome, edge and safari make an mp4.');
    if (!touch) a.click();
  };
  $('saved').hidden = true; clock = 0; at = 0; controls(); r.start(500); say(`recording, about ${Math.round(length())} seconds. keep this tab open.`);
};
document.addEventListener('visibilitychange', () => { if (document.hidden && filming) filming.stop(); });

$('holo').onclick = async () => {   // the file `shero show` reads
  const K = z.length, n = solverN, turn = await solver.phase(), head = 8 + 12 + 16 + 16 * K, b = new ArrayBuffer(head + 4 * n * n), v = new DataView(b);
  [...'SHERO001'].forEach((c, i) => v.setUint8(i, c.charCodeAt(0)));
  [n, 0, K].forEach((x, i) => v.setInt32(8 + 4 * i, x, true)); [PITCH, LAMBDA, ...z, ...shots].forEach((x, i) => v.setFloat64(20 + 8 * i, x, true));
  for (let i = 0; i < turn.length; i++) v.setFloat32(head + 4 * i, turn[i] * 2 * Math.PI, true);
  save(new Blob([b]), 'shero.holo');
};

/* begin */

let opened; const found = new Promise(r => { opened = r; });   // no solving before we know what to solve on
(async () => {
  try { view = new View(canvas); } catch (e) { console.error(e); say('this browser has no webgl2, so there is nothing to draw with.'); return; }
  if (touch) { canvas.width = 960; canvas.height = 540; }
  requestAnimationFrame(frame);
  card = /[?&]cpu\b/.test(location.search) ? null : await find();
  if (card) { card.device.lost.then(i => { if (i.reason !== 'destroyed') { run++; ready = false; controls(); say('the graphics card stopped answering. reload the page.'); } }); card.device.addEventListener('uncapturederror', e => console.error(e.error.message)); }
  $('size').append(new Option('auto', 0), ...(card ? card.sizes : [256, 512]).map(n => new Option(`${n} x ${n}`, n)));
  opened(); if (asked) return;
  const t = said();
  if (t) { $('words').value = t; speak(t); } else await load('gates').catch(() => say("couldn't load the example. type a few words instead."));
})();
