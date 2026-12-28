// shero's solver in webgpu. The same plan as src/fused.cu: every shader ends one
// transform, does its bit of work on the numbers it already holds, and starts the
// next, so each picture costs two trips through memory.
//
// Two things differ from cuda. Phases are kept in turns, not radians. And the
// propagation phase comes from a table worked out in float64 by javascript, since
// wgsl does not promise the exact fma that `transfer` needs.

const T = 256;   // threads per line

function fft(M) {
  const B = M / (4 * T), Q = M / 4;
  const stages = [];
  let p = 1;
  for (; p * 4 <= M; p *= 4) {
    const step = M / (4 * p);
    stages.push(`
  for (var b = 0u; b < ${B}u; b++) {
    let j = li + b * ${T}u; let k = j & ${p - 1}u;
    let a0 = s[j]; let a1 = spin(s[j + ${Q}u], k * ${step}u, dir);
    let a2 = spin(s[j + ${2 * Q}u], k * ${2 * step}u, dir); let a3 = spin(s[j + ${3 * Q}u], k * ${3 * step}u, dir);
    let e = a0 + a2; let f = a0 - a2; let g = a1 + a3; let d = (a1 - a3) * dir;
    let h = vec2f(-d.y, d.x);
    v[b * 4u] = e + g; v[b * 4u + 1u] = f + h; v[b * 4u + 2u] = e - g; v[b * 4u + 3u] = f - h;
  }
  workgroupBarrier();
  for (var b = 0u; b < ${B}u; b++) {
    let j = li + b * ${T}u; let k = j & ${p - 1}u; let o = (j - k) * 4u + k;
    s[o] = v[b * 4u]; s[o + ${p}u] = v[b * 4u + 1u]; s[o + ${2 * p}u] = v[b * 4u + 2u]; s[o + ${3 * p}u] = v[b * 4u + 3u];
  }
  workgroupBarrier();`);
  }
  if (p < M) stages.push(`
  for (var b = 0u; b < ${2 * B}u; b++) {
    let j = li + b * ${T}u; let a0 = s[j]; let a1 = spin(s[j + ${M / 2}u], j, dir);
    v[b * 2u] = a0 + a1; v[b * 2u + 1u] = a0 - a1;
  }
  workgroupBarrier();
  for (var b = 0u; b < ${2 * B}u; b++) {
    let j = li + b * ${T}u; s[j] = v[b * 2u]; s[j + ${M / 2}u] = v[b * 2u + 1u];
  }
  workgroupBarrier();`);
  return `
var<workgroup> s: array<vec2f, ${M}>;
fn mul(a: vec2f, b: vec2f) -> vec2f { return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
fn mulc(a: vec2f, b: vec2f) -> vec2f { return vec2f(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y); }
fn spin(a: vec2f, k: u32, dir: f32) -> vec2f { let w = tw[k]; return mul(a, vec2f(w.x, w.y * dir)); }
fn fft(li: u32, dir: f32) {
  var v: array<vec2f, ${4 * B}>;${stages.join('')}
}
// exp(2 pi i t). Written out, because wgsl lets sin and cos be off by 5e-4.
fn cis(t0: f32) -> vec2f {
  let t = t0 - round(t0); let q = round(t * 4.0); let x = (t - q * 0.25) * 6.283185307179586; let y = x * x;
  let sn = x * (1.0 + y * (-1.6666667e-1 + y * (8.3333333e-3 + y * (-1.9841270e-4 + y * 2.7557319e-6))));
  let cs = 1.0 + y * (-0.5 + y * (4.1666667e-2 + y * (-1.3888889e-3 + y * (2.4801587e-5 - y * 2.7557319e-7))));
  switch (i32(q) & 3) {
    case 0 { return vec2f(cs, sn); }
    case 1 { return vec2f(-sn, cs); }
    case 2 { return vec2f(-cs, -sn); }
    default { return vec2f(sn, -cs); }
  }
}`;
}

// what: 'rw' storage we write, 'r' storage we only read, 'u' uniform
const SHADERS = N => {
  const M = 2 * N, own = M / T, half = N / T, main = '@compute @workgroup_size(256) fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32)';
  const each = (count, body) => `for (var c = 0u; c < ${count}u; c++) { let i = li + c * ${T}u; ${body} }`;
  const col = (first, mid, uses) => ({
    uses: [['tw', 'r', 'vec2f'], ...uses],
    code: `
const NORM = ${1 / (M * M)};
fn at(kx: u32, ky: u32) -> u32 { return min(ky, ${M}u - ky) * ${N + 1}u + min(kx, ${M}u - kx); }
fn way(t: f32) -> vec2f { return select(cis(t) * NORM, vec2f(0), t > 1.0); }
${main} {
  let kx = wg.x;
  ${first ? each(own, `s[i] = vec2f(0); if (i < ${N}u) { s[i] = W[i * ${M}u + kx]; }`) + 'workgroupBarrier(); fft(li, -1.0);' : ''}
  ${each(own, `let g = kx * ${M}u + i; ${mid}`)}
  ${/s\[i\] =/.test(mid) ? 'workgroupBarrier(); fft(li, 1.0);' + each(half, `${uses.some(u => u[0] === 'V') ? 'V' : 'W'}[i * ${M}u + kx] = s[i];`) : ''}
}`});
  const W = ['W', 'rw', 'vec2f'], U = ['U', 'rw', 'vec2f'], G = ['G', 'rw', 'vec2f'], done = ['done', 'r', 'f32'], next = ['next', 'r', 'f32'];
  const row = `let y = wg.x * ${M}u;`, load = each(own, 's[i] = W[y + i];') + 'workgroupBarrier(); fft(li, 1.0);', save = 'workgroupBarrier(); fft(li, -1.0);' + each(own, 'W[y + i] = s[i];');
  const mask = (start, grad) => ({
    uses: [['tw', 'r', 'vec2f'], W, ['turn', 'rw', 'f32'], ...(start ? [] : [['mom', 'rw', 'vec2f'], ['a', 'u', 'array<vec4f, 2>']])],
    code: `${main} { ${row} ${start ? '' : load}
  ${each(half, `let at = wg.x * ${N}u + i; var t = turn[at];
    ${start ? '' : `let u = cis(t); let g = s[i].y * u.x - s[i].x * u.y;
    ${grad ? 'mom[at] = vec2f(g, 0);' : `let m = vec2f(a[0].y * mom[at].x + (1.0 - a[0].y) * g, a[0].z * mom[at].y + (1.0 - a[0].z) * g * g);
    mom[at] = m; t -= a[0].x * m.x * a[1].x / (sqrt(m.y * a[1].y) + a[0].w); turn[at] = t - round(t);`}`}
    ${grad ? '' : `s[i] = cis(t); s[i + ${N}u] = vec2f(0);`}`)}
  ${grad ? '' : save} }`});
  return {
    start: mask(true), update: mask(false), gradient: mask(false, true),
    first: col(true, 'let v = s[i]; U[g] = v; s[i] = mul(v, way(next[at(kx, i)]));', [W, U, next]),
    middle0: col(true, 'G[g] = mulc(s[i], way(done[at(kx, i)])); s[i] = mul(U[g], way(next[at(kx, i)]));', [W, U, G, done, next]),
    middle: col(true, 'G[g] += mulc(s[i], way(done[at(kx, i)])); s[i] = mul(U[g], way(next[at(kx, i)]));', [W, U, G, done, next]),
    last0: col(true, 's[i] = mulc(s[i], way(done[at(kx, i)]));', [W, done]),
    last: col(true, 's[i] = G[g] + mulc(s[i], way(done[at(kx, i)]));', [W, G, done]),
    spectrum: col(true, 'U[g] = s[i];', [W, U]),
    show: col(false, 's[i] = mul(U[g], way(next[at(kx, i)]));', [['V', 'rw', 'vec2f'], U, next]),
    // p = weight, first row, end row, plane. sums holds one entry per row, expose adds them up.
    loss: {
      uses: [['tw', 'r', 'vec2f'], W, ['want', 'r', 'u32'], ['shot', 'r', 'vec4f'], ['sums', 'rw', 'vec2f'], ['p', 'u', 'vec4f']],
      code: `${main} { ${row} ${load}
  let e = shot[u32(p.w)].x; let inside = f32(wg.x) >= p.y && f32(wg.x) < p.z; var sum = vec2f(0);
  ${each(half, `let at = wg.x * ${N}u + i; let a = f32((want[at >> 2u] >> ((at & 3u) * 8u)) & 255u) / 255.0;
    let q = dot(s[i], s[i]); let r = sqrt(q);
    if (inside) { sum += vec2f(a * r, q); s[i] *= 2.0 * p.x * e * (e - a / max(r, 1e-12)); } else { s[i] = vec2f(0); }
    s[i + ${N}u] = vec2f(0);`)}
  ${save} workgroupBarrier(); s[li] = sum; workgroupBarrier();
  if (li == 0u) { var all = vec2f(0); for (var i = 0u; i < ${T}u; i++) { all += s[i]; } sums[u32(p.w) * ${N}u + wg.x] = all; } }`},
    // aa: sum of the squared picture, and the exposure it may not pass
    expose: {
      uses: [['sums', 'r', 'vec2f'], ['aa', 'r', 'vec2f'], ['shot', 'rw', 'vec4f']],
      code: `@compute @workgroup_size(1) fn main(@builtin(workgroup_id) wg: vec3u) {
  var t = vec2f(0); for (var i = 0u; i < ${N}u; i++) { t += sums[wg.x * ${N}u + i]; }
  let a = aa[wg.x]; shot[wg.x] = vec4f(select(0.0, min(t.x / t.y, a.y), t.y > 0.0), t, a.x); }`},
    screen: {
      uses: [['tw', 'r', 'vec2f'], ['V', 'r', 'vec2f'], ['light', 'rw', 'f32']],
      code: `${main} { ${row} ${each(own, 's[i] = V[y + i];')} workgroupBarrier(); fft(li, 1.0);
  ${each(half, `light[wg.x * ${N}u + i] = dot(s[i], s[i]);`)} }`},
    // averages the light over each output pixel, as a camera would. d = width, block, first row, exposure
    develop: {
      uses: [['light', 'r', 'f32'], ['px', 'rw', 'u32'], ['d', 'u', 'vec4f']],
      code: `@compute @workgroup_size(16, 4) fn main(@builtin(global_invocation_id) id: vec3u) {
  let w = u32(d.x); let b = u32(d.y); if (id.x * 4u >= w) { return; } var word = 0u;
  for (var c = 0u; c < 4u; c++) { var sum = 0.0;
    for (var j = 0u; j < b; j++) { for (var i = 0u; i < b; i++) { sum += light[(u32(d.z) + id.y * b + j) * ${N}u + (id.x * 4u + c) * b + i]; } }
    word |= u32(255.0 * min(1.0, d.w * sqrt(sum / f32(b * b))) + 0.5) << (c * 8u); }
  px[id.y * (w / 4u) + id.x] = word; }`},
  };
};

export async function find() {   // the graphics card, or nothing
  try {
    const card = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!card || card.info?.isFallbackAdapter || card.isFallbackAdapter || card.limits.maxComputeInvocationsPerWorkgroup < T) return null;
    const l = card.limits, big = l.maxComputeWorkgroupStorageSize >= 32768 && l.maxStorageBufferBindingSize >= 1 << 27;
    const need = { maxComputeWorkgroupStorageSize: big ? 32768 : 16384, maxComputeInvocationsPerWorkgroup: T };
    const device = await card.requestDevice({ requiredLimits: need });
    return { device, sizes: big ? [512, 1024, 2048] : [512, 1024], name: card.info?.vendor || '' };
  } catch { return null; }
}

export class Gpu {
  static async make(device, n) {
    const g = new Gpu();
    Object.assign(g, { dev: device, n, m: 2 * n, own: [], pipe: {} });
    const defs = SHADERS(n), S = GPUShaderStage.COMPUTE, head = fft(2 * n);
    g.defs = defs;
    await Promise.all(Object.entries(defs).map(async ([name, d]) => {
      const kind = { r: 'read-only-storage', rw: 'storage', u: 'uniform' };
      const layout = device.createBindGroupLayout({ entries: d.uses.map((u, i) => ({ binding: i, visibility: S, buffer: { type: kind[u[1]] } })) });
      const vars = d.uses.map(([id, k, t], i) => `@group(0) @binding(${i}) var<${k === 'u' ? 'uniform' : k === 'r' ? 'storage, read' : 'storage, read_write'}> ${id}: ${k === 'u' ? t : `array<${t}>`};`).join('\n');
      const module = device.createShaderModule({ label: name, code: vars + (d.uses[0][0] === 'tw' ? head : '') + d.code });
      g.pipe[name] = await device.createComputePipelineAsync({ label: name, layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }), compute: { module, entryPoint: 'main' } });
    }));
    const m = g.m, tw = new Float32Array(2 * m);
    for (let i = 0; i < m; i++) { tw[2 * i] = Math.cos(2 * Math.PI * i / m); tw[2 * i + 1] = Math.sin(2 * Math.PI * i / m); }
    g.b = {
      tw: g.buf(8 * m, tw), U: g.buf(8 * m * m), G: g.buf(8 * m * m), W: g.buf(8 * n * m), V: g.buf(8 * n * m),
      turn: g.buf(4 * n * n), mom: g.buf(8 * n * n), a: g.buf(32, null, 'u'), light: g.buf(4 * n * n),
      px: g.buf(n * n), look: g.buf(4 * (n + 1) ** 2), d: g.buf(16, null, 'u'),
    };
    return g;
  }

  buf(size, data, kind) {
    const b = this.dev.createBuffer({ size, usage: (kind === 'u' ? GPUBufferUsage.UNIFORM : GPUBufferUsage.STORAGE) | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    if (data) this.dev.queue.writeBuffer(b, 0, data);
    this.own.push(b);
    return b;
  }

  // How far the phase of each flat wave turns on the way to z, as a quarter table.
  // 2 marks waves past the band limit (Matsushima and Shimobaba 2009).
  table(z) {
    const { n, m } = this, { pitch, lambda } = this.job, w = m * pitch, side = n + 1;
    if (!this.root) {
      this.root = new Float64Array(side * side);
      for (let y = 0; y < side; y++) for (let x = 0; x < side; x++) {
        const f2 = (x * x + y * y) / (w * w);
        this.root[y * side + x] = f2 / (1 / lambda + Math.sqrt(1 / (lambda * lambda) - f2));
      }
    }
    const out = this.scratch ||= new Float32Array(side * side), top = Math.min(n, Math.floor(w / (lambda * Math.sqrt(1 + (2 * z / w) ** 2))));
    out.fill(2);
    for (let y = 0; y <= top; y++) for (let x = 0, i = y * side; x <= top; x++, i++) {
      const t = -z * this.root[i];
      out[i] = t - Math.floor(t + 0.5);
    }
    return out;
  }

  // job: { z, want: [Uint8Array n*n], weight, light, y0, y1, pitch, lambda }, start in turns
  set(job, start) {
    const { n, dev } = this, K = job.z.length;
    for (const b of this.planes || []) b.destroy();
    const keep = this.own; this.own = [];
    this.job = job; this.K = K; this.iter = 0; this.groups = {}; this.root = null;
    const aa = new Float32Array(2 * K);
    this.k = job.z.map((z, k) => {
      let sum = 0;
      for (const v of job.want[k]) sum += v * v;
      sum /= 255 * 255;
      aa[2 * k] = sum; aa[2 * k + 1] = Math.sqrt(sum / (job.light * n * n));
      return { tab: this.buf(4 * (n + 1) ** 2, this.table(z)), want: this.buf(n * n, job.want[k]), p: this.buf(16, new Float32Array([job.weight[k] / (sum || 1), job.y0, job.y1, k]), 'u') };
    });
    Object.assign(this.b, { aa: this.buf(8 * K, aa), shot: this.buf(16 * K), sums: this.buf(8 * K * n) });
    this.planes = this.own; this.own = keep;
    dev.queue.writeBuffer(this.b.turn, 0, start);
    const e = dev.createCommandEncoder();
    e.clearBuffer(this.b.mom);
    this.pass(e, [['start', n]]);
    dev.queue.submit([e.finish()]);
  }

  bind(name, extra, key) {
    return this.groups[key] ||= this.dev.createBindGroup({ layout: this.pipe[name].getBindGroupLayout(0), entries: this.defs[name].uses.map((u, i) => ({ binding: i, resource: { buffer: extra?.[u[0]] || this.b[u[0]] } })) });
  }

  pass(enc, list) {
    const c = enc.beginComputePass();
    for (const [name, count, extra, key, y] of list) {
      c.setPipeline(this.pipe[name]);
      c.setBindGroup(0, this.bind(name, extra, name + (key ?? '')));
      c.dispatchWorkgroups(count, y || 1);
    }
    c.end();
  }

  // everything but the last row pass, which either moves the glass or reads the gradient
  plan(end) {
    const { n, m, K, k } = this, list = [['first', m, { next: k[0].tab }]];
    for (let i = 0; i < K; i++) {
      list.push(['loss', n, { want: k[i].want, p: k[i].p }, i]);
      const more = i + 1 < K, at = (more ? 'middle' : 'last') + (i ? '' : '0');
      list.push([at, m, { done: k[i].tab, next: more ? k[i + 1].tab : null }, i]);
    }
    list.push(['expose', K], [end, n]);
    return list;
  }

  step(lr) {
    const i = ++this.iter, t = Math.max(1, i - 1), b1 = 0.9, b2 = 0.99;
    // the first pass only measures the exposure, its gradient is all zeros
    this.dev.queue.writeBuffer(this.b.a, 0, new Float32Array([i === 1 ? 0 : lr / (2 * Math.PI), b1, b2, 1e-10, 1 / (1 - b1 ** t), 1 / (1 - b2 ** t), 0, 0]));
    const e = this.dev.createCommandEncoder();
    this.pass(e, this.plan('update'));
    this.dev.queue.submit([e.finish()]);
  }
  idle() { return this.dev.queue.onSubmittedWorkDone(); }

  async read(buffer, bytes, Type) {
    const pool = this.pool ||= {}, to = pool[bytes]?.pop() || this.dev.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const e = this.dev.createCommandEncoder();
    e.copyBufferToBuffer(buffer, 0, to, 0, bytes);
    this.dev.queue.submit([e.finish()]);
    await to.mapAsync(GPUMapMode.READ);
    const out = new Type(to.getMappedRange().slice(0));
    to.unmap();
    (pool[bytes] ||= []).push(to);
    return out;
  }

  // [exposure, sum a|u|, sum |u|^2, sum a^2] for each picture, from the last step
  async stats() { const f = await this.read(this.b.shot, 16 * this.K, Float32Array); return this.k.map((_, i) => f.slice(4 * i, 4 * i + 4)); }

  // brings the spectrum and the exposures up to date with the final glass
  settle() {
    const e = this.dev.createCommandEncoder(), list = this.plan('gradient').slice(0, -1);
    this.pass(e, [...list, ['start', this.n], ['spectrum', this.m]]);
    this.dev.queue.submit([e.finish()]);
  }

  // the screen at z as w bytes across, from the glass of the last step
  async look(z, exposure, w) {
    const { n, m, b, job } = this, block = n / w, h = (job.y1 - job.y0) / block, q = this.dev.queue;
    q.writeBuffer(b.look, 0, this.table(z));
    q.writeBuffer(b.d, 0, new Float32Array([w, block, job.y0, exposure]));
    const e = this.dev.createCommandEncoder();
    this.pass(e, [['show', m, { next: b.look }], ['screen', n], ['develop', Math.ceil(w / 64), null, '', Math.ceil(h / 4)]]);
    q.submit([e.finish()]);
    return this.read(b.px, w * h, Uint8Array);
  }

  phase() { return this.read(this.b.turn, 4 * this.n * this.n, Float32Array); }
  light() { return this.read(this.b.light, 4 * this.n * this.n, Float32Array); }

  free() {
    for (const b of [...this.own, ...(this.planes || []), ...Object.values(this.pool || {}).flat()]) b.destroy();
  }
}
