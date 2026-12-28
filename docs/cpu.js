// The same solver on the processor, for browsers without webgpu. Runs as a worker.
let n, m, K, job, tw, rev, root, U, G, W, V, turn, m1, m2, tabs, aa, shot, iter;
const cx = len => [new Float32Array(len), new Float32Array(len)];

function setup() {
  m = 2 * n; const bits = Math.log2(m);
  tw = cx(m / 2); rev = new Uint32Array(m);
  for (let i = 0; i < m / 2; i++) { tw[0][i] = Math.cos(2 * Math.PI * i / m); tw[1][i] = Math.sin(2 * Math.PI * i / m); }
  for (let i = 0; i < m; i++) { let r = 0; for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b); rev[i] = r; }
  [U, G, W, V] = [cx(m * m), cx(m * m), cx(n * m), cx(n * m)];
}

// One line in place, radix 2.
const lr = new Float32Array(8192), li = new Float32Array(8192);
function fft(dir) {
  for (let i = 0; i < m; i++) { const j = rev[i]; if (j > i) { let t = lr[i]; lr[i] = lr[j]; lr[j] = t; t = li[i]; li[i] = li[j]; li[j] = t; } }
  for (let i = 0; i < m; i += 2) { const a = lr[i + 1], b = li[i + 1]; lr[i + 1] = lr[i] - a; li[i + 1] = li[i] - b; lr[i] += a; li[i] += b; }
  for (let h = 2; h < m; h *= 2) {
    const step = m / (2 * h);
    for (let k = 0; k < h; k++) {
      const c = tw[0][k * step], s = dir * tw[1][k * step];
      for (let i = k; i < m; i += 2 * h) {
        const j = i + h, a = lr[j] * c - li[j] * s, b = lr[j] * s + li[j] * c;
        lr[j] = lr[i] - a; li[j] = li[i] - b; lr[i] += a; li[i] += b;
      }
    }
  }
}

function table(z) {
  const side = n + 1, w = m * job.pitch, lam = job.lambda;
  if (!root) {
    root = new Float64Array(side * side);
    for (let y = 0; y < side; y++) for (let x = 0; x < side; x++) { const f2 = (x * x + y * y) / (w * w); root[y * side + x] = f2 / (1 / lam + Math.sqrt(1 / (lam * lam) - f2)); }
  }
  const [c, s] = cx(side * side), top = Math.min(n, Math.floor(w / (lam * Math.sqrt(1 + (2 * z / w) ** 2)))), k = 1 / (m * m);
  for (let y = 0; y <= top; y++) for (let x = 0; x <= top; x++) { const i = y * side + x, p = -2 * Math.PI * ((z * root[i]) % 1); c[i] = Math.cos(p) * k; s[i] = Math.sin(p) * k; }
  return [c, s];
}

function spread() {   // glass to W
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) { const p = turn[y * n + x]; lr[x] = Math.cos(p); li[x] = Math.sin(p); }
    lr.fill(0, n, m); li.fill(0, n, m); fft(-1);
    W[0].set(lr.subarray(0, m), y * m); W[1].set(li.subarray(0, m), y * m);
  }
}

// Columns. Finish one plane (done), start another (next), as in gpu.js.
function columns(done, next, { first, fresh, to = W } = {}) {
  for (let x = 0; x < m; x++) {
    const ax = x <= n ? x : m - x, g = x * m;
    if (first || done) {
      for (let y = 0; y < n; y++) { lr[y] = W[0][y * m + x]; li[y] = W[1][y * m + x]; }
      lr.fill(0, n, m); li.fill(0, n, m); fft(-1);
    }
    if (first) { U[0].set(lr.subarray(0, m), g); U[1].set(li.subarray(0, m), g); }
    if (done) for (let y = 0; y < m; y++) {
      const i = (y <= n ? y : m - y) * (n + 1) + ax, c = done[0][i], s = done[1][i];
      const a = lr[y] * c + li[y] * s + (fresh ? 0 : G[0][g + y]), b = li[y] * c - lr[y] * s + (fresh ? 0 : G[1][g + y]);
      if (next) { G[0][g + y] = a; G[1][g + y] = b; } else { lr[y] = a; li[y] = b; }
    }
    if (next) for (let y = 0; y < m; y++) {
      const i = (y <= n ? y : m - y) * (n + 1) + ax, c = next[0][i], s = next[1][i], a = U[0][g + y], b = U[1][g + y];
      lr[y] = a * c - b * s; li[y] = a * s + b * c;
    }
    if (!next && !done) continue;
    fft(1);
    for (let y = 0; y < n; y++) { to[0][y * m + x] = lr[y]; to[1][y * m + x] = li[y]; }
  }
}

function loss(k) {
  const e = shot[k][0], w = job.weight[k] / (aa[k] || 1), want = job.want[k];
  let au = 0, uu = 0;
  for (let y = 0; y < n; y++) {
    if (y < job.y0 || y >= job.y1) { W[0].fill(0, y * m, y * m + m); W[1].fill(0, y * m, y * m + m); continue; }
    lr.set(W[0].subarray(y * m, y * m + m)); li.set(W[1].subarray(y * m, y * m + m)); fft(1);
    for (let x = 0; x < n; x++) {
      const a = want[y * n + x] / 255, q = lr[x] * lr[x] + li[x] * li[x], r = Math.sqrt(q), g = 2 * w * e * (e - a / Math.max(r, 1e-12));
      au += a * r; uu += q; lr[x] *= g; li[x] *= g;
    }
    lr.fill(0, n, m); li.fill(0, n, m); fft(-1);
    W[0].set(lr.subarray(0, m), y * m); W[1].set(li.subarray(0, m), y * m);
  }
  return [uu > 0 ? Math.min(au / uu, Math.sqrt(aa[k] / (job.light * n * n))) : 0, au, uu, aa[k]];
}

function planes() {
  columns(null, tabs[0], { first: true });
  const now = [];
  for (let k = 0; k < K; k++) { now.push(loss(k)); columns(tabs[k], tabs[k + 1], { fresh: k === 0 }); }
  shot = now;
}

const act = {
  set(j, start) {
    if (n !== j.n) { n = j.n; setup(); }
    job = j; K = j.z.length; root = null; iter = 0;
    tabs = j.z.map(table); aa = j.want.map(t => { let s = 0; for (const v of t) s += v * v; return s / 65025; });
    turn = start.map(t => t * 2 * Math.PI); m1 = new Float32Array(n * n); m2 = new Float32Array(n * n); shot = tabs.map(() => [0, 0, 0, 0]);
    spread();
  },
  step(rate) {
    planes();
    const i = ++iter, t = Math.max(1, i - 1), c1 = 1 / (1 - .9 ** t), c2 = 1 / (1 - .99 ** t);
    if (i === 1) rate = 0;
    for (let y = 0; y < n; y++) {
      lr.set(W[0].subarray(y * m, y * m + m)); li.set(W[1].subarray(y * m, y * m + m)); fft(1);
      for (let x = 0; x < n; x++) {
        const at = y * n + x, g = li[x] * Math.cos(turn[at]) - lr[x] * Math.sin(turn[at]);
        m1[at] = .9 * m1[at] + .1 * g; m2[at] = .99 * m2[at] + .01 * g * g;
        turn[at] -= rate * m1[at] * c1 / (Math.sqrt(m2[at] * c2) + 1e-10);
      }
    }
    spread();
  },
  idle() {},
  stats: () => shot,
  settle() { planes(); spread(); columns(null, null, { first: true }); },
  look(z, exposure, w) {
    columns(null, table(z), { to: V });
    const b = n / w, h = (job.y1 - job.y0) / b, sum = new Float32Array(w * h), px = new Uint8Array(w * h);
    for (let y = 0; y < h * b; y++) {
      const o = (job.y0 + y) * m;
      lr.set(V[0].subarray(o, o + m)); li.set(V[1].subarray(o, o + m)); fft(1);
      for (let x = 0; x < n; x++) sum[(y / b | 0) * w + (x / b | 0)] += lr[x] * lr[x] + li[x] * li[x];
    }
    for (let i = 0; i < px.length; i++) px[i] = Math.min(255, 255 * exposure * Math.sqrt(sum[i] / (b * b)) + .5);
    return px;
  },
  phase: () => turn.map(p => p / (2 * Math.PI)),
};
onmessage = ({ data: [id, what, args] }) => postMessage([id, act[what](...args)]);
