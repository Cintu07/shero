// Draws what the solver found. `z` picks a distance. Seen flat, the canvas is a
// screen held there. Seen from inside, the camera sits just in front of that
// screen, and the light on both sides of it is in the picture too.

const VERT = `#version 300 es
out vec2 uv; void main() { vec2 p = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.; uv = p; gl_Position = vec4(p * 2. - 1., 0, 1); }`;
const INK = `
vec3 red(float a) { a = max(a, 0.); return vec3(1., .055, .03) * a + vec3(0., .5, .36) * pow(min(a, 1.4), 3.) * .4; }
float hash(vec2 p) { vec3 q = fract(vec3(p.xyx) * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }`;
const FLAT = `#version 300 es
precision highp float; in vec2 uv; out vec4 c; uniform sampler2D screen;
${INK}
void main() { c = vec4(red(texture(screen, vec2(uv.x, 1. - uv.y)).r * 1.08), 1); }`;
const INSIDE = `#version 300 es
precision highp float; precision highp sampler3D; precision highp sampler2DArray;
in vec2 uv; out vec4 c;
uniform sampler3D fog; uniform sampler2DArray pics; uniform sampler2D screen;
uniform float at[8]; uniform int K; uniform float deep, here, time; uniform vec2 look, size;
${INK}
const float H = .28125, D = .75;
// the picture plane is 1 x .5625, the floor is a mirror at its bottom edge
vec2 on(vec3 p, out float dim) {
  dim = 1.;
  if (p.y < -H) { float d = -H - p.y; dim = .34 * exp(-d * 3.2); p.y = -H + d; p.x += .0035 * sin(d * 90. + p.z * 7. + time * 1.3) * min(1., d * 9.); }
  vec2 q = vec2(p.x + .5, .5 - p.y / (2. * H)), e = min(q, 1. - q);
  dim *= smoothstep(0., .02, e.x) * step(0., q.y);
  return q;
}
void main() {
  vec2 s = (uv - .5) * vec2(1., size.y / size.x);
  float a = look.x, b = look.y;
  mat3 turn = mat3(cos(a), 0, -sin(a), 0, 1, 0, sin(a), 0, cos(a)) * mat3(1, 0, 0, 0, cos(b), sin(b), 0, -sin(b), cos(b));
  vec3 rd = normalize(turn * vec3(s.x, s.y, D)), eye = vec3(0, 0, here) - turn * vec3(0, 0, D);
  if (eye.y < -H + .03) eye.y = -H + .03;
  float sum = 0., dim;
  for (int k = 0; k < K; k++) {
    float t = (at[k] - eye.z) / rd.z; if (t <= 0.) continue;
    vec2 q = on(eye + rd * t, dim); if (dim <= 0.) continue;
    float v = textureGrad(pics, vec3(q, float(k)), dFdx(s) * t / D, dFdy(s) * t / D).r;
    float gone = smoothstep(.12, .62, t);              // screens we have walked through
    sum += v * v * dim * gone * mix(.5, 1., exp(-abs(at[k] - here) * 2.2));
  }
  float z0 = (-.25 - eye.z) / rd.z, z1 = (deep + .25 - eye.z) / rd.z;
  float near = max(min(z0, z1), .05), far = min(max(z0, z1), 9.);
  const int N = 60; float dt = (far - near) / float(N), t = near + dt * hash(gl_FragCoord.xy + fract(time) * 61.), f = 0.;
  if (far > near) for (int i = 0; i < N; i++, t += dt) {
    vec3 p = eye + rd * t; vec2 q = on(p, dim);
    if (dim <= 0. || p.z < 0. || p.z > deep) continue;
    float v = texture(fog, vec3(q, p.z / deep)).r; f += v * v * dim * smoothstep(.05, .5, t);
  }
  sum += f * dt * .42;
  float v = sqrt(1. - exp(-sum * 1.5));
  v *= 1. - .35 * dot(uv - .5, uv - .5) * 2.;
  c = vec4(red(v) + (hash(gl_FragCoord.xy + fract(time * 1.7) * 97.) - .5) * .022, 1);
}`;

export class View {
  constructor(canvas) {
    const gl = this.gl = canvas.getContext('webgl2', { alpha: false, antialias: false, preserveDrawingBuffer: true });
    if (!gl) throw new Error('no webgl2');
    this.canvas = canvas;
    const make = frag => {
      const p = gl.createProgram();
      for (const [type, text] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, frag]]) { const s = gl.createShader(type); gl.shaderSource(s, text); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); gl.attachShader(p, s); }
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
      const at = {};
      for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const n = gl.getActiveUniform(p, i).name; at[n.replace('[0]', '')] = gl.getUniformLocation(p, n); }
      return { p, at };
    };
    this.flat = make(FLAT); this.inside = make(INSIDE);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    this.tex = {};
    for (const [name, kind, unit] of [['screen', gl.TEXTURE_2D, 0], ['pics', gl.TEXTURE_2D_ARRAY, 1], ['fog', gl.TEXTURE_3D, 2]]) {
      this.tex[name] = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(kind, this.tex[name]);
      for (const k of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T, gl.TEXTURE_WRAP_R]) gl.texParameteri(kind, k, gl.CLAMP_TO_EDGE);
      gl.texParameteri(kind, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(kind, gl.TEXTURE_MIN_FILTER, name === 'fog' ? gl.LINEAR : gl.LINEAR_MIPMAP_LINEAR);
    }
  }
  screen(px, w, h) {
    const gl = this.gl; gl.activeTexture(gl.TEXTURE0);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, w, h, 0, gl.RED, gl.UNSIGNED_BYTE, px); gl.generateMipmap(gl.TEXTURE_2D);
  }
  pictures(list, w, h, z) {
    const gl = this.gl; gl.activeTexture(gl.TEXTURE1);
    gl.texImage3D(gl.TEXTURE_2D_ARRAY, 0, gl.R8, w, h, list.length, 0, gl.RED, gl.UNSIGNED_BYTE, null);
    list.forEach((px, k) => gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, k, w, h, 1, gl.RED, gl.UNSIGNED_BYTE, px));
    gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
    this.z = z; this.deep = Math.max(1, .62 * (z.length - 1));
  }
  fogRoom(w, h, d) { const gl = this.gl; gl.activeTexture(gl.TEXTURE2); gl.texImage3D(gl.TEXTURE_3D, 0, gl.R8, w, h, d, 0, gl.RED, gl.UNSIGNED_BYTE, new Uint8Array(w * h * d)); this.room = [w, h]; }
  fogSlice(i, px) { const gl = this.gl; gl.activeTexture(gl.TEXTURE2); gl.texSubImage3D(gl.TEXTURE_3D, 0, 0, 0, i, ...this.room, 1, gl.RED, gl.UNSIGNED_BYTE, px); }
  draw(inside, z, look, time) {
    const gl = this.gl, { p, at } = inside ? this.inside : this.flat, { width: w, height: h } = this.canvas;
    gl.viewport(0, 0, w, h); gl.useProgram(p); gl.uniform1i(at.screen, 0);
    if (inside) {
      const [a, b] = [this.z[0], this.z[this.z.length - 1]], put = v => b > a ? (v - a) / (b - a) * this.deep : 0;
      gl.uniform1i(at.pics, 1); gl.uniform1i(at.fog, 2); gl.uniform1i(at.K, this.z.length); gl.uniform1fv(at.at, this.z.map(put));
      gl.uniform1f(at.deep, this.deep); gl.uniform1f(at.here, put(z)); gl.uniform1f(at.time, time % 1000); gl.uniform2f(at.look, ...look); gl.uniform2f(at.size, w, h);
    }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }
}
