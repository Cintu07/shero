// A camera that can leave the optical axis and look at the light from the side.
//
// Thin screens hang at the solved distances, and one more can be anywhere. Each shows
// the light the mask really puts there. Fog fills the space between them, lit by the
// same field sampled at SLICES distances. Everything adds, nothing casts a shadow.
//
// World units are millimetres: the glass is at z = 0, light travels along +z, y is up.
#include "common.h"
#include <algorithm>
#include <functional>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {

constexpr int SLICES = 512, MAXK = 32;
constexpr float FOG_TOP = 4.f;  // brightest amplitude the 8 bit fog can hold

struct V { float x, y, z; };
__host__ __device__ V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__host__ __device__ V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__host__ __device__ V operator*(V a, float s) { return {a.x * s, a.y * s, a.z * s}; }
__host__ __device__ float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__host__ __device__ V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
__host__ __device__ V unit(V a) { return a * (1.f / sqrtf(dot(a, a))); }

// One line of input. Two camera positions, for motion blur.
struct Shot {
    float zs, ws;                       // the moving screen and its brightness
    V eye0, look0, eye1, look1;
    float fov, aperture, focus;         // horizontal, degrees; lens radius and distance in mm
    float fog, glass, floor;
    float w[MAXK];                      // brightness of each fixed screen
};

struct Scene {
    int K, w, h;
    float half, tall, ground, depth;    // half width of the glass, half height of the picture, floor height, fog length
    float top;                          // fog ceiling
    float z[MAXK], s2[MAXK], ss2;       // exposure squared
    cudaTextureObject_t fine[MAXK], small[MAXK], screen, screen_small, fog, phase, phase_small;
};

struct Rng {
    uint32_t s;
    __device__ float next() {
        s = s * 747796405u + 2891336453u;
        uint32_t w = ((s >> ((s >> 28) + 4)) ^ s) * 277803737u;
        return ((w >> 22) ^ w) * 2.3283064e-10f;
    }
};

// Light on one screen where the ray crosses it. `spread` is the pixel size there in mm.
__device__ float sheet(const Scene& c, cudaTextureObject_t fine, cudaTextureObject_t small, float s2, float x, float y, float spread) {
    if (fabsf(x) >= c.half || fabsf(y) >= c.tall) return 0;
    const float u = .5f + .5f * x / c.half, v = .5f - .5f * y / c.half;
    const float mix = fminf(1.f, fmaxf(0.f, spread * 300.f - .8f));
    float I = 0;
    if (mix < 1) I += (1 - mix) * tex2D<float>(fine, u, v);
    if (mix > 0) I += mix * tex2D<float>(small, u, v);
    // The screens have no hard border, or it would show as a line in the dark.
    const float side = fminf(c.half - fabsf(x), c.tall - y) / (.12f * c.half), foot = (y - c.ground) / (.02f * c.half);
    return I * s2 * fminf(1.f, side) * fminf(1.f, fmaxf(0.f, foot));
}

__device__ float trace(const Scene& c, const Shot& s, V o, V d, float far, float cone, float before, Rng& r) {
    float L = 0;
    if (fabsf(d.z) > 1e-6f) {
        for (int k = -1; k <= c.K; k++) {
            const float w = k < 0 ? s.glass : k == c.K ? s.ws : s.w[k];
            if (w <= 0) continue;
            const float t = ((k < 0 ? 0.f : k == c.K ? s.zs : c.z[k]) - o.z) / d.z;
            if (t <= 0 || t >= far) continue;
            const float x = o.x + t * d.x, y = o.y + t * d.y, spread = (t + before) * cone;
            if (k >= 0) {
                L += w * (k == c.K ? sheet(c, c.screen, c.screen_small, c.ss2, x, y, spread)
                                   : sheet(c, c.fine[k], c.small[k], c.s2[k], x, y, spread));
            } else if (fabsf(x) < c.half && fabsf(y) < c.half) {
                const float u = .5f + .5f * x / c.half, v = .5f - .5f * y / c.half;
                const float p = tex2D<float>(spread > .004f ? c.phase_small : c.phase, u, v);
                const float edge = c.half - fmaxf(fabsf(x), fabsf(y));
                L += w * (.03f + .55f * p * p * p + 1.6f * expf(-edge / .035f));
            }
        }
    }
    if (s.fog > 0) {
        // Where the ray is inside the beam's box.
        float a = 0, b = far;
        const float lo[3] = {-c.half, c.ground, 0}, hi[3] = {c.half, c.top, c.depth};
        const float oo[3] = {o.x, o.y, o.z}, dd[3] = {d.x, d.y, d.z};
        for (int i = 0; i < 3; i++) {
            const float q = 1.f / (fabsf(dd[i]) < 1e-7f ? 1e-7f : dd[i]);
            const float t0 = (lo[i] - oo[i]) * q, t1 = (hi[i] - oo[i]) * q;
            a = fmaxf(a, fminf(t0, t1));
            b = fminf(b, fmaxf(t0, t1));
        }
        if (b > a) {
            constexpr int STEPS = 10;
            const float dt = (b - a) / STEPS, j = r.next();
            float sum = 0;
            for (int i = 0; i < STEPS; i++) {
                const V p = o + d * (a + (i + j) * dt);
                const float A = FOG_TOP * tex3D<float>(c.fog, .5f + .5f * p.x / c.half, .5f - .5f * p.y / c.half, p.z / c.depth);
                sum += A * A;
            }
            L += s.fog * sum * dt;
        }
    }
    return L;
}

__global__ void k_fly(Scene c, Shot s, int spp, uint32_t seed, uint8_t* out) {
    const int px = blockIdx.x * blockDim.x + threadIdx.x, py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= c.w || py >= c.h) return;
    Rng r{(uint32_t)(py * c.w + px) * 9781u + seed * 26699u};
    r.next();
    const float half = tanf(.5f * s.fov * 3.14159265f / 180), cone = 2 * half / c.w;
    float sum = 0;
    for (int i = 0; i < spp; i++) {
        const float t = (i + r.next()) / spp;
        const V eye = s.eye0 + (s.eye1 - s.eye0) * t, look = s.look0 + (s.look1 - s.look0) * t;
        const V f = unit(look - eye), right = unit(cross(V{0, 1, 0}, f)), up = cross(f, right);
        const float sx = (2 * (px + r.next()) / c.w - 1) * half, sy = (c.h - 2 * (py + r.next())) / c.w * half;
        const float ang = 6.2831853f * r.next(), rad = s.aperture * sqrtf(r.next());
        const V lens = right * (rad * cosf(ang)) + up * (rad * sinf(ang));
        const V o = eye + lens, d = unit((f + right * sx + up * sy) * s.focus - lens);
        float far = 1e9f, mirror = 0;
        if (d.y < -1e-6f && o.y > c.ground) far = (c.ground - o.y) / d.y;
        float L = trace(c, s, o, d, far, cone, 0, r);
        if (far < 1e8f && s.floor > 0) {
            // Polished black stone: a reflection that blurs with the distance it travels.
            const float g = 1 + d.y;
            mirror = s.floor * (.10f + .90f * g * g * g * g * g);
            const V p = o + d * far;
            const V e = unit(V{d.x + .012f * (r.next() + r.next() - 1), -d.y * (1 + .10f * (r.next() + r.next() - 1)), d.z + .012f * (r.next() + r.next() - 1)});
            L += mirror * trace(c, s, V{p.x, c.ground + 1e-4f, p.z}, e, 1e9f, cone, far, r);
        }
        sum += fminf(L, 12.f);          // one hot speck must not own the pixel
    }
    const float L = sum / spp, v = sqrtf(L);
    const float film = v < .7f ? v : .7f + .3f * (1 - expf(-(v - .7f) / .3f));
    out[(size_t)py * c.w + px] = (uint8_t)(fminf(254.99f, 255 * film + r.next()));
}

__global__ void k_shrink(const float* I, int n, int by, float* out) {
    const int m = n / by, x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= m || y >= m) return;
    float a = 0;
    for (int j = 0; j < by; j++)
        for (int i = 0; i < by; i++) a += I[(size_t)(y * by + j) * n + x * by + i];
    out[(size_t)y * m + x] = a / (by * by);
}

__global__ void k_fog(const float* I, int n, int m, uint8_t* out) {
    const int by = n / m, x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= m || y >= m) return;
    float a = 0;
    for (int j = 0; j < by; j++)
        for (int i = 0; i < by; i++) a += I[(size_t)(y * by + j) * n + x * by + i];
    out[y * m + x] = (uint8_t)(255 * fminf(1.f, sqrtf(a / (by * by)) / FOG_TOP) + .5f);
}

__global__ void k_phase(const float* phi, int n, float* out) {
    const size_t i = (size_t)(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < (size_t)n * n) out[i] = isnan(phi[i]) ? 0.f : .5f + .5f * cosf(phi[i]);
}

template <class K, class... A>
void over(K* kernel, int w, int h, A... args) {
    kernel<<<dim3((w + 15) / 16, (h + 15) / 16), dim3(16, 16)>>>(args...);
    CU(cudaGetLastError());
}

struct Picture {
    cudaArray_t mem = nullptr;
    cudaTextureObject_t tex = 0;
    int n;
    explicit Picture(int n_) : n(n_) {
        auto fmt = cudaCreateChannelDesc<float>();
        CU(cudaMallocArray(&mem, &fmt, n, n));
        cudaResourceDesc res{};
        res.resType = cudaResourceTypeArray;
        res.res.array.array = mem;
        cudaTextureDesc t{};
        t.addressMode[0] = t.addressMode[1] = cudaAddressModeClamp;
        t.filterMode = cudaFilterModeLinear;
        t.normalizedCoords = 1;
        CU(cudaCreateTextureObject(&tex, &res, &t, nullptr));
    }
    Picture(const Picture&) = delete;
    ~Picture() { cudaDestroyTextureObject(tex); cudaFreeArray(mem); }
    void fill(const float* dev) { CU(cudaMemcpy2DToArray(mem, 0, 0, dev, n * 4, n * 4, n, cudaMemcpyDeviceToDevice)); }
};

}  // namespace

int run_fly(const Holo& h, Viewer& v, const std::function<double(double)>& exposure, int w, int hgt, int spp, bool wide) {
    const int n = h.n, K = (int)h.z.size(), by = 4, FOG = std::min(n, 1024);
    if (K > MAXK) { fprintf(stderr, "fly takes at most %d pictures\n", MAXK); return 2; }
    Buf<float> phi(h.phi.size()), I(h.phi.size()), tiny((size_t)(n / by) * (n / by));
    CU(cudaMemcpy(phi, h.phi.data(), phi.bytes(), cudaMemcpyHostToDevice));
    v.load(phi, h.levels);

    Scene c{};
    c.K = K; c.w = w; c.h = hgt;
    c.half = (float)(.5 * n * h.pitch);
    c.tall = c.half * 9 / 16;
    c.ground = -c.tall * .965f;
    c.top = wide ? c.tall : c.half;
    c.depth = (float)(*std::max_element(h.z.begin(), h.z.end()) * 1.06);

    std::vector<std::unique_ptr<Picture>> keep;
    auto pair = [&](cudaTextureObject_t& fine, cudaTextureObject_t& small) {
        keep.push_back(std::make_unique<Picture>(n));
        keep.push_back(std::make_unique<Picture>(n / by));
        fine = keep[keep.size() - 2]->tex;
        small = keep.back()->tex;
        return keep.size() - 2;
    };
    auto fill = [&](size_t at) {
        keep[at]->fill(I);
        over(k_shrink, n / by, n / by, (const float*)I.p, n, by, tiny.p);
        keep[at + 1]->fill(tiny);
    };
    for (int k = 0; k < K; k++) {
        c.z[k] = (float)h.z[k];
        const double e = exposure(h.z[k]);
        c.s2[k] = (float)(e * e);
        v.intensity(h.z[k], I);
        fill(pair(c.fine[k], c.small[k]));
    }
    const size_t moving = pair(c.screen, c.screen_small);
    k_phase<<<(unsigned)((h.phi.size() + 255) / 256), 256>>>(phi.p, n, I.p);
    CU(cudaGetLastError());
    fill(pair(c.phase, c.phase_small));

    // The space between, slice by slice.
    cudaArray_t vol;
    cudaTextureObject_t fog;
    auto fmt = cudaCreateChannelDesc<unsigned char>();
    CU(cudaMalloc3DArray(&vol, &fmt, make_cudaExtent(FOG, FOG, SLICES)));
    {
        Buf<uint8_t> slice((size_t)FOG * FOG);
        for (int i = 0; i < SLICES; i++) {
            v.intensity((i + .5) / SLICES * c.depth, I);
            over(k_fog, FOG, FOG, (const float*)I.p, n, FOG, slice.p);
            cudaMemcpy3DParms p{};
            p.srcPtr = make_cudaPitchedPtr(slice.p, FOG, FOG, FOG);
            p.dstArray = vol;
            p.dstPos = make_cudaPos(0, 0, i);
            p.extent = make_cudaExtent(FOG, FOG, 1);
            p.kind = cudaMemcpyDeviceToDevice;
            CU(cudaMemcpy3D(&p));
        }
    }
    cudaResourceDesc res{};
    res.resType = cudaResourceTypeArray;
    res.res.array.array = vol;
    cudaTextureDesc td{};
    for (auto& m : td.addressMode) m = cudaAddressModeClamp;
    td.filterMode = cudaFilterModeLinear;
    td.readMode = cudaReadModeNormalizedFloat;
    td.normalizedCoords = 1;
    CU(cudaCreateTextureObject(&fog, &res, &td, nullptr));
    c.fog = fog;

#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    Buf<uint8_t> dev((size_t)w * hgt);
    std::vector<uint8_t> px(dev.n);
    double last = -1;
    int rc = 0;
    for (uint32_t frame = 0;; frame++) {
        // zs ws | eye look | eye look at the shutter's close | fov aperture focus | fog glass floor | w[K]
        float in[20 + MAXK];
        int got = 0;
        while (got < 20 + K && scanf("%f", in + got) == 1) got++;
        if (got < 20 + K) { rc = got ? 2 : 0; break; }
        Shot s{in[0], in[1], {in[2], in[3], in[4]}, {in[5], in[6], in[7]}, {in[8], in[9], in[10]}, {in[11], in[12], in[13]},
               in[14], in[15], in[16], in[17], in[18], in[19]};
        std::copy(in + 20, in + 20 + K, s.w);
        if (s.ws > 0 && s.zs != last) {
            v.intensity(s.zs, I);
            fill(moving);
            const double e = exposure(s.zs);
            c.ss2 = (float)(e * e);
            last = s.zs;
        }
        over(k_fly, w, hgt, c, s, spp, frame + 1, dev.p);
        CU(cudaMemcpy(px.data(), dev, dev.bytes(), cudaMemcpyDeviceToHost));
        if (fwrite(px.data(), 1, px.size(), stdout) != px.size()) { rc = 1; break; }
        fflush(stdout);
    }
    cudaDestroyTextureObject(fog);
    cudaFreeArray(vol);
    return rc;
}
