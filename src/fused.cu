// The fused engine.
//
// Buffers, for a grid of M x M with M = 2n:
//   U     M x M  complex   spectrum of the light leaving the mask
//   G     M x M  complex   gradient, summed over planes in frequency space
//   W     n x M  complex   the one working field, used by every plane in turn
//   phi, m, v    n x n     the mask and the optimiser's moments
//   ring  3 n x n bytes    targets, streamed from host memory
// Nothing here grows with the number of planes.
//
// One step over K planes is 2K + 2 trips through memory:
//   column:  FFT W, store U,                 then U * H_0     -> inverse FFT -> W
//   row:     inverse FFT W, loss, d loss/du, FFT -> W                     (per plane)
//   column:  FFT W, G += conj(H_k) W,        then U * H_{k+1} -> inverse FFT -> W
//   row:     inverse FFT W, Adam update of phi, exp(i phi), FFT -> W
// The mask and the window are both n wide, so half of every transform is known to
// be zero (or not needed) and W only ever holds n of its M rows.
#include "common.h"
#include "fft.h"
#include <algorithm>

namespace {

struct Optics {
    float q;     // (lambda * frequency step)^2
    float norm;  // 1/M^2, folded into H so no pass exists just to normalise
};

struct Plane {
    float hi, lo;    // a = z lambda df^2 / 2, in turns, as an unevaluated sum
    float hi4, lo4;  // b = a (lambda df)^2 / 4, likewise
    float kmax;      // band limit, in frequency steps
};

Plane make_plane(double z, double lambda, double window) {
    const double a = 0.5 * z * lambda / (window * window);
    // Matsushima and Shimobaba 2009: past this frequency the phase of H turns
    // faster than the grid can sample.
    const double r = 2 * z / window, limit = 1.0 / (lambda * sqrt(1 + r * r));
    const double b = 0.25 * a * (lambda / window) * (lambda / window);
    const float hi = (float)a, hi4 = (float)b;
    return {hi, (float)(a - hi), hi4, (float)(b - hi4), (float)(limit * window)};
}

// (hi + lo) * x in turns, whole turns removed. The fma recovers what the product
// rounded off, so nothing is lost before the integer part goes.
DEV float turns(float hi, float lo, float x) {
    const float t = hi * x;
    return (t - rintf(t)) + (fmaf(hi, x, -t) + lo * x);
}

// Free space transfer function. The textbook phase, z sqrt(1/lambda^2 - f^2), is
// about 1e5 turns, and float32 can only hold that to 0.01 of a turn. So:
//   drop z/lambda, a constant that no intensity can see;
//   split the rest, with q = (lambda f)^2 and d = 1 + sqrt(1 - q), into
//     a k^2                             up to a few thousand turns, done exactly
//     b k^4                             up to a few tens, done exactly
//     a k^2 q^2 (2 + d) / (4 d^3)       under one turn, plain float32 is plenty
// The three add up to the full square root, not a paraxial approximation of it.
template <int M>
DEV c32 transfer(int ix, int iy, Plane p, Optics o) {
    const float kx = (float)(ix < M / 2 ? ix : ix - M), ky = (float)(iy < M / 2 ? iy : iy - M);
    const float k2 = fmaf(kx, kx, ky * ky), q = o.q * k2;
    if (q >= 1.f || fabsf(kx) > p.kmax || fabsf(ky) > p.kmax) return mk(0, 0);
    const float d = 1.f + sqrtf(1.f - q);
    const float k4 = k2 * k2, k4_lost = fmaf(k2, k2, -k4);
    const float rest = p.hi * k2 * q * q * (2.f + d) / (4.f * d * d * d);
    // kx^2 and ky^2 are exact floats up to 4096^2. Their sum need not be.
    return cis(-(turns(p.hi, p.lo, kx * kx) + turns(p.hi, p.lo, ky * ky) + turns(p.hi4, p.lo4, k4) +
                 p.hi4 * k4_lost + rest)) * o.norm;
}

// W is stored in 4 x 4 tiles of 128 bytes. A row block reads 4 rows at a time and
// a column block 4 columns at a time, so both directions touch whole cache lines.
template <int M>
DEV int tile(int y, int x) {
    return ((y >> 2) * (M >> 2) + (x >> 2)) * 16 + (y & 3) * 4 + (x & 3);
}

DEV float quantise(float phi, float levels) {
    const float two_pi = 6.283185307179586f;
    return levels > 0 ? rintf(phi * levels / two_pi) * two_pi / levels : phi;
}

DEV c32 expi(float phi) {
    float s, c;
    sincosf(phi, &s, &c);
    return mk(c, s);
}

DEV void add_sums(Sums* out, float au, float uu, float aa) {
    // Combine across the warp first: one atomic per warp instead of 32.
    for (int off = 16; off; off >>= 1) {
        au += __shfl_xor_sync(~0u, au, off);
        uu += __shfl_xor_sync(~0u, uu, off);
        aa += __shfl_xor_sync(~0u, aa, off);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&out->au, (double)au);
        atomicAdd(&out->uu, (double)uu);
        atomicAdd(&out->aa, (double)aa);
    }
}

enum RowMode { Start, Update, Gradient };
struct AdamK { float lr, b1, b2, eps, c1, c2; };

// Row pass at the mask. Start: phase -> field -> FFT. Update: finish the adjoint,
// step the phase, and go straight into the next iteration's forward transform.
template <int LOGM, int MODE>
__global__ __launch_bounds__(1024) void row_mask(c32* W, float* phi, float* m1, float* m2,
                                                 float* grad, AdamK a, float levels) {
    using F = Fft<LOGM>;
    extern __shared__ float sh[];
    const int c = threadIdx.x % F::B, t = threadIdx.x / F::B;
    const int y = blockIdx.x * F::B + c;
    c32 v[16];
    if (MODE != Start) {
        for (int i = 0; i < 16; i++) v[i] = W[tile<F::M>(y, t + i * F::T)];
        F::template run<+1, false>(v, sh, t, c);
    }
    for (int i = 0; i < 8; i++) {
        const int at = y * F::N + t + i * F::T;
        float p = phi[at];
        if (MODE != Start) {
            c32 u0 = expi(quantise(p, levels));
            float g = v[i].y * u0.x - v[i].x * u0.y;  // Im(g0 conj(u0))
            if (MODE == Gradient) {
                grad[at] = g;
            } else {
                float m = fmaf(a.b1, m1[at], (1 - a.b1) * g);
                float s = fmaf(a.b2, m2[at], (1 - a.b2) * g * g);
                m1[at] = m;
                m2[at] = s;
                p -= a.lr * (m * a.c1) / (sqrtf(s * a.c2) + a.eps);
                phi[at] = p;
            }
        }
        v[i] = expi(quantise(p, levels));
        // A phase of NaN is a place with no glass: it lets nothing through.
        if (MODE == Start && p != p) v[i] = mk(0, 0);
        v[i + 8] = mk(0, 0);
    }
    F::template run<-1, true>(v, sh, t, c);
    for (int i = 0; i < 16; i++) W[tile<F::M>(y, t + i * F::T)] = v[i];
}

// Row pass at one screen: field, loss, gradient of the loss, back to frequency.
//   L_k = weight * sum (s |u| - a)^2,   dL/du* ~ 2 weight s (s |u| - a) u/|u|
template <int LOGM>
__global__ __launch_bounds__(1024) void row_loss(c32* W, const uint8_t* target, const Sums* prev,
                                                 const float* fixed, Sums* out, float weight,
                                                 float power, int y0, int y1) {
    using F = Fft<LOGM>;
    extern __shared__ float sh[];
    const int c = threadIdx.x % F::B, t = threadIdx.x / F::B;
    const int y = blockIdx.x * F::B + c;
    c32 v[16];
    for (int i = 0; i < 16; i++) v[i] = W[tile<F::M>(y, t + i * F::T)];
    F::template run<+1, false>(v, sh, t, c);

    // Exposure: the best one for the previous iteration, already on the device.
    const float s = fixed ? *fixed : (float)prev->scale(power);
    float au = 0, uu = 0, aa = 0;
    for (int i = 0; i < 8; i++) {
        v[i + 8] = mk(0, 0);
        if (y < y0 || y >= y1) {  // out of frame: any light may land here
            v[i] = mk(0, 0);
            continue;
        }
        float a = target[y * F::N + t + i * F::T] * (1.f / 255.f);
        float p = fmaf(v[i].x, v[i].x, v[i].y * v[i].y);
        float r = sqrtf(p);
        au += a * r; uu += p; aa += a * a;
        v[i] = v[i] * (2 * weight * s * (s - a / fmaxf(r, 1e-12f)));
    }
    add_sums(out, au, uu, aa);
    F::template run<-1, true>(v, sh, t, c);
    for (int i = 0; i < 16; i++) W[tile<F::M>(y, t + i * F::T)] = v[i];
}

enum ColMode { First, Middle, Last, Spectrum, Show };

// Column pass: closes one plane and opens the next. U and G are only ever touched
// here, so they are laid out in the order this kernel's threads read them.
template <int LOGM, int MODE>
__global__ __launch_bounds__(1024) void col(c32* W, c32* U, c32* G, Plane done, Plane next,
                                            Optics o, int fresh) {
    using F = Fft<LOGM>;
    extern __shared__ float sh[];
    const int tid = threadIdx.x, c = tid % F::B, t = tid / F::B;
    const int kx = blockIdx.x * F::B + c;
    const size_t base = (size_t)blockIdx.x * F::B * F::M + tid;
    c32 v[16];
    if (MODE != Show) {
        for (int i = 0; i < 8; i++) {
            v[i] = W[tile<F::M>(t + i * F::T, kx)];
            v[i + 8] = mk(0, 0);
        }
        F::template run<-1, true>(v, sh, t, c);
    }
    for (int i = 0; i < 16; i++) {
        const size_t at = base + (size_t)i * F::THREADS;
        const int ky = t + i * F::T;
        if (MODE == First || MODE == Spectrum) U[at] = v[i];
        if (MODE == Middle || MODE == Last) {
            c32 g = cmulc(v[i], transfer<F::M>(kx, ky, done, o));
            if (!fresh) g = g + G[at];
            if (MODE == Middle) G[at] = g; else v[i] = g;
        }
        if (MODE == First) v[i] = cmul(v[i], transfer<F::M>(kx, ky, next, o));
        if (MODE == Middle || MODE == Show) v[i] = cmul(U[at], transfer<F::M>(kx, ky, next, o));
    }
    if (MODE == Spectrum) return;
    F::template run<+1, false>(v, sh, t, c);
    for (int i = 0; i < 8; i++) W[tile<F::M>(t + i * F::T, kx)] = v[i];
}

template <int LOGM>
__global__ __launch_bounds__(1024) void row_show(const c32* W, float* out) {
    using F = Fft<LOGM>;
    extern __shared__ float sh[];
    const int c = threadIdx.x % F::B, t = threadIdx.x / F::B;
    const int y = blockIdx.x * F::B + c;
    c32 v[16];
    for (int i = 0; i < 16; i++) v[i] = W[tile<F::M>(y, t + i * F::T)];
    F::template run<+1, false>(v, sh, t, c);
    for (int i = 0; i < 8; i++)
        out[y * F::N + t + i * F::T] = fmaf(v[i].x, v[i].x, v[i].y * v[i].y);
}

// Box filter with fractional edges over a centred crop of the window.
__global__ void k_picture(const float* I, int n, float s, int w, int h, float step, float x0, float y0, uint8_t* out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const float ax = x0 + x * step, bx = ax + step, ay = y0 + y * step, by = ay + step;
    float acc = 0, area = 0;
    for (int j = max(0, (int)ay); j < n && j < by; j++)
        for (int i = max(0, (int)ax); i < n && i < bx; i++) {
            const float c = (fminf(bx, i + 1.f) - fmaxf(ax, (float)i)) * (fminf(by, j + 1.f) - fmaxf(ay, (float)j));
            if (c <= 0) continue;
            acc += c * I[(size_t)j * n + i];
            area += c;
        }
    out[(size_t)y * w + x] = (uint8_t)(255.f * fminf(1.f, s * sqrtf(acc / fmaxf(area, 1e-6f))) + 0.5f);
}

template <class K, class... A>
void launch(K* kernel, int blocks, int threads, size_t shared, cudaStream_t s, A... args) {
    CU(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared));
    kernel<<<blocks, threads, shared, s>>>(args...);
    CU(cudaGetLastError());
}

Optics make_optics(const Problem& p, int M) {
    const double q = p.lambda / (M * p.pitch);
    return {(float)(q * q), (float)(1.0 / ((double)M * M))};
}

template <int LOGM>
struct Fused : Engine {
    using F = Fft<LOGM>;
    static constexpr int M = F::M, N = F::N;
    static constexpr int ROWS = N / F::B, COLS = M / F::B;
    static constexpr int RING = 3;

    Problem prob;
    int K, slots;
    Optics o;
    std::vector<Plane> pl;
    std::vector<float> weight;
    Buf<c32> U, G, W;
    Buf<float> phi, m1, m2, fixed;
    Buf<uint8_t> ring;
    Buf<Sums> acc;  // [2][K]
    uint8_t* host = nullptr;
    cudaStream_t gpu, copy;
    cudaEvent_t copied[RING], used[RING];
    long long seq = 0;
    int iter = 0, flip = 0;
    bool use_fixed = false, primed = false;

    explicit Fused(const Problem& p)
        : prob(p), K(p.planes()), slots(K < RING ? K : RING), o(make_optics(p, M)),
          U((size_t)M * M), G(K > 1 ? (size_t)M * M : 1), W((size_t)N * M), phi((size_t)N * N),
          m1((size_t)N * N), m2((size_t)N * N), fixed(K), ring((size_t)slots * N * N), acc(2 * K) {
        for (int k = 0; k < K; k++) {
            pl.push_back(make_plane(p.z[k], p.lambda, M * p.pitch));
            double aa = 0;
            for (uint8_t a : p.target[k]) aa += (a / 255.0) * (a / 255.0);
            weight.push_back((float)(p.weight_of(k) / (aa > 0 ? aa : 1)));
        }
        CU(cudaStreamCreate(&gpu));
        CU(cudaStreamCreate(&copy));
        CU(cudaMallocHost(&host, (size_t)K * N * N));
        for (int k = 0; k < K; k++) memcpy(host + (size_t)k * N * N, p.target[k].data(), (size_t)N * N);
        for (int i = 0; i < slots; i++) {
            CU(cudaEventCreateWithFlags(&copied[i], cudaEventDisableTiming));
            CU(cudaEventCreateWithFlags(&used[i], cudaEventDisableTiming));
        }
        for (int i = 0; i < slots; i++) fetch(i);
        acc.zero(); m1.zero(); m2.zero();
    }
    ~Fused() override {
        cudaDeviceSynchronize();
        for (int i = 0; i < slots; i++) { cudaEventDestroy(copied[i]); cudaEventDestroy(used[i]); }
        cudaStreamDestroy(gpu);
        cudaStreamDestroy(copy);
        cudaFreeHost(host);
    }

    void fetch(long long q) {  // bring in the target for the q-th plane visit
        int slot = (int)(q % slots);
        CU(cudaStreamWaitEvent(copy, used[slot], 0));
        CU(cudaMemcpyAsync(ring + (size_t)slot * N * N, host + (size_t)(q % K) * N * N, (size_t)N * N,
                           cudaMemcpyHostToDevice, copy));
        CU(cudaEventRecord(copied[slot], copy));
    }

    void prime() {
        launch(row_mask<LOGM, Start>, ROWS, F::THREADS, F::SHARED, gpu, W.p, phi.p, m1.p, m2.p,
               (float*)nullptr, AdamK{}, (float)prob.levels);
        primed = true;
    }

    // Everything except the last row pass. Leaves the adjoint field in W.
    void planes() {
        if (!primed) prime();
        const int now = flip ^ 1;
        Sums* prev = acc + flip * K;
        Sums* cur = acc + now * K;
        CU(cudaMemsetAsync(cur, 0, K * sizeof(Sums), gpu));
        launch(col<LOGM, First>, COLS, F::THREADS, F::SHARED, gpu, W.p, U.p, G.p, pl[0], pl[0], o, 1);
        for (int k = 0; k < K; k++) {
            const int slot = (int)(seq % slots);
            if (K > slots || seq < slots) CU(cudaStreamWaitEvent(gpu, copied[slot], 0));
            launch(row_loss<LOGM>, ROWS, F::THREADS, F::SHARED, gpu, W.p,
                   (const uint8_t*)(ring + (size_t)slot * N * N), (const Sums*)(prev + k),
                   (const float*)(use_fixed ? fixed + k : nullptr), cur + k, weight[k],
                   (float)(prob.light * N * N), prob.first_row(), prob.first_row() + prob.height());
            if (K > slots) {
                CU(cudaEventRecord(used[slot], gpu));
                fetch(seq + slots);
            }
            seq++;
            if (k + 1 < K)
                launch(col<LOGM, Middle>, COLS, F::THREADS, F::SHARED, gpu, W.p, U.p, G.p, pl[k],
                       pl[k + 1], o, k == 0);
            else
                launch(col<LOGM, Last>, COLS, F::THREADS, F::SHARED, gpu, W.p, U.p, G.p, pl[k], pl[k],
                       o, k == 0);
        }
        flip = now;
    }

    void step(const Adam& a) override {
        planes();
        iter++;
        // The first pass only measures the exposure. Its gradient is all zeros.
        const int n = iter > 1 ? iter - 1 : 1;
        AdamK k{a.lr, a.b1, a.b2, a.eps, 1.f / (1.f - powf(a.b1, (float)n)),
                1.f / (1.f - powf(a.b2, (float)n))};
        if (iter == 1 && !use_fixed) k.lr = 0;
        launch(row_mask<LOGM, Update>, ROWS, F::THREADS, F::SHARED, gpu, W.p, phi.p, m1.p, m2.p,
               (float*)nullptr, k, (float)prob.levels);
    }

    std::vector<float> gradient() override {
        Buf<float> g((size_t)N * N);
        planes();
        launch(row_mask<LOGM, Gradient>, ROWS, F::THREADS, F::SHARED, gpu, W.p, phi.p, m1.p, m2.p, g.p,
               AdamK{}, (float)prob.levels);
        std::vector<float> out((size_t)N * N);
        CU(cudaStreamSynchronize(gpu));
        CU(cudaMemcpy(out.data(), g, g.bytes(), cudaMemcpyDeviceToHost));
        return out;
    }

    void set_phase(const std::vector<float>& p) override {
        CU(cudaStreamSynchronize(gpu));
        CU(cudaMemcpy(phi, p.data(), phi.bytes(), cudaMemcpyHostToDevice));
        m1.zero(); m2.zero(); acc.zero();
        iter = 0;
        primed = false;
    }
    std::vector<float> phase() override {
        std::vector<float> out((size_t)N * N);
        CU(cudaStreamSynchronize(gpu));
        CU(cudaMemcpy(out.data(), phi, phi.bytes(), cudaMemcpyDeviceToHost));
        return out;
    }
    float* phase_device() override { CU(cudaStreamSynchronize(gpu)); return phi; }
    std::vector<Sums> sums() override {
        std::vector<Sums> out(K);
        CU(cudaStreamSynchronize(gpu));
        CU(cudaMemcpy(out.data(), acc + flip * K, K * sizeof(Sums), cudaMemcpyDeviceToHost));
        return out;
    }
    void set_scales(const std::vector<double>& s) override {
        use_fixed = !s.empty();
        std::vector<float> f;
        for (double x : s) f.push_back((float)x);
        if (use_fixed) CU(cudaMemcpy(fixed, f.data(), K * sizeof(float), cudaMemcpyHostToDevice));
    }
    int transforms() const override { return 2 * K + 2; }
};

template <int LOGM>
struct Show_ : Viewer {
    using F = Fft<LOGM>;
    static constexpr int M = F::M, N = F::N;
    Optics o;
    double lambda, window;
    Buf<c32> U, W;
    explicit Show_(const Problem& p)
        : o(make_optics(p, M)), lambda(p.lambda), window(M * p.pitch), U((size_t)M * M), W((size_t)N * M) {}
    void load(const float* phi, int levels) override {
        launch(row_mask<LOGM, Start>, N / F::B, F::THREADS, F::SHARED, 0, W.p, (float*)phi, (float*)nullptr,
               (float*)nullptr, (float*)nullptr, AdamK{}, (float)levels);
        launch(col<LOGM, Spectrum>, M / F::B, F::THREADS, F::SHARED, 0, W.p, U.p, (c32*)nullptr, Plane{},
               Plane{}, o, 1);
    }
    void intensity(double z, float* out) override {
        launch(col<LOGM, Show>, M / F::B, F::THREADS, F::SHARED, 0, W.p, U.p, (c32*)nullptr, Plane{},
               make_plane(z, lambda, window), o, 1);
        launch(row_show<LOGM>, N / F::B, F::THREADS, F::SHARED, 0, (const c32*)W.p, out);
    }
    void picture(const float* I, double s, int w, int h, double zoom, double dx, double dy, uint8_t* out) override {
        const double fit = std::min((double)N / w, (double)N / h) / zoom;
        k_picture<<<dim3((w + 15) / 16, (h + 15) / 16), dim3(16, 16)>>>(I, N, (float)s, w, h, (float)fit,
            (float)(0.5 * (N - w * fit) + dx * fit), (float)(0.5 * (N - h * fit) + dy * fit), out);
        CU(cudaGetLastError());
    }
};

}  // namespace

// Compiled once per grid size (see CMakeLists.txt), so the sizes build in parallel.
#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
std::unique_ptr<Engine> CAT(make_fused_, SHERO_LOGM)(const Problem& p) {
    return std::make_unique<Fused<SHERO_LOGM>>(p);
}
std::unique_ptr<Viewer> CAT(make_viewer_, SHERO_LOGM)(const Problem& p) {
    return std::make_unique<Show_<SHERO_LOGM>>(p);
}
