// The same optimisation written the ordinary way, on cuFFT. Three float32 versions
// to race against, and a float64 one to check answers with. None of this shares
// code with fused.cu, on purpose: a bug would have to be made twice to hide.
//
//   Naive    4K transforms, every plane's field kept alive, as autograd would
//   Shared   2K + 2 transforms, one working field
//   Pruned   Shared, but as 1D batches that skip the rows known to be empty
#include "common.h"
#include <cufft.h>
#include <cmath>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define FFT(call)                                                                 \
    do {                                                                          \
        cufftResult r_ = (call);                                                  \
        if (r_ != CUFFT_SUCCESS) {                                                \
            fprintf(stderr, "%s:%d: %s -> cufft error %d\n", __FILE__, __LINE__,  \
                    #call, (int)r_);                                              \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

namespace {

template <class R> struct Cx { R x, y; };
struct Opt2 { double df, inv_lam, z, limit; };

__device__ void sc(float a, float* s, float* c) { sincosf(a, s, c); }
__device__ void sc(double a, double* s, double* c) { sincos(a, s, c); }
__device__ void scpi(float a, float* s, float* c) { sincospif(a, s, c); }
__device__ void scpi(double a, double* s, double* c) { sincospi(a, s, c); }

template <class R>
__global__ void k_field(const R* phi, Cx<R>* u, int n, int m, int levels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= m || y >= m) return;
    Cx<R> v{0, 0};
    if (x < n && y < n) {
        R p = phi[y * n + x];
        if (levels) p = (R)(rint((double)p * levels / (2 * M_PI)) * 2 * M_PI / levels);
        sc(p, &v.y, &v.x);
    }
    u[(size_t)y * m + x] = v;
}

template <class R>
__device__ Cx<R> h_of(int x, int y, int m, Opt2 o) {
    R fx = (R)((x < m / 2 ? x : x - m)) * (R)o.df, fy = (R)((y < m / 2 ? y : y - m)) * (R)o.df;
    R f2 = fx * fx + fy * fy, il = (R)o.inv_lam, r2 = il * il - f2;
    if (r2 <= 0 || fabs(fx) > (R)o.limit || fabs(fy) > (R)o.limit) return {0, 0};
    Cx<R> h;
    scpi(-2 * (R)o.z * (f2 / (il + sqrt(r2))), &h.y, &h.x);
    R nrm = (R)(1.0 / ((double)m * m));
    return {h.x * nrm, h.y * nrm};
}

// out = in * H, or acc += in * conj(H)
template <class R>
__global__ void k_mul(const Cx<R>* in, Cx<R>* out, int m, Opt2 o, bool adj) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= m || y >= m) return;
    size_t i = (size_t)y * m + x;
    Cx<R> h = h_of<R>(x, y, m, o), a = in[i];
    if (adj) {
        out[i].x += a.x * h.x + a.y * h.y;
        out[i].y += a.y * h.x - a.x * h.y;
    } else {
        out[i] = {a.x * h.x - a.y * h.y, a.x * h.y + a.y * h.x};
    }
}

template <class R>
__global__ void k_loss(Cx<R>* u, const uint8_t* t, Sums* s, int n, int m, double scale, double w, int y0, int y1) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    R au = 0, uu = 0, aa = 0;
    if (x < m && y < m) {
        size_t i = (size_t)y * m + x;
        if (x < n && y >= y0 && y < y1) {
            Cx<R> v = u[i];
            R a = t[y * n + x] / (R)255, p = v.x * v.x + v.y * v.y, r = sqrt(p);
            au = a * r; uu = p; aa = a * a;
            R g = 2 * (R)w * (R)scale * ((R)scale - a / fmax(r, (R)1e-12));
            u[i] = {v.x * g, v.y * g};
        } else {
            u[i] = {0, 0};
        }
    }
    double d[3] = {(double)au, (double)uu, (double)aa};
    for (int off = 16; off; off >>= 1)
        for (double& q : d) q += __shfl_xor_sync(~0u, q, off);
    if ((threadIdx.x + threadIdx.y * blockDim.x) % 32 == 0) {
        atomicAdd(&s->au, d[0]); atomicAdd(&s->uu, d[1]); atomicAdd(&s->aa, d[2]);
    }
}

template <class R>
__global__ void k_grad(const Cx<R>* g0, const R* phi, R* grad, int n, int m, int levels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= n || y >= n) return;
    R p = phi[y * n + x], s, c;
    if (levels) p = (R)(rint((double)p * levels / (2 * M_PI)) * 2 * M_PI / levels);
    sc(p, &s, &c);
    Cx<R> g = g0[(size_t)y * m + x];
    grad[y * n + x] = g.y * c - g.x * s;
}

template <class R>
__global__ void k_add(const Cx<R>* a, Cx<R>* b, int m) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= m || y >= m) return;
    size_t i = (size_t)y * m + x;
    b[i].x += a[i].x;
    b[i].y += a[i].y;
}

__global__ void k_adam(float* phi, float* m1, float* m2, const float* g, int n, Adam a, float c1, float c2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    m1[i] = a.b1 * m1[i] + (1 - a.b1) * g[i];
    m2[i] = a.b2 * m2[i] + (1 - a.b2) * g[i] * g[i];
    phi[i] -= a.lr * m1[i] * c1 / (sqrtf(m2[i] * c2) + a.eps);
}

template <class R>
struct Solver {
    const Problem& p;
    Base kind;
    int n, m, K;
    dim3 blk{32, 8}, full, roi;
    Buf<Cx<R>> U, G;
    std::vector<Buf<Cx<R>>> W;
    Buf<R> phi, grad;
    Buf<uint8_t> tgt;
    Buf<Sums> acc;
    Buf<char> work;
    std::vector<double> weight, scale;
    std::vector<cufftHandle> plans;  // {2D} or {rows, cols}

    static constexpr cufftType type() { return sizeof(R) == 8 ? CUFFT_Z2Z : CUFFT_C2C; }

    Solver(const Problem& pr, Base k)
        : p(pr), kind(k), n(pr.n), m(2 * pr.n), K(pr.planes()), full((m + 31) / 32, (m + 7) / 8),
          roi((n + 31) / 32, (n + 7) / 8), U((size_t)m * m), G((size_t)m * m), phi((size_t)n * n),
          grad((size_t)n * n), tgt((size_t)K * n * n), acc(K), scale(K, 0.0) {
        for (int i = 0; i < (k == Base::Naive ? K : 1); i++) W.emplace_back((size_t)m * m);
        size_t need = 0;
        auto plan = [&](int rank, int* dims, int stride, int dist, int batch) {
            cufftHandle h;
            size_t w = 0;
            FFT(cufftCreate(&h));
            FFT(cufftSetAutoAllocation(h, 0));
            FFT(cufftMakePlanMany(h, rank, dims, dims, stride, dist, dims, stride, dist, type(), batch, &w));
            need = w > need ? w : need;
            plans.push_back(h);
        };
        if (k == Base::Pruned) {
            plan(1, &m, 1, m, n);  // only the n rows that carry anything
            plan(1, &m, m, 1, m);
        } else {
            int d[2] = {m, m};
            plan(2, d, 1, m * m, 1);
        }
        work = Buf<char>(need ? need : 16);
        for (auto h : plans) FFT(cufftSetWorkArea(h, work.p));
        for (int i = 0; i < K; i++) {
            CU(cudaMemcpy(tgt + (size_t)i * n * n, p.target[i].data(), (size_t)n * n, cudaMemcpyHostToDevice));
            double aa = 0;
            for (uint8_t a : p.target[i]) aa += (a / 255.0) * (a / 255.0);
            weight.push_back(p.weight_of(i) / (aa > 0 ? aa : 1));
        }
        acc.zero();
    }
    ~Solver() { cudaDeviceSynchronize(); for (auto h : plans) cufftDestroy(h); }

    void exec(cufftHandle h, Cx<R>* u, int dir) {
        if constexpr (sizeof(R) == 8) FFT(cufftExecZ2Z(h, (cufftDoubleComplex*)u, (cufftDoubleComplex*)u, dir));
        else FFT(cufftExecC2C(h, (cufftComplex*)u, (cufftComplex*)u, dir));
    }
    void fwd(Cx<R>* u) { for (auto h : plans) exec(h, u, CUFFT_FORWARD); }
    void inv(Cx<R>* u) { for (size_t i = plans.size(); i--;) exec(plans[i], u, CUFFT_INVERSE); }

    Opt2 opt(int k) {
        double w = m * p.pitch, r = 2 * p.z[k] / w;
        return {1.0 / w, 1.0 / p.lambda, p.z[k], 1.0 / (p.lambda * std::sqrt(1 + r * r))};
    }

    void run() {
        CU(cudaMemsetAsync(acc.p, 0, acc.bytes()));
        CU(cudaMemsetAsync(G.p, 0, G.bytes()));
        auto spectrum = [&](Cx<R>* to) {
            k_field<R><<<full, blk>>>(phi.p, to, n, m, p.levels);
            fwd(to);
        };
        auto loss = [&](int k, Cx<R>* w) {
            inv(w);
            k_loss<R><<<full, blk>>>(w, tgt + (size_t)k * n * n, acc + k, n, m, scale[k], weight[k],
                                         p.first_row(), p.first_row() + p.height());
        };
        if (kind == Base::Naive) {
            for (int k = 0; k < K; k++) {
                spectrum(W[k]);
                k_mul<R><<<full, blk>>>(W[k].p, W[k].p, m, opt(k), false);
                loss(k, W[k]);
            }
            for (int k = 0; k < K; k++) {
                fwd(W[k]);
                CU(cudaMemsetAsync(U.p, 0, U.bytes()));
                k_mul<R><<<full, blk>>>(W[k].p, U.p, m, opt(k), true);
                inv(U);
                k_add<R><<<full, blk>>>(U.p, G.p, m);
            }
        } else {
            spectrum(U);
            for (int k = 0; k < K; k++) {
                k_mul<R><<<full, blk>>>(U.p, W[0].p, m, opt(k), false);
                loss(k, W[0]);
                fwd(W[0]);
                k_mul<R><<<full, blk>>>(W[0].p, G.p, m, opt(k), true);
            }
            inv(G);
        }
        k_grad<R><<<roi, blk>>>(G.p, phi.p, grad.p, n, m, p.levels);
        CU(cudaGetLastError());
    }
    std::vector<Sums> sums() {
        std::vector<Sums> s(K);
        CU(cudaMemcpy(s.data(), acc, acc.bytes(), cudaMemcpyDeviceToHost));
        return s;
    }
};

struct CuFft : Engine {
    Problem prob;
    Solver<float> s;
    Buf<float> m1, m2;
    bool fixed = false;
    int iter = 0;
    CuFft(const Problem& p, Base k) : prob(p), s(prob, k), m1((size_t)p.n * p.n), m2((size_t)p.n * p.n) {
        m1.zero(); m2.zero();
    }
    void set_phase(const std::vector<float>& f) override {
        CU(cudaMemcpy(s.phi, f.data(), s.phi.bytes(), cudaMemcpyHostToDevice));
        m1.zero(); m2.zero();
        iter = 0;
    }
    std::vector<float> read(float* p) {
        std::vector<float> v((size_t)s.n * s.n);
        CU(cudaMemcpy(v.data(), p, v.size() * 4, cudaMemcpyDeviceToHost));
        return v;
    }
    std::vector<float> phase() override { return read(s.phi); }
    float* phase_device() override { cudaDeviceSynchronize(); return s.phi; }
    std::vector<float> gradient() override { s.run(); return read(s.grad); }
    std::vector<Sums> sums() override { return s.sums(); }
    void set_scales(const std::vector<double>& v) override { fixed = !v.empty(); if (fixed) s.scale = v; }
    int transforms() const override { return s.kind == Base::Naive ? 4 * s.K : 2 * s.K + 2; }
    void step(const Adam& a) override {
        s.run();
        // Same rule as the fused engine: expose for the previous iteration.
        if (!fixed) {
            auto v = s.sums();
            for (int k = 0; k < s.K; k++) s.scale[k] = v[k].scale(prob.light * s.n * s.n);
        }
        iter++;
        Adam b = a;
        if (iter == 1 && !fixed) b.lr = 0;
        const int n = iter > 1 ? iter - 1 : 1, count = s.n * s.n;
        k_adam<<<(count + 255) / 256, 256>>>(s.phi.p, m1.p, m2.p, s.grad.p, count, b,
                                             1.f / (1.f - powf(a.b1, (float)n)), 1.f / (1.f - powf(a.b2, (float)n)));
        CU(cudaGetLastError());
    }
};

}  // namespace

std::unique_ptr<Engine> make_cufft(const Problem& p, Base k) { return std::make_unique<CuFft>(p, k); }

RefResult reference(const Problem& p, const std::vector<double>& phi, const std::vector<double>& scales,
                    bool want_grad) {
    Solver<double> s(p, Base::Shared);
    s.scale = scales;
    CU(cudaMemcpy(s.phi, phi.data(), s.phi.bytes(), cudaMemcpyHostToDevice));
    s.run();
    RefResult r;
    r.sums = s.sums();
    r.loss = 0;
    for (int k = 0; k < s.K; k++) {
        const Sums& q = r.sums[k];
        r.loss += s.weight[k] * (scales[k] * scales[k] * q.uu - 2 * scales[k] * q.au + q.aa);
    }
    if (want_grad) {
        r.grad.resize(phi.size());
        CU(cudaMemcpy(r.grad.data(), s.grad, s.grad.bytes(), cudaMemcpyDeviceToHost));
    }
    return r;
}
