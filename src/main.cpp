#include "common.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

static const double PI = 3.14159265358979323846;

static double now() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static std::vector<float> random_phase(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.f, (float)(2 * PI));
    std::vector<float> p((size_t)n * n);
    for (float& x : p) x = u(rng);
    return p;
}

static double expose(const Sums& s, const Problem& p) { return s.scale(p.light * p.n * p.n); }
// Peak signal to noise of the amplitude, at that exposure, full scale = 1.
static double psnr(const Sums& s, const Problem& p) {
    return 10 * std::log10((double)p.n * p.height() / std::max(s.residual(expose(s, p)), 1e-30));
}
// Share of the light through the mask that lands inside the window.
static double efficiency(const Sums& s, int n) { return s.uu / ((double)n * n); }

struct Args {
    std::vector<std::string> pos;
    std::string trace;
    int n = 1024, iters = 400, levels = 0, planes = 0, size = 0, width = 0, height = 0;
    unsigned seed = 1;
    double pitch = 2, lambda = 520, lr = 0.5, light = 20;
    bool quick = false, n_given = false, wide = false;
};

static Args parse(int argc, char** argv) {
    Args a;
    for (int i = 2; i < argc; i++) {
        std::string s = argv[i];
        auto val = [&]() -> double {
            char* end = nullptr;
            double v = i + 1 < argc ? strtod(argv[i + 1], &end) : 0;
            if (i + 1 >= argc || *end) { fprintf(stderr, "%s needs a number\n", s.c_str()); exit(2); }
            i++;
            return v;
        };
        if (s == "--n") { a.n = (int)val(); a.n_given = true; }
        else if (s == "--iters") a.iters = (int)val();
        else if (s == "--levels") a.levels = (int)val();
        else if (s == "--planes") a.planes = (int)val();
        else if (s == "--size") a.size = (int)val();
        else if (s == "--seed") a.seed = (unsigned)val();
        else if (s == "--pitch") a.pitch = val();
        else if (s == "--lambda") a.lambda = val();
        else if (s == "--lr") a.lr = val();
        else if (s == "--light") a.light = val();
        else if (s == "--trace" && i + 1 < argc) a.trace = argv[++i];
        else if (s == "--width") a.width = (int)val();
        else if (s == "--height") a.height = (int)val();
        else if (s == "--wide") a.wide = true;
        else if (s == "--quick") a.quick = true;
        else if (s.rfind("--", 0) == 0) { fprintf(stderr, "unknown option %s\n", s.c_str()); exit(2); }
        else a.pos.push_back(s);
    }
    return a;
}

static Problem problem_from(const Args& a, size_t first) {
    Problem p;
    p.n = a.n;
    p.pitch = a.pitch * 1e-3;
    p.lambda = a.lambda * 1e-6;
    p.levels = a.levels;
    p.light = a.light / 100;
    if (a.wide) p.rows = p.n / 16 * 9;
    if (p.light <= 0 || p.light > 1 || p.pitch <= 0 || p.lambda <= 0 || p.levels < 0) { fprintf(stderr, "bad optics\n"); exit(2); }
    for (size_t i = first; i < a.pos.size(); i++) {
        size_t at = a.pos[i].rfind('@');
        double z = at == std::string::npos ? 0 : atof(a.pos[i].c_str() + at + 1);
        if (z <= 0) { fprintf(stderr, "%s: write it as picture.png@distance_in_mm\n", a.pos[i].c_str()); exit(2); }
        size_t star = a.pos[i].find('*', at);
        double w = star == std::string::npos ? 1 : atof(a.pos[i].c_str() + star + 1);
        if (w <= 0) { fprintf(stderr, "%s: the weight after * must be above 0\n", a.pos[i].c_str()); exit(2); }
        p.z.push_back(z);
        p.weight.push_back(w);
        p.target.emplace_back();
        if (!load_target(a.pos[i].substr(0, at), a.n, p.target.back())) exit(1);
    }
    if (p.z.empty()) { fprintf(stderr, "no pictures given\n"); exit(2); }
    return p;
}

// Made-up pictures for tests and timing: rings, bars and blobs, different per plane.
static Problem synthetic(int n, int K, double pitch_um) {
    const double z0 = 20, z1 = 60;
    Problem p;
    p.n = n;
    p.pitch = pitch_um * 1e-3;
    for (int k = 0; k < K; k++) {
        p.z.push_back(K > 1 ? z0 + (z1 - z0) * k / (K - 1) : z0);
        std::vector<uint8_t> t((size_t)n * n);
        double cx = 0.5 + 0.25 * std::cos(2.4 * k), cy = 0.5 + 0.25 * std::sin(2.4 * k);
        for (int y = 0; y < n; y++)
            for (int x = 0; x < n; x++) {
                double u = (x + 0.5) / n - cx, v = (y + 0.5) / n - cy, r = std::sqrt(u * u + v * v);
                double a = k % 3 == 0 ? 0.5 + 0.5 * std::cos(60 * r) : k % 3 == 1 ? (std::sin(50 * (u + v * k / 7.0)) > 0) : std::exp(-20 * r * r);
                t[(size_t)y * n + x] = (uint8_t)(255 * a * (r < 0.3));
            }
        p.target.push_back(std::move(t));
    }
    return p;
}

static void report(Engine& e, const Problem& p) {
    auto s = e.sums();
    for (int k = 0; k < p.planes(); k++)
        printf("  %7.2f mm   psnr %5.2f dB   light in window %4.1f%%\n", p.z[k], psnr(s[k], p), 100 * efficiency(s[k], p.n));
}

static Holo pack(Engine& e, const Problem& p) {
    Holo h;
    h.n = p.n; h.levels = p.levels; h.pitch = p.pitch; h.lambda = p.lambda; h.z = p.z;
    h.phi = e.phase();
    for (auto& s : e.sums()) h.scale.push_back(expose(s, p));
    return h;
}

// Average the light over each output pixel, as a camera would, then take the root.
static void develop(const std::vector<float>& I, int n, int size, double s, std::vector<uint8_t>& out) {
    out.resize((size_t)size * size);
    const int b = n / size;
    for (int y = 0; y < size; y++)
        for (int x = 0; x < size; x++) {
            double acc = 0;
            for (int j = 0; j < b; j++) for (int i = 0; i < b; i++) acc += I[(size_t)(y * b + j) * n + x * b + i];
            out[(size_t)y * size + x] = (uint8_t)std::clamp(255 * s * std::sqrt(acc / (b * b)) + 0.5, 0.0, 255.0);
        }
}

// Every step of a solve as pictures: the mask, then each screen. For tools/teaser.py.
struct Trace {
    static constexpr int SIZE = 512;
    FILE* f;
    std::unique_ptr<Viewer> view;
    Buf<float> I;
    std::vector<float> host;
    std::vector<uint8_t> px;
    Trace(const std::string& path, const Problem& p, int steps) : f(fopen(path.c_str(), "wb")), view(make_viewer(p)), I((size_t)p.n * p.n), host(I.n) {
        if (!f) { fprintf(stderr, "could not write %s\n", path.c_str()); exit(1); }
        int32_t head[4] = {SIZE, p.planes(), steps, 0};
        fwrite(head, sizeof head, 1, f);
        fwrite(p.z.data(), 8, p.z.size(), f);
    }
    ~Trace() { fclose(f); }
    void add(Engine& e, const Problem& p) {
        auto phi = e.phase();
        px.resize(SIZE * SIZE);
        const int b = p.n / SIZE;
        for (int y = 0; y < SIZE; y++)
            for (int x = 0; x < SIZE; x++) {
                double t = phi[(size_t)y * b * p.n + x * b] / (2 * PI);
                px[y * SIZE + x] = (uint8_t)(255 * (t - std::floor(t)));
            }
        fwrite(px.data(), 1, px.size(), f);
        view->load(e.phase_device(), p.levels);
        auto s = e.sums();
        for (int k = 0; k < p.planes(); k++) {
            view->intensity(p.z[k], I);
            CU(cudaMemcpy(host.data(), I, I.bytes(), cudaMemcpyDeviceToHost));
            develop(host, p.n, SIZE, expose(s[k], p), px);
            fwrite(px.data(), 1, px.size(), f);
        }
    }
};

static float cosine(float lr, int i, int n) { return lr * (float)(0.05 + 0.95 * 0.5 * (1 + std::cos(PI * i / n))); }

static int cmd_solve(const Args& a) {
    Problem p = problem_from(a, 1);
    auto e = make_fused(p);
    e->set_phase(random_phase(p.n, a.seed));
    printf("%d planes, %d x %d mask, %d x %d fields, %.0f MiB on the gpu\n", p.planes(), p.n, p.n, 2 * p.n, 2 * p.n, DeviceMem::peak / 1048576.0);
    const int traced = std::min(a.iters, 300);
    std::unique_ptr<Trace> trace;
    if (!a.trace.empty()) trace = std::make_unique<Trace>(a.trace, p, traced);
    double t0 = now();
    for (int i = 0; i < a.iters; i++) {
        Adam ad;
        ad.lr = cosine((float)a.lr, i, a.iters);
        e->step(ad);
        if (trace && i < traced) trace->add(*e, p);
        if ((i + 1) % 50 == 0 || i + 1 == a.iters) {
            double worst = 1e9, mean = 0;
            for (auto& s : e->sums()) { double q = psnr(s, p); worst = std::min(worst, q); mean += q / p.planes(); }
            printf("  step %4d   psnr mean %5.2f  worst %5.2f dB   %.1f s\n", i + 1, mean, worst, now() - t0);
            fflush(stdout);
        }
    }
    e->gradient();  // the sums above describe the phase before the last update
    report(*e, p);
    if (!save_holo(a.pos[0], pack(*e, p))) { fprintf(stderr, "could not write %s\n", a.pos[0].c_str()); return 1; }
    printf("wrote %s\n", a.pos[0].c_str());
    return 0;
}

// Every step of a solve as a grey frame on stdout, starting from the random mask.
// Shows the first picture, at the exposure the solver scores it with.
static int cmd_learn(const Args& a) {
    Problem p = problem_from(a, 1);
    auto e = make_fused(p);
    auto v = make_viewer(p);
    e->set_phase(random_phase(p.n, a.seed));
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    const int w = a.width ? a.width : 1920, h = a.height ? a.height : 1080;
    Buf<float> I((size_t)p.n * p.n);
    Buf<uint8_t> dev((size_t)w * h);
    std::vector<uint8_t> px(dev.n);
    for (int i = 0; i < a.iters; i++) {
        v->load(e->phase_device(), p.levels);
        v->intensity(p.z[0], I);
        Adam ad;
        ad.lr = cosine((float)a.lr, i, a.iters);
        e->step(ad);  // leaves the sums of the mask it started from
        v->picture(I, expose(e->sums()[0], p), w, h, 1, 0, 0, dev);
        CU(cudaMemcpy(px.data(), dev, dev.bytes(), cudaMemcpyDeviceToHost));
        if (fwrite(px.data(), 1, px.size(), stdout) != px.size()) return 1;
    }
    fflush(stdout);
    e->gradient();
    return save_holo(a.pos[0], pack(*e, p)) ? 0 : 1;
}

static double rel(const std::vector<float>& a, const std::vector<double>& b) {
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); i++) { double d = a[i] - b[i]; num += d * d; den += b[i] * b[i]; }
    return std::sqrt(num / den);
}

static int cmd_verify(const Args& a) {
    int bad = 0;
    auto check = [&](const char* what, double got, double limit) {
        bool ok = got < limit;
        bad += !ok;
        printf("  %-52s %.2e  (limit %.0e)  %s\n", what, got, limit, ok ? "ok" : "FAIL");
        fflush(stdout);
    };
    for (int n : {512, 1024, 2048, 4096}) {
        if (a.quick && n > 512) break;
        if (a.n_given && n != a.n) continue;
        for (int K : {1, 2, 5}) {
            if (n == 4096 && K != 2) continue;  // float64 at 8192 x 8192 fills the card
            Problem p = synthetic(n, K, a.pitch);
            if (K == 2) p.rows = n / 16 * 9;
            if (K == 5) p.weight = {1, 3, 1, .5, 8};
            auto phi = random_phase(n, 7);
            std::vector<double> dphi(phi.begin(), phi.end()), scale;
            for (int k = 0; k < K; k++) scale.push_back(0.4 + 0.1 * k);
            auto ref = reference(p, dphi, scale, true);
            printf("n = %d, %d plane%s%s\n", n, K, K > 1 ? "s" : "", p.rows ? ", 16:9 window" : "");
            {
                auto e = make_fused(p);
                e->set_phase(phi);
                e->set_scales(scale);
                auto g = e->gradient();
                check("fused gradient vs float64 cuFFT", rel(g, ref.grad), 2e-6);
                auto s = e->sums();
                double worst = 0;
                for (int k = 0; k < K; k++) worst = std::max({worst, std::fabs(s[k].au / ref.sums[k].au - 1), std::fabs(s[k].uu / ref.sums[k].uu - 1)});
                check("fused plane sums vs float64 cuFFT", worst, 2e-6);
                e->gradient();  // twice in a row must not drift: buffers are all reused
                check("gradient repeated, buffers reused", rel(e->gradient(), ref.grad), 2e-6);
            }
            if (K == 5 && n == 512)
                for (Base b : {Base::Naive, Base::Shared, Base::Pruned}) {
                    auto e = make_cufft(p, b);
                    e->set_phase(phi);
                    e->set_scales(scale);
                    const char* nm[] = {"cuFFT naive gradient vs float64", "cuFFT shared gradient vs float64", "cuFFT pruned gradient vs float64"};
                    check(nm[(int)b], rel(e->gradient(), ref.grad), 1e-4);
                }
            if (n == 512) {
                // Central difference of the float64 loss along a random direction.
                std::mt19937 rng(3);
                std::normal_distribution<double> nd;
                std::vector<double> dir(dphi.size()), up = dphi, dn = dphi;
                double dot = 0, h = 1e-4;
                for (size_t i = 0; i < dir.size(); i++) {
                    dir[i] = nd(rng);
                    // Lean along the gradient so the sum does not cancel to nothing.
                    dir[i] += 3 * ref.grad[i] / (std::fabs(ref.grad[i]) + 1e-12);
                    up[i] += h * dir[i]; dn[i] -= h * dir[i];
                    dot += dir[i] * ref.grad[i];
                }
                double fd = (reference(p, up, scale, false).loss - reference(p, dn, scale, false).loss) / (2 * h);
                check("float64 gradient vs finite differences", std::fabs(fd / dot - 1), 1e-5);
            }
        }
    }
    printf(bad ? "%d checks FAILED\n" : "all checks passed\n", bad);
    return bad != 0;
}

struct Timing { double ms, mib; };
static Timing time_engine(Engine& e, const Problem& p) {
    e.set_phase(random_phase(p.n, 1));
    Adam ad;
    e.step(ad); e.step(ad);
    e.phase_device();
    std::vector<double> t;
    double begin = now();
    while (t.size() < 5 || (now() - begin < 2.0 && t.size() < 200)) {
        double t0 = now();
        e.step(ad);
        e.phase_device();
        t.push_back(now() - t0);
    }
    std::sort(t.begin(), t.end());
    return {1e3 * t[t.size() / 2], DeviceMem::peak / 1048576.0};
}

static int cmd_bench(const Args& a) {
    std::vector<int> planes = {1, 4, 16, 64};
    if (a.planes) planes = {a.planes};
    printf("fields %d x %d. median ms per step (gradient + update), and peak device memory\n\n", 2 * a.n, 2 * a.n);
    printf("planes  %-22s%-22s%-22s%-22s\n", "naive cuFFT", "shared cuFFT", "pruned cuFFT", "fused");
    for (int K : planes) {
        Problem p = synthetic(a.n, K, a.pitch);
        printf("%6d  ", K);
        for (int which = 0; which < 4; which++) {
            size_t freeb, total;
            CU(cudaMemGetInfo(&freeb, &total));
            double field = 4.0 * a.n * a.n * 8, need = field * (which == 0 ? K + 3 : 4) + (double)a.n * a.n * (K + 16);
            char cell[64];
            // Windows would quietly page to system memory instead of failing.
            if (which < 3 && need > 0.95 * freeb) snprintf(cell, sizeof cell, "needs %.1f GiB", need / 1073741824.0);
            else {
                DeviceMem::reset_peak();
                auto e = which < 3 ? make_cufft(p, (Base)which) : make_fused(p);
                Timing t = time_engine(*e, p);
                snprintf(cell, sizeof cell, "%.2f ms %.0f MiB", t.ms, t.mib);
            }
            printf("%-22s", cell);
            fflush(stdout);
        }
        printf("\n");
    }
    return 0;
}

static Problem shell_of(const Holo& h) {
    Problem p;
    p.n = h.n; p.pitch = h.pitch; p.lambda = h.lambda; p.levels = h.levels;
    return p;
}

// Exposure between the solved planes: straight line in z.
static double exposure(const Holo& h, double z) {
    size_t i = 0, K = h.z.size();
    std::vector<size_t> o(K);
    for (size_t k = 0; k < K; k++) o[k] = k;
    std::sort(o.begin(), o.end(), [&](size_t x, size_t y) { return h.z[x] < h.z[y]; });
    if (z <= h.z[o[0]]) return h.scale[o[0]];
    if (z >= h.z[o[K - 1]]) return h.scale[o[K - 1]];
    while (h.z[o[i + 1]] < z) i++;
    double f = (z - h.z[o[i]]) / (h.z[o[i + 1]] - h.z[o[i]]);
    return h.scale[o[i]] * (1 - f) + h.scale[o[i + 1]] * f;
}

static Holo need(const std::string& path) {
    Holo h;
    if (!load_holo(path, h)) { fprintf(stderr, "%s: not a shero file\n", path.c_str()); exit(1); }
    return h;
}

// sweep file.holo              : reads distances from stdin, writes 8 bit grey frames
// frame file.holo z out.png    : one of them as a picture
// dump  file.holo z out.f32    : raw float32 intensities, for tools/check.py
static int cmd_frames(const std::string& cmd, const Args& a) {
    const size_t want = cmd == "sweep" ? 1 : 3;
    if (a.pos.size() != want) { fprintf(stderr, "usage: see shero help\n"); return 2; }
    Holo h = need(a.pos[0]);
    const int size = a.size ? a.size : std::min(h.n, 1024);
    if (size < 1 || h.n % size) { fprintf(stderr, "--size must divide %d\n", h.n); return 2; }
    auto v = make_viewer(shell_of(h));
    Buf<float> phi(h.phi.size()), I(h.phi.size());
    CU(cudaMemcpy(phi, h.phi.data(), phi.bytes(), cudaMemcpyHostToDevice));
    v->load(phi, h.levels);
    std::vector<float> host(h.phi.size());
    std::vector<uint8_t> px;
    auto shoot = [&](double z) {
        v->intensity(z, I);
        CU(cudaMemcpy(host.data(), I, I.bytes(), cudaMemcpyDeviceToHost));
    };
    if (cmd == "dump") {
        shoot(atof(a.pos[1].c_str()));
        FILE* f = fopen(a.pos[2].c_str(), "wb");
        if (!f) return 1;
        fwrite(host.data(), 4, host.size(), f);
        return fclose(f);
    }
    if (cmd == "frame") {
        double z = atof(a.pos[1].c_str());
        shoot(z);
        develop(host, h.n, size, exposure(h, z), px);
        return !write_png(a.pos[2], size, size, 1, px.data());
    }
#ifdef _WIN32
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    double z;
    if (a.width > 0 && a.height > 0) {  // resampled on the gpu, for film
        Buf<uint8_t> dev((size_t)a.width * a.height);
        px.resize(dev.n);
        char line[256];
        double last = -1;
        while (fgets(line, sizeof line, stdin)) {  // distance [gain zoom dx dy]
            double gain = 1, zoom = 1, dx = 0, dy = 0;
            if (sscanf(line, "%lf %lf %lf %lf %lf", &z, &gain, &zoom, &dx, &dy) < 1) continue;
            if (z != last) v->intensity(z, I);
            last = z;
            v->picture(I, gain * exposure(h, z), a.width, a.height, zoom, dx, dy, dev);
            CU(cudaMemcpy(px.data(), dev, dev.bytes(), cudaMemcpyDeviceToHost));
            if (fwrite(px.data(), 1, px.size(), stdout) != px.size()) return 1;
        }
        fflush(stdout);
        return 0;
    }
    while (scanf("%lf", &z) == 1) {
        shoot(z);
        develop(host, h.n, size, exposure(h, z), px);
        if (fwrite(px.data(), 1, px.size(), stdout) != px.size()) return 1;
    }
    fflush(stdout);
    return 0;
}

static int cmd_fly(const Args& a) {
    Holo h = need(a.pos[0]);
    auto v = make_viewer(shell_of(h));
    return run_fly(h, *v, [&](double z) { return exposure(h, z); }, a.width ? a.width : 1920, a.height ? a.height : 1080, a.size ? a.size : 32, a.wide);
}

// The mask as a picture, and as a height map in nanometres for fused silica.
static int cmd_export(const Args& a) {
    if (a.pos.size() != 2) { fprintf(stderr, "usage: shero export file.holo prefix\n"); return 2; }
    Holo h = need(a.pos[0]);
    const double lnm = h.lambda * 1e6, um = lnm * 1e-3, l2 = um * um;
    const double index = std::sqrt(1 + 0.6961663 * l2 / (l2 - 0.0684043 * 0.0684043) + 0.4079426 * l2 / (l2 - 0.1162414 * 0.1162414) +
                                   0.8974794 * l2 / (l2 - 9.896161 * 9.896161));  // Malitson 1965
    std::vector<uint8_t> px(h.phi.size()), hm(h.phi.size() * 2);
    double top = 0;
    for (size_t i = 0; i < h.phi.size(); i++) {
        double p = h.phi[i];
        if (h.levels) p = std::rint(p * h.levels / (2 * PI)) * 2 * PI / h.levels;
        p -= 2 * PI * std::floor(p / (2 * PI) + 1e-9);
        px[i] = (uint8_t)std::clamp(p / (2 * PI) * 255, 0.0, 255.0);
        double nm = std::max(0.0, p / (2 * PI) * lnm / (index - 1));
        top = std::max(top, nm);
        int v = (int)(nm + 0.5);
        hm[2 * i] = (uint8_t)(v >> 8);  // 16 bit pgm is big endian
        hm[2 * i + 1] = (uint8_t)v;
    }
    if (!write_png(a.pos[1] + "_phase.png", h.n, h.n, 1, px.data())) return 1;
    FILE* f = fopen((a.pos[1] + "_height_nm.pgm").c_str(), "wb");
    if (!f) return 1;
    fprintf(f, "P5\n%d %d\n65535\n", h.n, h.n);
    fwrite(hm.data(), 1, hm.size(), f);
    fclose(f);
    printf("index %.4f, deepest step %.0f nm, %.2f mm across\n", index, top, h.n * h.pitch);
    return 0;
}

static int usage() {
    printf(
        "shero solve  out.holo pic.png@20 pic.png@40 ...   solve one mask for all of them (mm)\n"
        "      --n 512|1024|2048|4096  --iters 400  --lr 0.5  --light 20 (%% of the light each picture must use)\n"
        "      --pitch 2 (um)  --lambda 520 (nm)  --levels 8 (etch steps, default continuous)  --wide (16:9)\n"
        "      pic.png@40*8 makes that picture count 8 times as much, for one the solver leaves black\n"
        "shero live   out.holo pic.png@20 ...              the same, in a window, while it solves\n"
        "shero learn  out.holo pic.png@40 --lr 0.05        every step of the solve as grey frames on stdout\n"
        "shero show   file.holo                            drag the screen away from the mask\n"
        "shero frame  file.holo 40 out.png                 what the screen shows at 40 mm\n"
        "shero sweep  file.holo                            distances on stdin, grey frames on stdout\n"
        "shero fly    file.holo --width 1920 --height 1080 the light seen from any side, see tools/launch.py\n"
        "                                                  --wide keeps the fog inside the 16:9 picture\n"
        "shero dump   file.holo 40 out.f32                 raw intensities\n"
        "shero export file.holo prefix                     phase png and etch depth map\n"
        "shero verify [--quick] [--n 512]                  check gradients against float64\n"
        "shero bench  [--n 2048] [--planes 64]             race cuFFT\n");
    return 2;
}

int main(int argc, char** argv) {
    if (argc < 2) return usage();
    std::string cmd = argv[1];
    Args a = parse(argc, argv);
    if (cmd == "verify") return cmd_verify(a);
    if (cmd == "bench") return cmd_bench(a);
    if (a.pos.empty()) return usage();
    if (cmd == "solve") return cmd_solve(a);
    if (cmd == "learn") return cmd_learn(a);
    if (cmd == "sweep" || cmd == "frame" || cmd == "dump") return cmd_frames(cmd, a);
    if (cmd == "export") return cmd_export(a);
    if (cmd == "fly") return cmd_fly(a);
    if (cmd == "show") {
        Holo h = need(a.pos[0]);
        return run_window(h, nullptr, nullptr, 0, 0);
    }
    if (cmd == "live") {
        Problem p = problem_from(a, 1);
        auto e = make_fused(p);
        e->set_phase(random_phase(p.n, a.seed));
        Holo h = pack(*e, p);
        int rc = run_window(h, e.get(), &p, a.iters, (float)a.lr);
        if (!save_holo(a.pos[0], h)) return 1;
        printf("wrote %s\n", a.pos[0].c_str());
        return rc;
    }
    return usage();
}
