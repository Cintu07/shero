#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#define CU(call)                                                                      \
    do {                                                                              \
        cudaError_t e_ = (call);                                                      \
        if (e_ != cudaSuccess) {                                                      \
            fprintf(stderr, "%s:%d: %s\n  %s\n", __FILE__, __LINE__, #call,           \
                    cudaGetErrorString(e_));                                          \
            exit(1);                                                                  \
        }                                                                             \
    } while (0)

// Every device allocation goes through here, so the memory numbers we print are
// a count of what was asked for and not an estimate.
struct DeviceMem {
    static size_t live, peak;
    static void* alloc(size_t bytes);
    static void release(void* p);
    static void reset_peak() { peak = live; }
};

template <class T>
struct Buf {
    T* p = nullptr;
    size_t n = 0;
    Buf() = default;
    explicit Buf(size_t count) : p((T*)DeviceMem::alloc(count * sizeof(T))), n(count) {}
    Buf(Buf&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
    Buf& operator=(Buf&& o) noexcept { std::swap(p, o.p); std::swap(n, o.n); return *this; }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    ~Buf() { if (p) DeviceMem::release(p); }
    operator T*() const { return p; }
    size_t bytes() const { return n * sizeof(T); }
    void zero() { CU(cudaMemset(p, 0, bytes())); }
};

// Lengths are in millimetres. The mask is n x n, and so is the window we look at
// on the screen. Fields live on a 2n x 2n grid so the convolution never wraps.
struct Problem {
    int n = 1024;
    double pitch = 2e-3;
    double lambda = 520e-6;
    int levels = 0;                            // 0 = continuous phase, else etch levels
    double light = 0.2;                        // share of the light each picture must use
    int rows = 0;                              // middle rows that count, 0 = all of them
    std::vector<double> z;                     // one distance per plane
    std::vector<double> weight;                // how much each plane counts, empty = all the same
    std::vector<std::vector<uint8_t>> target;  // n*n amplitude, 255 = full
    double weight_of(int k) const { return weight.empty() ? 1 : weight[k]; }
    int planes() const { return (int)z.size(); }
    int height() const { return rows ? rows : n; }
    int first_row() const { return (n - height()) / 2; }
};

// What the loss needs from one plane: sums of a|u|, |u|^2 and a^2.
struct Sums {
    double au, uu, aa;
    // The best exposure is au / uu. Left alone, the optimiser finds that the
    // cleanest picture is a nearly black one: throw 99% of the light outside the
    // window and expose for the rest. So the exposure is capped at the value that
    // is right when `power` (light * n * n) lands in the window. A dimmer picture
    // than that is simply too dark, and the loss says so.
    __host__ __device__ double scale(double power) const {
        if (!(uu > 0)) return 0;
        const double best = au / uu, cap = sqrt(aa / power);
        return best < cap ? best : cap;
    }
    double residual(double s) const { return s * s * uu - 2 * s * au + aa; }
};

struct Adam {
    float lr = 0.1f, b1 = 0.9f, b2 = 0.99f, eps = 1e-10f;
};

struct Engine {
    virtual ~Engine() = default;
    virtual void set_phase(const std::vector<float>& phi) = 0;
    virtual std::vector<float> phase() = 0;
    virtual float* phase_device() = 0;
    virtual void step(const Adam& a) = 0;             // one full gradient + update
    virtual std::vector<float> gradient() = 0;        // d loss / d phase, no update
    virtual std::vector<Sums> sums() = 0;             // from the last pass
    virtual void set_scales(const std::vector<double>& s) = 0;
    virtual int transforms() const = 0;               // 2D transforms per step
};

struct Viewer {  // propagates one finished mask to any distance
    virtual ~Viewer() = default;
    virtual void load(const float* phi_device, int levels) = 0;
    virtual void intensity(double z, float* out_device) = 0;  // n x n
    // The middle of the window at w x h, as 8 bit amplitude. Averages light, as a
    // camera pixel would, so it can shrink by any ratio.
    // zoom, dx and dy (in output pixels) are the camera's.
    virtual void picture(const float* intensity, double exposure, int w, int h, double zoom, double dx, double dy,
                         uint8_t* out_device) = 0;
};

std::unique_ptr<Engine> make_fused(const Problem& p);
std::unique_ptr<Viewer> make_viewer(const Problem& p);

enum class Base { Naive, Shared, Pruned };
std::unique_ptr<Engine> make_cufft(const Problem& p, Base kind);

// Double precision reference: loss and gradient at a given phase and exposure.
struct RefResult { double loss; std::vector<double> grad; std::vector<Sums> sums; };
RefResult reference(const Problem& p, const std::vector<double>& phi,
                    const std::vector<double>& scales, bool want_grad);

struct Holo {  // what we save to disk
    int n = 0, levels = 0;
    double pitch = 0, lambda = 0;
    std::vector<double> z, scale;
    std::vector<float> phi;
};
bool save_holo(const std::string& path, const Holo& h);
bool load_holo(const std::string& path, Holo& h);
bool load_target(const std::string& path, int n, std::vector<uint8_t>& out);
bool write_png(const std::string& path, int w, int h, int comp, const uint8_t* px);

// Films the light from any side. Camera moves on stdin, 8 bit grey frames on stdout.
int run_fly(const Holo& h, Viewer& v, const std::function<double(double)>& exposure, int w, int hgt, int spp, bool wide);
int run_window(Holo& h, Engine* live, const Problem* p, int iters, float lr);
