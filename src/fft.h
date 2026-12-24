#pragma once
// A 1D complex FFT that runs inside one thread block, split across its threads.
//
// Each thread owns 16 points: x[t + i*T], i = 0..15, with T = M/16 threads per
// transform. The passes are Stockham, so the output comes back in natural order
// and, because the last pass has stride T, each thread ends up owning the very
// same indices it started with. That is what lets a kernel chain
// "inverse FFT, touch every sample, forward FFT" with nothing in between.
//
// Threads swap points through shared memory, real parts first and then imaginary
// parts. It costs two more barriers and halves the shared memory, which is what
// makes four 4096-point columns fit in one block.
#include <cuda_runtime.h>

using c32 = float2;
#define DEV __device__ __forceinline__

DEV c32 mk(float a, float b) { return make_float2(a, b); }
DEV c32 operator+(c32 a, c32 b) { return mk(a.x + b.x, a.y + b.y); }
DEV c32 operator-(c32 a, c32 b) { return mk(a.x - b.x, a.y - b.y); }
DEV c32 operator*(c32 a, float s) { return mk(a.x * s, a.y * s); }
DEV c32 cmul(c32 a, c32 b) {
    return mk(fmaf(a.x, b.x, -a.y * b.y), fmaf(a.x, b.y, a.y * b.x));
}
DEV c32 cmulc(c32 a, c32 b) {  // a * conj(b)
    return mk(fmaf(a.x, b.x, a.y * b.y), fmaf(a.y, b.x, -a.x * b.y));
}
DEV c32 cis(float turns) {  // exp(2 pi i turns)
    float s, c;
    sincospif(2.f * turns, &s, &c);
    return mk(c, s);
}

// S is the sign of the exponent: -1 forward, +1 inverse. Neither is normalised.
template <int S> DEV c32 rot(c32 a) { return S < 0 ? mk(a.y, -a.x) : mk(-a.y, a.x); }

// HALF: the upper half of the inputs is known to be zero, so skip that arithmetic.
template <int S, bool HALF>
DEV void dft4(c32& a, c32& b, c32& c, c32& d) {
    if constexpr (HALF) {
        c32 p = a, q = b, r = rot<S>(b);
        a = p + q; b = p + r; c = p - q; d = p - r;
    } else {
        c32 s0 = a + c, s1 = a - c, s2 = b + d, s3 = rot<S>(b - d);
        a = s0 + s2; b = s1 + s3; c = s0 - s2; d = s1 - s3;
    }
}

template <int S, bool HALF>
DEV void dft8(c32* x, int st) {
    c32 e0 = x[0], e1 = x[2 * st], e2 = x[4 * st], e3 = x[6 * st];
    c32 o0 = x[st], o1 = x[3 * st], o2 = x[5 * st], o3 = x[7 * st];
    dft4<S, HALF>(e0, e1, e2, e3);
    dft4<S, HALF>(o0, o1, o2, o3);
    const float h = 0.70710678118654752f;
    o1 = cmul(o1, mk(h, S * h));
    o2 = rot<S>(o2);
    o3 = cmul(o3, mk(-h, S * h));
    x[0] = e0 + o0; x[4 * st] = e0 - o0;
    x[st] = e1 + o1; x[5 * st] = e1 - o1;
    x[2 * st] = e2 + o2; x[6 * st] = e2 - o2;
    x[3 * st] = e3 + o3; x[7 * st] = e3 - o3;
}

template <int S, bool HALF>
DEV void dft16(c32* x) {
    for (int i = 0; i < 4; i++) dft4<S, HALF>(x[i], x[i + 4], x[i + 8], x[i + 12]);
    const float h = 0.70710678118654752f, c1 = 0.92387953251128674f, s1 = 0.38268343236508977f;
    // x[n + 4k] *= exp(S 2 pi i n k / 16)
    x[5] = cmul(x[5], mk(c1, S * s1));
    x[6] = cmul(x[6], mk(h, S * h));
    x[7] = cmul(x[7], mk(s1, S * c1));
    x[9] = cmul(x[9], mk(h, S * h));
    x[10] = rot<S>(x[10]);
    x[11] = cmul(x[11], mk(-h, S * h));
    x[13] = cmul(x[13], mk(s1, S * c1));
    x[14] = cmul(x[14], mk(-h, S * h));
    x[15] = cmul(x[15], mk(-c1, -S * s1));
    for (int k = 0; k < 4; k++) dft4<S, false>(x[4 * k], x[4 * k + 1], x[4 * k + 2], x[4 * k + 3]);
    // Sitting at x[4k + m] is output k + 4m. Transpose to natural order.
    for (int i = 0; i < 4; i++)
        for (int j = i + 1; j < 4; j++) { c32 t = x[4 * i + j]; x[4 * i + j] = x[4 * j + i]; x[4 * j + i] = t; }
}

template <int LOGM>
struct Fft {
    static constexpr int M = 1 << LOGM;
    static constexpr int N = M / 2;                 // mask and window size
    static constexpr int T = M / 16;                // threads per transform
    static constexpr int B = LOGM == 13 ? 2 : 4;  // transforms per block
    static constexpr int THREADS = T * B;
    static constexpr int R0 = LOGM == 13 ? 2 : M / 256;            // first radix
    // Shared memory has 32 banks. Nudging every SEG words by PAD keeps the
    // strided writes of the early passes from piling onto the same banks.
    static constexpr int SEG = LOGM >= 12 ? 64 : 32;
    static constexpr int PAD = 4;
    static constexpr int WORDS = M * B + M * B / SEG * PAD;
    static constexpr size_t SHARED = WORDS * sizeof(float);

    DEV static int slot(int pos, int c) { int w = pos * B + c; return w + w / SEG * PAD; }

    // Where butterfly output i of thread t lands after a pass of radix R whose
    // inputs were already transformed in runs of NS.
    template <int R, int NS>
    DEV static int dest(int t, int i) {
        const int g = 16 / R, j = t + (i % g) * T;
        return (j / NS) * NS * R + j % NS + (i / g) * NS;
    }

    // Write each point to where the pass puts it, read back x[t + i*T].
    template <int R, int NS>
    DEV static void exchange(c32* v, float* sh, int t, int c) {
        for (int i = 0; i < 16; i++) sh[slot(dest<R, NS>(t, i), c)] = v[i].x;
        __syncthreads();
        for (int i = 0; i < 16; i++) v[i].x = sh[slot(t + i * T, c)];
        __syncthreads();
        for (int i = 0; i < 16; i++) sh[slot(dest<R, NS>(t, i), c)] = v[i].y;
        __syncthreads();
        for (int i = 0; i < 16; i++) v[i].y = sh[slot(t + i * T, c)];
        __syncthreads();
    }

    template <int S, int NS>
    DEV static void pass16(c32* v, int t) {
        const int k = t & (NS - 1);
        const float a = (float)(S * k) / (float)(NS * 16);
        const c32 w1 = cis(a), w2 = cis(2 * a), w4 = cis(4 * a), w8 = cis(8 * a);
        // Never more than three products deep, so rounding stays near one ulp.
        const c32 w3 = cmul(w1, w2), w12 = cmul(w4, w8);
        v[1] = cmul(v[1], w1);   v[2] = cmul(v[2], w2);   v[3] = cmul(v[3], w3);
        v[4] = cmul(v[4], w4);   v[5] = cmul(cmul(v[5], w4), w1);
        v[6] = cmul(cmul(v[6], w4), w2);   v[7] = cmul(cmul(v[7], w4), w3);
        v[8] = cmul(v[8], w8);   v[9] = cmul(cmul(v[9], w8), w1);
        v[10] = cmul(cmul(v[10], w8), w2); v[11] = cmul(cmul(v[11], w8), w3);
        v[12] = cmul(v[12], w12); v[13] = cmul(cmul(v[13], w12), w1);
        v[14] = cmul(cmul(v[14], w12), w2); v[15] = cmul(cmul(v[15], w12), w3);
        dft16<S, false>(v);
    }

    template <int S, bool HALF>
    DEV static void run(c32* v, float* sh, int t, int c) {
        // The first pass does 16/R0 small butterflies per thread.
        // Keep the braces. nvcc 13.3 with MSVC drops the statement that follows an
        // unbraced "if constexpr (false) for (...)", which here was the exchange.
        if constexpr (R0 == 16) {
            dft16<S, HALF>(v);
        } else if constexpr (R0 == 8) {
            dft8<S, HALF>(v, 2);
            dft8<S, HALF>(v + 1, 2);
        } else if constexpr (R0 == 4) {
            for (int b = 0; b < 4; b++) dft4<S, HALF>(v[b], v[b + 4], v[b + 8], v[b + 12]);
        } else {
            for (int b = 0; b < 8; b++) {
                c32 p = v[b], q = HALF ? mk(0, 0) : v[b + 8];
                v[b] = p + q;
                v[b + 8] = p - q;
            }
        }
        exchange<R0, 1>(v, sh, t, c);
        mid<S, R0>(v, sh, t, c);
    }

    template <int S, int NS>
    DEV static void mid(c32* v, float* sh, int t, int c) {
        pass16<S, NS>(v, t);
        if constexpr (NS * 16 < M) {
            exchange<16, NS>(v, sh, t, c);
            mid<S, NS * 16>(v, sh, t, c);
        }
    }
};
