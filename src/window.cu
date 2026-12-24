// A window onto the screen: the mask on the left, the light on the right, and a
// slider for the distance between them. Every frame is a fresh propagation from
// the mask, drawn straight into an OpenGL buffer by CUDA.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <windowsx.h>
#include <GL/gl.h>
#include "common.h"
#include <cuda_gl_interop.h>
#include <algorithm>
#include <cmath>

#define GL_PIXEL_UNPACK_BUFFER 0x88EC
#define GL_STREAM_DRAW 0x88E0
typedef void(APIENTRY* GenBuffers)(GLsizei, GLuint*);
typedef void(APIENTRY* BindBuffer)(GLenum, GLuint);
typedef void(APIENTRY* BufferData)(GLenum, ptrdiff_t, const void*, GLenum);
typedef void(APIENTRY* DeleteBuffers)(GLsizei, const GLuint*);
typedef BOOL(APIENTRY* SwapInterval)(int);

namespace {

constexpr int PANEL = 512 * 2;  // both panels are drawn at this size, then scaled

__device__ uchar4 green(float a) {  // black -> green -> white, a in [0, 1]
    a = fminf(fmaxf(a, 0.f), 1.f);
    float r = a * a * a, g = powf(a, 0.9f), b = 0.55f * a * a + 0.45f * a * a * a;
    return make_uchar4((unsigned char)(255 * r), (unsigned char)(255 * g), (unsigned char)(255 * b), 255);
}

__global__ void paint_light(const float* I, uchar4* out, int n, float exposure) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    float acc = 0;
    if (n >= PANEL) {
        const int b = n / PANEL;
        for (int j = 0; j < b; j++)
            for (int i = 0; i < b; i++) acc += I[(size_t)(y * b + j) * n + x * b + i];
        acc /= b * b;
    } else {
        const int b = PANEL / n;
        acc = I[(size_t)(y / b) * n + x / b];
    }
    out[y * PANEL + x] = green(exposure * sqrtf(acc));
}

__global__ void paint_mask(const float* phi, uchar4* out, int n) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    float t = phi[(size_t)(y * n / PANEL) * n + x * n / PANEL] * 0.15915494f;
    unsigned char g = (unsigned char)(255 * (t - floorf(t)));
    out[y * PANEL + x] = make_uchar4(g, g, g, 255);
}

struct Ui {
    int w = 1500, h = 940;
    double z = 0, z0 = 0, z1 = 0, goal = -1;
    bool drag = false, play = false, quit = false;
    std::vector<double> stops;
} ui;

struct Rect { float x, y, s; };
Rect mask_rect() { float s = std::min(ui.w * 0.30f, ui.h * 0.45f); return {ui.w * 0.03f, (ui.h - 150) * 0.5f - s * 0.5f, s}; }
Rect light_rect() { float s = std::min(ui.w * 0.61f, ui.h - 170.f); return {ui.w * 0.36f + (ui.w * 0.61f - s) * 0.5f, 20, s}; }
float track0() { return ui.w * 0.06f; }
float track1() { return ui.w * 0.94f; }
float track_y() { return ui.h - 90.f; }

void slide(int mx) {
    double f = std::clamp((mx - track0()) / (track1() - track0()), 0.f, 1.f);
    ui.z = ui.z0 + f * (ui.z1 - ui.z0);
}

LRESULT CALLBACK proc(HWND w, UINT m, WPARAM wp, LPARAM lp) {
    switch (m) {
        case WM_SIZE: ui.w = std::max(1, (int)LOWORD(lp)); ui.h = std::max(1, (int)HIWORD(lp)); return 0;
        case WM_LBUTTONDOWN:
            if (GET_Y_LPARAM(lp) > ui.h - 130) { ui.drag = true; ui.play = false; ui.goal = -1; SetCapture(w); slide(GET_X_LPARAM(lp)); }
            return 0;
        case WM_MOUSEMOVE: if (ui.drag) slide(GET_X_LPARAM(lp)); return 0;
        case WM_LBUTTONUP: ui.drag = false; ReleaseCapture(); return 0;
        case WM_MOUSEWHEEL:
            ui.goal = -1; ui.play = false;
            ui.z = std::clamp(ui.z + (ui.z1 - ui.z0) * GET_WHEEL_DELTA_WPARAM(wp) / 120.0 / 200, ui.z0, ui.z1);
            return 0;
        case WM_KEYDOWN:
            if (wp == VK_ESCAPE) ui.quit = true;
            if (wp == VK_SPACE) { ui.play = !ui.play; ui.goal = -1; }
            if (wp >= '1' && wp <= '9' && wp - '1' < ui.stops.size()) { ui.goal = ui.stops[wp - '1']; ui.play = false; }
            return 0;
        case WM_CLOSE: ui.quit = true; return 0;
    }
    return DefWindowProcA(w, m, wp, lp);
}

double exposure_at(const Holo& h, const std::vector<std::pair<double, double>>& s, double z) {
    if (z <= s.front().first) return s.front().second;
    for (size_t i = 1; i < s.size(); i++)
        if (z <= s[i].first) {
            double f = (z - s[i - 1].first) / (s[i].first - s[i - 1].first);
            return s[i - 1].second * (1 - f) + s[i].second * f;
        }
    return s.back().second;
}

}  // namespace

int run_window(Holo& h, Engine* live, const Problem* prob, int iters, float lr) {
    SetProcessDPIAware();
    HINSTANCE inst = GetModuleHandleA(nullptr);
    WNDCLASSA wc{};
    wc.style = CS_OWNDC;
    wc.lpfnWndProc = proc;
    wc.hInstance = inst;
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.lpszClassName = "shero";
    RegisterClassA(&wc);
    HWND win = CreateWindowA("shero", "shero", WS_OVERLAPPEDWINDOW | WS_VISIBLE, 80, 40, ui.w, ui.h, nullptr, nullptr, inst, nullptr);
    HDC dc = GetDC(win);
    PIXELFORMATDESCRIPTOR pfd{sizeof(pfd), 1, PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER, PFD_TYPE_RGBA, 32};
    SetPixelFormat(dc, ChoosePixelFormat(dc, &pfd), &pfd);
    HGLRC rc = wglCreateContext(dc);
    wglMakeCurrent(dc, rc);
    auto gen = (GenBuffers)wglGetProcAddress("glGenBuffers");
    auto bind = (BindBuffer)wglGetProcAddress("glBindBuffer");
    auto data = (BufferData)wglGetProcAddress("glBufferData");
    auto del = (DeleteBuffers)wglGetProcAddress("glDeleteBuffers");
    auto vsync = (SwapInterval)wglGetProcAddress("wglSwapIntervalEXT");
    if (!gen || !bind || !data || !del) { fprintf(stderr, "no OpenGL buffer objects\n"); return 1; }
    if (vsync) vsync(1);

    HFONT font = CreateFontA(-22, 0, 0, 0, FW_NORMAL, 0, 0, 0, ANSI_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, "Segoe UI");
    SelectObject(dc, font);
    ABC abc[96];
    GetCharABCWidthsA(dc, 32, 127, abc);
    GLuint glyphs = glGenLists(96);
    wglUseFontBitmapsA(dc, 32, 96, glyphs);
    auto text = [&](float x, float y, const char* s, bool centre, float g = 0.85f) {
        float wide = 0;
        for (const char* c = s; *c; c++) wide += abc[*c - 32].abcA + abc[*c - 32].abcB + abc[*c - 32].abcC;
        glColor3f(g, g, g);
        glRasterPos2f(centre ? std::max(0.f, x - wide / 2) : x, y);
        glListBase(glyphs - 32);
        glCallLists((GLsizei)strlen(s), GL_UNSIGNED_BYTE, s);
    };

    // One pixel buffer and one texture per panel.
    GLuint pbo[2], tex[2];
    cudaGraphicsResource* res[2];
    gen(2, pbo);
    glGenTextures(2, tex);
    for (int i = 0; i < 2; i++) {
        bind(GL_PIXEL_UNPACK_BUFFER, pbo[i]);
        data(GL_PIXEL_UNPACK_BUFFER, PANEL * PANEL * 4, nullptr, GL_STREAM_DRAW);
        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, PANEL, PANEL, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        CU(cudaGraphicsGLRegisterBuffer(&res[i], pbo[i], cudaGraphicsRegisterFlagsWriteDiscard));
    }
    bind(GL_PIXEL_UNPACK_BUFFER, 0);
    const dim3 grid(PANEL / 8, PANEL / 8), blk(8, 8);
    auto paint = [&](int i, auto draw) {
        uchar4* px;
        size_t bytes;
        CU(cudaGraphicsMapResources(1, &res[i], 0));
        CU(cudaGraphicsResourceGetMappedPointer((void**)&px, &bytes, res[i]));
        draw(px);
        CU(cudaGraphicsUnmapResources(1, &res[i], 0));
        bind(GL_PIXEL_UNPACK_BUFFER, pbo[i]);
        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, PANEL, PANEL, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        bind(GL_PIXEL_UNPACK_BUFFER, 0);
    };

    Problem shell;
    shell.n = h.n; shell.pitch = h.pitch; shell.lambda = h.lambda;
    auto view = make_viewer(shell);
    Buf<float> phi((size_t)h.n * h.n), I((size_t)h.n * h.n);
    CU(cudaMemcpy(phi, h.phi.data(), phi.bytes(), cudaMemcpyHostToDevice));
    view->load(phi, h.levels);

    ui.stops = h.z;
    std::sort(ui.stops.begin(), ui.stops.end());
    const double span = ui.stops.back() - ui.stops.front(), pad = span > 0 ? 0 : 0.2 * ui.stops[0];
    ui.z0 = ui.stops.front() - pad; ui.z1 = ui.stops.back() + pad;
    ui.z = ui.stops.front();

    LARGE_INTEGER fq, t0, t1;
    QueryPerformanceFrequency(&fq);
    QueryPerformanceCounter(&t0);
    double fps = 0, dir = 1, shown = 0;
    int done = 0;
    bool new_mask = true;
    std::vector<std::pair<double, double>> expo;
    auto refresh = [&] {
        expo.clear();
        for (size_t k = 0; k < h.z.size(); k++) expo.push_back({h.z[k], h.scale[k]});
        std::sort(expo.begin(), expo.end());
    };
    refresh();

    while (!ui.quit) {
        MSG msg;
        while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) { TranslateMessage(&msg); DispatchMessageA(&msg); }
        QueryPerformanceCounter(&t1);
        const double dt = std::min(0.1, double(t1.QuadPart - t0.QuadPart) / fq.QuadPart);
        t0 = t1;
        fps = fps ? 0.95 * fps + 0.05 / std::max(dt, 1e-6) : 1 / std::max(dt, 1e-6);
        if (ui.goal >= 0) {
            ui.z += (ui.goal - ui.z) * std::min(1.0, 5 * dt);
            if (std::fabs(ui.z - ui.goal) < 1e-3) { ui.z = ui.goal; ui.goal = -1; }
        }
        if (ui.play) {
            ui.z += dir * dt * (ui.z1 - ui.z0) / 6;
            if (ui.z >= ui.z1) { ui.z = ui.z1; dir = -1; }
            if (ui.z <= ui.z0) { ui.z = ui.z0; dir = 1; }
        }
        if (live && done < iters) {
            Adam ad;
            ad.lr = lr * (float)(0.05 + 0.475 * (1 + std::cos(3.14159265358979 * done / iters)));
            live->step(ad);
            done++;
            auto s = live->sums();
            for (size_t k = 0; k < s.size(); k++) h.scale[k] = s[k].scale(prob->light * h.n * h.n);
            view->load(live->phase_device(), h.levels);
            CU(cudaMemcpy(phi, live->phase_device(), phi.bytes(), cudaMemcpyDeviceToDevice));
            refresh();
            new_mask = true;
            if (done == iters) h.phi = live->phase();
        }
        view->intensity(ui.z, I);
        const float e = (float)exposure_at(h, expo, ui.z);
        paint(1, [&](uchar4* px) { paint_light<<<grid, blk>>>(I, px, h.n, e); });
        if (new_mask) paint(0, [&](uchar4* px) { paint_mask<<<grid, blk>>>(phi, px, h.n); });
        new_mask = false;

        glViewport(0, 0, ui.w, ui.h);
        glMatrixMode(GL_PROJECTION);
        glLoadIdentity();
        glOrtho(0, ui.w, ui.h, 0, -1, 1);
        glMatrixMode(GL_MODELVIEW);
        glLoadIdentity();
        glClearColor(0, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glEnable(GL_TEXTURE_2D);
        const Rect r[2] = {mask_rect(), light_rect()};
        for (int i = 0; i < 2; i++) {
            glBindTexture(GL_TEXTURE_2D, tex[i]);
            glColor3f(1, 1, 1);
            glBegin(GL_QUADS);
            glTexCoord2f(0, 0); glVertex2f(r[i].x, r[i].y);
            glTexCoord2f(1, 0); glVertex2f(r[i].x + r[i].s, r[i].y);
            glTexCoord2f(1, 1); glVertex2f(r[i].x + r[i].s, r[i].y + r[i].s);
            glTexCoord2f(0, 1); glVertex2f(r[i].x, r[i].y + r[i].s);
            glEnd();
        }
        glDisable(GL_TEXTURE_2D);
        const float a = track0(), b = track1(), y = track_y();
        auto px = [&](double z) { return a + (float)((z - ui.z0) / (ui.z1 - ui.z0)) * (b - a); };
        glColor3f(0.35f, 0.35f, 0.35f);
        glBegin(GL_QUADS);
        glVertex2f(a, y - 1); glVertex2f(b, y - 1); glVertex2f(b, y + 1); glVertex2f(a, y + 1);
        for (double s : ui.stops) { float x = px(s); glVertex2f(x - 1, y - 8); glVertex2f(x + 1, y - 8); glVertex2f(x + 1, y + 8); glVertex2f(x - 1, y + 8); }
        glEnd();
        glColor3f(1, 1, 1);
        glBegin(GL_TRIANGLE_FAN);
        for (int i = 0; i < 40; i++) glVertex2f(px(ui.z) + 11 * cosf(i * 0.15708f), y + 11 * sinf(i * 0.15708f));
        glEnd();
        char line[128];
        snprintf(line, sizeof line, "screen at %.1f mm", ui.z);
        text(px(ui.z), y + 44, line, true, 1.f);
        text(r[0].x + r[0].s / 2, r[0].y + r[0].s + 32, "the mask", true);
        SwapBuffers(dc);

        shown += dt;
        if (shown > 0.25) {
            shown = 0;
            if (live && done < iters) snprintf(line, sizeof line, "shero   %d planes   solving, step %d of %d   %.0f fps", (int)h.z.size(), done, iters, fps);
            else snprintf(line, sizeof line, "shero   %d planes in one %d x %d mask   %.0f fps", (int)h.z.size(), h.n, h.n, fps);
            SetWindowTextA(win, line);
        }
    }
    if (live && done < iters) h.phi = live->phase();
    for (auto* q : res) CU(cudaGraphicsUnregisterResource(q));
    del(2, pbo);
    glDeleteTextures(2, tex);
    wglMakeCurrent(nullptr, nullptr);
    wglDeleteContext(rc);
    ReleaseDC(win, dc);
    DestroyWindow(win);
    DeleteObject(font);
    return 0;
}
