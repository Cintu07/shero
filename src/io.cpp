#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STBI_FAILURE_USERMSG
#include "../third_party/stb_image.h"
#include "../third_party/stb_image_write.h"
#include "common.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <unordered_map>

size_t DeviceMem::live = 0, DeviceMem::peak = 0;
static std::unordered_map<void*, size_t> g_blocks;

void* DeviceMem::alloc(size_t bytes) {
    void* p = nullptr;
    CU(cudaMalloc(&p, bytes));
    g_blocks[p] = bytes;
    live += bytes;
    peak = std::max(peak, live);
    return p;
}
void DeviceMem::release(void* p) {
    live -= g_blocks[p];
    g_blocks.erase(p);
    cudaFree(p);
}

static const char MAGIC[8] = {'S', 'H', 'E', 'R', 'O', '0', '0', '1'};

bool save_holo(const std::string& path, const Holo& h) {
    std::error_code ec;  // a missing folder is made, any other trouble shows up in fopen
    std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    int32_t head[3] = {h.n, h.levels, (int32_t)h.z.size()};
    double opt[2] = {h.pitch, h.lambda};
    fwrite(MAGIC, 1, 8, f);
    fwrite(head, sizeof head, 1, f);
    fwrite(opt, sizeof opt, 1, f);
    fwrite(h.z.data(), 8, h.z.size(), f);
    fwrite(h.scale.data(), 8, h.z.size(), f);
    fwrite(h.phi.data(), 4, h.phi.size(), f);
    bool ok = !ferror(f);
    return fclose(f) == 0 && ok;
}

bool load_holo(const std::string& path, Holo& h) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[8];
    int32_t head[3];
    double opt[2];
    bool ok = fread(magic, 1, 8, f) == 8 && !memcmp(magic, MAGIC, 8) && fread(head, sizeof head, 1, f) == 1 &&
              fread(opt, sizeof opt, 1, f) == 1;
    ok = ok && head[0] >= 512 && head[0] <= 4096 && head[2] > 0 && head[2] <= 4096;
    if (ok) {
        h.n = head[0]; h.levels = head[1]; h.pitch = opt[0]; h.lambda = opt[1];
        h.z.resize(head[2]); h.scale.resize(head[2]); h.phi.resize((size_t)h.n * h.n);
        ok = fread(h.z.data(), 8, h.z.size(), f) == h.z.size() &&
             fread(h.scale.data(), 8, h.z.size(), f) == h.z.size() &&
             fread(h.phi.data(), 4, h.phi.size(), f) == h.phi.size();
    }
    fclose(f);
    return ok;
}

// Fit the picture inside the window, centred, black around it. A pixel value is
// already close to the square root of the light it stands for (display gamma is
// about 2), so it is used as the field amplitude directly.
bool load_target(const std::string& path, int n, std::vector<uint8_t>& out) {
    int w, h, c;
    uint8_t* px = stbi_load(path.c_str(), &w, &h, &c, 1);
    if (!px) {
        fprintf(stderr, "%s: %s\n", path.c_str(), stbi_failure_reason());
        return false;
    }
    out.assign((size_t)n * n, 0);
    const double f = (double)std::max(w, h) / n;  // source pixels per target pixel
    const double x0 = 0.5 * (w - n * f), y0 = 0.5 * (h - n * f);
    const int sub = std::max(1, (int)std::ceil(f));
    auto at = [&](int x, int y) {
        return (double)px[(size_t)std::clamp(y, 0, h - 1) * w + std::clamp(x, 0, w - 1)];
    };
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) {
            double cx = x0 + (x + 0.5) * f, cy = y0 + (y + 0.5) * f;
            if (cx < 0 || cy < 0 || cx > w || cy > h) continue;
            double acc = 0;
            for (int j = 0; j < sub; j++)
                for (int i = 0; i < sub; i++) {
                    double sx = x0 + (x + (i + 0.5) / sub) * f - 0.5, sy = y0 + (y + (j + 0.5) / sub) * f - 0.5;
                    int ix = (int)std::floor(sx), iy = (int)std::floor(sy);
                    double fx = sx - ix, fy = sy - iy;
                    acc += (at(ix, iy) * (1 - fx) + at(ix + 1, iy) * fx) * (1 - fy) +
                           (at(ix, iy + 1) * (1 - fx) + at(ix + 1, iy + 1) * fx) * fy;
                }
            out[(size_t)y * n + x] = (uint8_t)std::clamp(acc / (sub * sub) + 0.5, 0.0, 255.0);
        }
    stbi_image_free(px);
    return true;
}

bool write_png(const std::string& path, int w, int h, int comp, const uint8_t* px) {
    return stbi_write_png(path.c_str(), w, h, comp, px, w * comp) != 0;
}

#define SIZES(X) X(512, 10) X(1024, 11) X(2048, 12) X(4096, 13)
#define DECLARE(n, l)                                        \
    std::unique_ptr<Engine> make_fused_##l(const Problem&);  \
    std::unique_ptr<Viewer> make_viewer_##l(const Problem&);
SIZES(DECLARE)

static void bad_size() {
    fprintf(stderr, "mask size must be 512, 1024, 2048 or 4096\n");
    exit(2);
}
std::unique_ptr<Engine> make_fused(const Problem& p) {
#define PICK(size, l) if (p.n == size) return make_fused_##l(p);
    SIZES(PICK)
    bad_size();
    return nullptr;
}
std::unique_ptr<Viewer> make_viewer(const Problem& p) {
#define PICK_VIEW(size, l) if (p.n == size) return make_viewer_##l(p);
    SIZES(PICK_VIEW)
    bad_size();
    return nullptr;
}
