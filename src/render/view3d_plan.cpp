#include "render/view3d.h"
#include "render/view3d_internal.h"

#include <algorithm>
#include <cmath>

// What View3D's passes compute without the GPU: culling by samples, GT3's far plane, the GS's pixel arithmetic, the spin
// copies' counts and the depth of field's layers. (view3d.cpp: the passes; view3d_encode.cpp: the draws.)

namespace gt3r::render {

using namespace view3d_internal;

bool box_between_samples(const Mat4& mvp, const Vec3& c, const Vec3& half, int w, int h, int samples) {
    // Each corner in clip space: the centre plus or minus each half side.
    float at[3], side[3][3]; // x, y and w
    constexpr int kRow[3] = {0, 1, 3};
    for (int r = 0; r < 3; ++r) {
        const int k = kRow[r];
        at[r] = mvp.at(k, 0) * c.x + mvp.at(k, 1) * c.y + mvp.at(k, 2) * c.z + mvp.at(k, 3);
        side[0][r] = mvp.at(k, 0) * half.x, side[1][r] = mvp.at(k, 1) * half.y, side[2][r] = mvp.at(k, 2) * half.z;
    }
    if (at[2] - std::fabs(side[0][2]) - std::fabs(side[1][2]) - std::fabs(side[2][2]) < 1e-3f) return false; // by the eye
    float lo[2] = {1e9f, 1e9f}, hi[2] = {-1e9f, -1e9f};
    for (int i = 0; i < 8; ++i) {
        float p[3];
        for (int r = 0; r < 3; ++r)
            p[r] = at[r] + ((i & 1) ? side[0][r] : -side[0][r]) + ((i & 2) ? side[1][r] : -side[1][r]) +
                   ((i & 4) ? side[2][r] : -side[2][r]);
        const float iw = 1.0f / p[2];
        for (int a = 0; a < 2; ++a) lo[a] = std::min(lo[a], p[a] * iw), hi[a] = std::max(hi[a], p[a] * iw);
    }
    constexpr float kSpare = 1.0f / 16;
    const float n = float(std::max(samples, 1));
    for (int a = 0; a < 2; ++a) {
        const float size = float(a == 0 ? w : h);
        const float from = ((lo[a] * 0.5f + 0.5f) * size - kSpare) * n - 0.5f;
        const float to = ((hi[a] * 0.5f + 0.5f) * size + kSpare) * n - 0.5f;
        if (std::ceil(from) > to) return true; // (no whole number, a sample's place, from one to the other)
    }
    return false;
}


float item_far(const DrawItem& item, const DrawOptions& opt) {
    if (opt.far_clip <= 0 || item.background || item.helper) return 0;
    return opt.far_clip / clip_scale(item);
}

std::array<u8, 3> post_grade_pixel(const DrawOptions::PostGrade& g, u8 r, u8 gr, u8 b) {
    const float d = g.white - g.black, inv = d == 0 ? 0.0f : 1.0f / d;
    auto table = [&](float i, int c) {
        if (g.own_table) return float(g.table[size_t(i)][size_t(c)]);
        float t = (i / 255.0f - g.black) * inv;
        if (i > 0.5f) t = std::clamp(t, 0.0f, 1.0f); // entry 0 unclamped
        const float k = std::clamp(g.curve[c], 0.0f, 1.0f);
        return std::floor(std::clamp(255.0f * (t * t + 2.0f * k * t * (1.0f - t)), 0.0f, 255.0f));
    };
    const float in[3] = {float(r), float(gr), float(b)}, w[3] = {0.30f, 0.59f, 0.11f};
    const float sp = std::min(128.0f * g.saturation, 255.0f), m = std::max(128.0f - sp, 0.0f);
    std::array<u8, 3> out{};
    for (int c = 0; c < 3; ++c) {
        float sum = 0;
        for (int k = 0; k < 3; ++k) {
            const float mk = c == k ? std::floor(std::clamp(sp + m * w[k], 0.0f, 255.0f)) : std::floor(m * w[k]);
            sum += std::floor(table(in[k], c) * mk / 128.0f);
        }
        out[size_t(c)] = u8(std::min(sum, 255.0f));
    }
    return out;
}

std::array<u8, 3> gs_pixel(const float texel[3], const float color[3], const u8 fog[3], float f) {
    std::array<u8, 3> out{};
    for (int c = 0; c < 3; ++c) {
        const float t = std::floor(texel[c] + 0.05f); // the filtered texel
        const float m = std::min(std::floor(t * color[c] / 128.0f + 1e-3f), 255.0f); // MODULATE
        const float fc = fog[c];
        out[size_t(c)] = u8(std::floor(fc + (m - fc) * (f / 256.0f) + 1e-3f));
    }
    return out;
}


float picture_multiply_level(u8 level, float scale, bool adds, int pre_fix) {
    float x, y;
    picture_coefficients(std::clamp(pre_fix, 0, 255), picture_fix(scale), adds, x, y);
    const float c = float(level);
    return std::clamp(c + c * x - y * 255.0f, 0.0f, 255.0f);
}

u8 gs_bilinear_texel(const u8* px, int w, int h, float u, float v) {
    const float tu = u - 0.5f, tv = v - 0.5f, iu = std::floor(tu), iv = std::floor(tv);
    const int fu = std::min(int(std::floor((tu - iu) * 16.0f + 1e-3f)), 15);
    const int fv = std::min(int(std::floor((tv - iv) * 16.0f + 1e-3f)), 15);
    auto at = [&](int x, int y) { return int(px[size_t(std::clamp(y, 0, h - 1)) * size_t(w) + size_t(std::clamp(x, 0, w - 1))]); };
    auto lerp = [](int a, int b, int f) { return a + (((b - a) * f) >> 4); }; // (an arithmetic shift: floor)
    const int x = int(iu), y = int(iv);
    return u8(lerp(lerp(at(x, y), at(x + 1, y), fu), lerp(at(x, y + 1), at(x + 1, y + 1), fu), fv));
}

std::array<float, 2> region_uv(const float uv[2], const float region[4], const float tex_size[2],
                               const float duv_dx[2], const float duv_dy[2], float max_anisotropy) {
    const bool on[2] = {region[2] > region[0], region[3] > region[1]};
    if (!on[0] && !on[1]) return {uv[0], uv[1]};
    const float dx[2] = {duv_dx[0] * tex_size[0], duv_dx[1] * tex_size[1]};
    const float dy[2] = {duv_dy[0] * tex_size[0], duv_dy[1] * tex_size[1]};
    const float lx = std::hypot(dx[0], dx[1]), ly = std::hypot(dy[0], dy[1]);
    const float major = std::max(lx, ly), minor = std::min(lx, ly);
    const float taps = std::clamp(major / std::max(minor, 1e-6f), 1.0f, std::max(max_anisotropy, 1.0f));
    const float level = max_anisotropy < 0.5f ? 1.0f : std::exp2(std::ceil(std::log2(std::max(major / taps, 1.0f))));
    const float spread = taps > 1.0f ? 1.0f - 1.0f / std::ceil(taps) : 0.0f;
    const float* dom = lx >= ly ? dx : dy;
    std::array<float, 2> out{uv[0], uv[1]};
    for (int k = 0; k < 2; ++k) {
        if (!on[k]) continue;
        const float along = std::fabs(dom[k]) * spread;
        const float inset = (0.5f * level + 0.5f * along) / tex_size[k];
        const bool lo_in = region[k] > 0.0f, hi_in = region[k + 2] < 1.0f;
        const float mid = 0.5f * (region[k] + region[k + 2]);
        const float lo = lo_in ? std::min(region[k] + inset, hi_in ? mid : region[k + 2]) : region[k];
        const float hi = hi_in ? std::max(region[k + 2] - inset, lo_in ? mid : region[k]) : region[k + 2];
        out[size_t(k)] = std::clamp(uv[k], lo, hi);
    }
    return out;
}

int spin_copy_at(int x, int y, int sample, int cells) {
    static constexpr int kCells[16] = {0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5};
    return kCells[(y & 3) * 4 + (x & 3)] * cells / 16 + cells * sample;
}

int spin_copy_count(float spread_px, float radius_px, int samples, float gap) {
    samples = std::max(samples, 1);
    gap = std::max(gap, 1.5f); // (the pattern has 16 cells)
    int n = samples;
    const float most = std::min(96.0f, radius_px) / gap; // (copies a gap apart over a radian)
    const float cells = 24.0f / gap;
    while (float(2 * n) <= most && float(2 * n) <= cells * float(samples) && spread_px > gap * float(n)) n *= 2;
    return n;
}

int spin_copy_period(int cells) { return cells <= 1 ? 1 : cells <= 4 ? 2 : 4; }

std::array<u8, 3> sheen_vertex_bytes(const scene::Material& m, const Vec3& light, const float light_spec[3],
                                     const Vec3& viewer, const Vec3& pos, const Vec3& normal) {
    const Vec3 d = pos - viewer;
    const Vec3 r = d - normal * (2.0f * dot(d, normal));
    const float len = std::max(length(d), 1e-6f);
    const float c = std::max(dot(normalize(light), r) / len, 0.0f);
    // The program (exponent) comes from the shininess alone; Ms = 0 just adds nothing.
    const float p = m.shininess < 6 ? 4.0f : m.shininess < 12 ? 8.0f : 16.0f;
    std::array<u8, 3> out{};
    for (int i = 0; i < 3; ++i) {
        float b = std::floor(light_spec[i] * m.specular[i] * 128.0f * m.scale * std::pow(c, p));
        out[size_t(i)] = u8(int(std::fmod(b, 256.0f)));
    }
    return out;
}

// presentation §G17. GT3's lens (its race +0x97CC object): a film 1.333 (0x34FCF0) times as wide
// as high whose diagonal is the focal length, 0.001 m per mm (0x34FF90); the focal length f at
// the view's zoom from the projection's vertical scale; the focus s; one line of its 448-line frame
// on the film as the unit of blur. The near side: blurs 2^k lines, k from trunc(log2(4 + 1)) (the
// largest, 4) down to 0, each at d = f^2 s / (f^2 + N r c (s - f)) and drawn from the last one's
// distance on (the first from the eye); a distance before the near plane is skipped. Then the
// sharp picture from the last. The far side: 2^(k/2) lines, k = 0, 1, ... up to 8 lines, level
// k / 2, at weight 1/2 for even k (a mix of two levels) and 1 for odd k, each from
// d = f^2 s / (f^2 - N r c (s - f)) on, until a distance passes the far plane or turns negative
// (past the hyperfocal distance: everything beyond is in focus). With ln 2 (0x34FF9C, 0x34FFA0).
std::vector<DofLayer> dof_layers(const DrawOptions::DepthOfField& d, float proj_y, float near) {
    constexpr float kLn2 = 0.6931472f;
    constexpr int kNearSteps = 1, kFarSteps = 2;     // steps per doubling (+0x28, +0x24)
    constexpr float kNearMax = 4.0f, kFarMax = 8.0f; // the largest blurs (+0x20, +0x1C)
    // The program's expf / logf (exactly enough in double, rounded to float).
    auto exp_f = [](float x) { return float(std::exp(double(x))); };
    auto log_f = [](float x) { return float(std::log(double(x))); };
    const float film = 0.001f * d.focal_mm / std::sqrt(1.0f + 1.333f * 1.333f);
    const float f = film * 0.5f * proj_y;
    const float c = film / 448.0f;
    const float s = d.focus, f2 = f * f, sf = s - f;
    std::vector<DofLayer> out;
    float from = 0;
    for (int k = kNearSteps * int(log_f(kNearMax + 1.0f) / kLn2); k >= 0; --k) {
        const float r = exp_f(float(k) * kLn2 / float(kNearSteps));
        const float dist = f2 * s / (f2 + sf * r * c * d.f_number);
        if (dist < near) continue;
        out.push_back({k / kNearSteps, float(kNearSteps - k % kNearSteps) / float(kNearSteps), from});
        from = dist;
    }
    out.push_back({-1, 1.0f, from});
    for (int k = 0;; ++k) {
        const float r = exp_f(float(k) * kLn2 / float(kFarSteps));
        if (kFarMax < r) break;
        const float dist = f2 * s / (f2 - sf * r * c * d.f_number);
        if (d.far < dist || dist < 0) break;
        const int m = (k + 1) % kFarSteps;
        out.push_back({k / kFarSteps, m ? float(m) / float(kFarSteps) : 1.0f, dist});
    }
    return out;
}

// GT3's pyramid (table 0x330BD0, in one 640 x 224 buffer) at its sizes.
constexpr int kDofSize[5][2] = {{320, 224}, {320, 112}, {160, 112}, {160, 56}, {160, 56}};

// A level's size in kDofSize; wider pictures widen it.
std::array<int, 2> dof_level_size(int level, float aspect) {
    const int k = std::clamp(level, 0, 4);
    const float wide = std::max(aspect, 0.1f) * 0.75f; // over 4:3
    return {std::max(1, int(std::lround(float(kDofSize[k][0]) * wide))), kDofSize[k][1]};
}

// Per axis, from the frame's pixels (spacing 1): each level is the mean of two texels of the one
// before, `s` apart (a halved axis: the pair under the texel; a kept one: a texel and the next,
// which moves the picture s / 2), adding s^2 / 4 to the variance; the layers then enlarge it
// bilinearly (a tent as wide as its texels: + s^2 / 6) half a frame pixel up and left.
DofBlur dof_level_blur(int level) {
    constexpr float kFrame[2] = {640, 448};
    DofBlur b;
    const int k = std::clamp(level, 0, 4);
    for (int a = 0; a < 2; ++a) {
        float var = 0, shift = 0, prev = kFrame[a];
        for (int j = 0; j <= k; ++j) {
            const float s = kFrame[a] / prev; // the spacing of the level before (frame pixels)
            var += s * s / 4.0f;
            if (float(kDofSize[j][a]) == prev) shift += s / 2.0f;
            prev = float(kDofSize[j][a]);
        }
        const float spacing = kFrame[a] / prev;
        b.sigma[a] = std::sqrt(var + spacing * spacing / 6.0f);
        b.shift[a] = shift + 0.5f;
    }
    return b;
}

} // namespace gt3r::render
