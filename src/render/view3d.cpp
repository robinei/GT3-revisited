#include "render/view3d.h"

#include "base/file.h"
#include "base/log.h"
#include "formats/png_writer.h"
#include "platform/render_scale.h"
#include "render/guard_band.h"
#include "render/mod_shaders.h"
#include "render/view3d_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace gt3r::render {

using namespace view3d_internal;

namespace {

// The vertex uniforms of the passes over the picture: `mvp`, an identity model and no vertex lighting.
void push_picture_uniforms(SDL_GPUCommandBuffer* cmd, const Mat4& mvp = Mat4::identity()) {
    VertexUniforms vu{};
    const Mat4 id;
    std::copy(mvp.m.begin(), mvp.m.end(), vu.mvp);
    std::copy(id.m.begin(), id.m.end(), vu.model);
    std::copy(id.m.begin(), id.m.end(), vu.normal_mat);
    SDL_PushGPUVertexUniformData(cmd, 0, &vu, sizeof(vu));
    VertexLighting off{};
    SDL_PushGPUVertexUniformData(cmd, 1, &off, sizeof(off));
}

// A pass into the w x h corner of `tex` (its one color target, no depth), its contents before not kept.
SDL_GPURenderPass* begin_picture_pass(SDL_GPUCommandBuffer* cmd, SDL_GPUTexture* tex, int w, int h, bool cycle) {
    SDL_GPUColorTargetInfo ct{};
    ct.texture = tex;
    ct.load_op = SDL_GPU_LOADOP_DONT_CARE;
    ct.store_op = SDL_GPU_STOREOP_STORE;
    ct.cycle = cycle;
    SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);
    const SDL_GPUViewport vp{0, 0, float(w), float(h), 0, 1};
    const SDL_Rect sc{0, 0, w, h};
    SDL_SetGPUViewport(pass, &vp);
    SDL_SetGPUScissor(pass, &sc);
    return pass;
}

} // namespace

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

void View3D::Streamed::release(SDL_GPUDevice* dev) {
    if (vb) SDL_ReleaseGPUBuffer(dev, vb);
    if (ib) SDL_ReleaseGPUBuffer(dev, ib);
    if (tb) SDL_ReleaseGPUTransferBuffer(dev, tb);
}

bool View3D::Streamed::upload(SDL_GPUDevice* dev, SDL_GPUCommandBuffer* cmd, const void* verts, u32 vsize,
                              const void* idx, u32 isize) {
    auto grow = [&](SDL_GPUBuffer*& buf, u32& cap, u32 size, SDL_GPUBufferUsageFlags usage) {
        if (buf && cap >= size) return true;
        if (buf) SDL_ReleaseGPUBuffer(dev, buf);
        SDL_GPUBufferCreateInfo bi{};
        bi.usage = usage;
        bi.size = std::max(size, cap * 2);
        buf = SDL_CreateGPUBuffer(dev, &bi);
        cap = buf ? bi.size : 0;
        return buf != nullptr;
    };
    const u32 ioff = (vsize + 15u) & ~15u, total = ioff + isize;
    if (!grow(vb, vb_size, vsize, SDL_GPU_BUFFERUSAGE_VERTEX) || !grow(ib, ib_size, isize, SDL_GPU_BUFFERUSAGE_INDEX))
        return false;
    if (!tb || tb_size < total) {
        if (tb) SDL_ReleaseGPUTransferBuffer(dev, tb);
        SDL_GPUTransferBufferCreateInfo ti{};
        ti.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
        ti.size = std::max(total, tb_size * 2);
        tb = SDL_CreateGPUTransferBuffer(dev, &ti);
        tb_size = tb ? ti.size : 0;
        if (!tb) return false;
    }
    auto* p = static_cast<u8*>(SDL_MapGPUTransferBuffer(dev, tb, true));
    if (!p) return false;
    std::memcpy(p, verts, vsize);
    std::memcpy(p + ioff, idx, isize);
    SDL_UnmapGPUTransferBuffer(dev, tb);
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
    SDL_GPUTransferBufferLocation src{tb, 0};
    SDL_GPUBufferRegion dst{vb, 0, vsize};
    SDL_UploadToGPUBuffer(cp, &src, &dst, true); // (the last frame's draws may still read them)
    src.offset = ioff;
    dst = {ib, 0, isize};
    SDL_UploadToGPUBuffer(cp, &src, &dst, true);
    SDL_EndGPUCopyPass(cp);
    return true;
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

void View3D::flush_batch() {
    batch_ = false;
    if (pending_cmd_) {
        ctx_.note_submit();
        SDL_SubmitGPUCommandBuffer(pending_cmd_);
        pending_cmd_ = nullptr;
    }
}

View3D::~View3D() {
    flush_batch();
    release_dof_levels();
    release_target();
    if (quad_vb_) SDL_ReleaseGPUBuffer(ctx_.device(), quad_vb_);
    if (quad_ib_) SDL_ReleaseGPUBuffer(ctx_.device(), quad_ib_);
    screen_.release(ctx_.device());
    clip_.release(ctx_.device());
    release_cube();
    release_offscreen();
    release_grade_state();
    if (placeholder_cube_) SDL_ReleaseGPUTexture(ctx_.device(), placeholder_cube_);
    if (grade_table_) SDL_ReleaseGPUTexture(ctx_.device(), grade_table_);
}

void View3D::release_target() {
    for (SDL_Texture** w : {&wrapper_, &half_wrapper_, &mod_a_wrapper_, &mod_b_wrapper_}) {
        if (*w) SDL_DestroyTexture(*w);
        *w = nullptr;
    }
    SDL_GPUDevice* dev = ctx_.device();
    for (SDL_GPUTexture** t : {&color_, &msaa_, &depth_, &hdr_color_, &hdr_msaa_, &hdr_tmp_, &scene_, &last_, &snap_, &half_, &haze_src_, &dof_, &spin_mask_, &accum_, &mod_a_, &mod_b_, &mod_depth_target_}) {
        if (*t) SDL_ReleaseGPUTexture(dev, *t);
        *t = nullptr;
    }
    mod_depth_ = {};
    depth_sampleable_ = false;
    shown_ = nullptr;
    composed_ = {};
    drawn_.drawn = false;
    last_valid_ = snap_valid_ = false;
    last_pending_ = false;
    accum_count_ = 0;
    width_ = height_ = 0;
    release_osp();
}

bool View3D::ensure_target(SDL_Renderer* renderer, int w, int h) {
    if (w == width_ && h == height_ && samples_ == ctx_.msaa() && wrapper_) return true;
    release_target();
    SDL_GPUDevice* dev = ctx_.device();
    SDL_GPUTextureCreateInfo ti{};
    ti.type = SDL_GPU_TEXTURETYPE_2D;
    ti.width = u32(w);
    ti.height = u32(h);
    ti.layer_count_or_depth = 1;
    ti.num_levels = 1;

    ti.format = GpuContext::kColorFormat;
    ti.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
    ti.sample_count = SDL_GPU_SAMPLECOUNT_1;
    color_ = SDL_CreateGPUTexture(dev, &ti);
    if (ctx_.sample_count() != SDL_GPU_SAMPLECOUNT_1) {
        ti.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET;
        ti.sample_count = ctx_.sample_count();
        msaa_ = SDL_CreateGPUTexture(dev, &ti);
    }
    ti.format = ctx_.depth_format();
    ti.usage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET;
    ti.sample_count = ctx_.sample_count();
    depth_ = SDL_CreateGPUTexture(dev, &ti);
    if (!color_ || !depth_ || (ctx_.sample_count() != SDL_GPU_SAMPLECOUNT_1 && !msaa_)) {
        LOG_WARN("3D target %dx%d creation failed: %s", w, h, SDL_GetError());
        release_target();
        return false;
    }
    wrapper_ = wrap_texture(renderer, color_, w, h); // render_scale < 1 upscales, > 1 scales down
    if (!wrapper_) {
        release_target();
        return false;
    }

    width_ = w;
    height_ = h;
    samples_ = ctx_.msaa();
    return true;
}

bool View3D::ensure_hdr() {
    if (hdr_color_ && hdr_tmp_ && (ctx_.sample_count() == SDL_GPU_SAMPLECOUNT_1 || hdr_msaa_)) return true;
    if (width_ <= 0 || height_ <= 0 || !ctx_.hdr_supported()) return false;
    SDL_GPUDevice* dev = ctx_.device();
    SDL_GPUTextureCreateInfo ti{};
    ti.type = SDL_GPU_TEXTURETYPE_2D;
    ti.width = u32(width_);
    ti.height = u32(height_);
    ti.layer_count_or_depth = 1;
    ti.num_levels = 1;
    ti.format = GpuContext::kHdrFormat;
    ti.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
    ti.sample_count = SDL_GPU_SAMPLECOUNT_1;
    if (!hdr_color_) hdr_color_ = SDL_CreateGPUTexture(dev, &ti);
    if (!hdr_tmp_) hdr_tmp_ = SDL_CreateGPUTexture(dev, &ti);
    if (ctx_.sample_count() != SDL_GPU_SAMPLECOUNT_1 && !hdr_msaa_) {
        ti.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET;
        ti.sample_count = ctx_.sample_count();
        hdr_msaa_ = SDL_CreateGPUTexture(dev, &ti);
    }
    return hdr_color_ && hdr_tmp_ && (ctx_.sample_count() == SDL_GPU_SAMPLECOUNT_1 || hdr_msaa_);
}

// The supersampled picture at half size (created on first use), for SDL_BlitGPUTexture to halve
// into and the 2D renderer to composite.
bool View3D::ensure_half(SDL_Renderer* renderer) {
    if (half_wrapper_) return true;
    if (width_ <= 0 || height_ <= 0) return false;
    const int w = (width_ + 1) / 2, h = (height_ + 1) / 2;
    SDL_GPUTextureCreateInfo ti{};
    ti.type = SDL_GPU_TEXTURETYPE_2D;
    ti.width = u32(w), ti.height = u32(h);
    ti.layer_count_or_depth = 1;
    ti.num_levels = 1;
    ti.format = GpuContext::kColorFormat;
    ti.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
    ti.sample_count = SDL_GPU_SAMPLECOUNT_1;
    half_ = SDL_CreateGPUTexture(ctx_.device(), &ti);
    if (!half_) {
        LOG_WARN("3D half-size target %dx%d: %s", w, h, SDL_GetError());
        return false;
    }
    half_wrapper_ = wrap_texture(renderer, half_, w, h);
    if (!half_wrapper_) {
        SDL_ReleaseGPUTexture(ctx_.device(), half_);
        half_ = nullptr;
        return false;
    }
    half_w_ = w, half_h_ = h;
    return true;
}

bool View3D::unchanged(Drawn& d, int width, int height, const Mat4& view, const Mat4& proj, const Vec3& eye,
                       const std::vector<DrawItem>& items, const DrawOptions& opt) {
    if (!ctx_.scene_still()) {
        d.drawn = false;
        return false;
    }
    Drawn::Behind& b = behind_;
    b.nodes.clear(), b.lights.clear(), b.targets.clear(), b.verts.clear(), b.idx.clear(), b.draws.clear(), b.rects.clear();
    bool known = true; // (false: a texture whose contents nobody counts)
    auto target = [&](SDL_GPUTexture* t) {
        if (!t) return;
        b.targets.push_back(ctx_.target_drawing(t));
        known = known && b.targets.back() != 0;
    };
    for (const DrawItem& i : items) {
        if (i.nodes) {
            b.nodes.push_back(u32(i.nodes->size()));
            b.nodes.insert(b.nodes.end(), i.nodes->begin(), i.nodes->end());
        }
        if (i.lights) b.lights.push_back(*i.lights);
        target(i.texture);
    }
    target(opt.env_cube), target(opt.env_sphere);
    for (const ScreenBatch* s : {opt.haze, opt.overlay, opt.vignette}) {
        if (!s) continue;
        b.rects.insert(b.rects.end(), {s->rect.x, s->rect.y, s->rect.w, s->rect.h, float(s->verts.size()),
                                       float(s->idx.size()), float(s->draws.size())});
        b.verts.insert(b.verts.end(), s->verts.begin(), s->verts.end());
        b.idx.insert(b.idx.end(), s->idx.begin(), s->idx.end());
        b.draws.insert(b.draws.end(), s->draws.begin(), s->draws.end());
    }
    const u64 frame = ctx_.frame_serial(), changes = gpu_changes(), pipelines = ctx_.pipeline_generation();
    const int samples = ctx_.msaa(), anisotropy = ctx_.sampler_anisotropy();
    const bool sort = ctx_.scenery_sort();
    if (d.drawn && known && frame - d.frame <= 1 && d.changes == changes && d.pipelines == pipelines && d.width == width &&
        d.height == height && d.samples == samples && d.anisotropy == anisotropy && d.scenery_sort == sort &&
        d.view == view && d.proj == proj && d.eye == eye && d.options == opt && d.behind == b && d.items == items) {
        d.frame = frame;
        return true;
    }
    d.drawn = false;
    d.frame = frame, d.changes = changes, d.pipelines = pipelines;
    d.width = width, d.height = height, d.samples = samples, d.anisotropy = anisotropy, d.scenery_sort = sort;
    d.view = view, d.proj = proj, d.eye = eye, d.options = opt, d.items = items;
    std::swap(d.behind, b);
    return false;
}

void View3D::draw(SDL_Renderer* renderer, const SDL_FRect& rect, const Mat4& view, const Mat4& proj, const Vec3& eye,
                  const std::vector<DrawItem>& items, const DrawOptions& opt) {
    // The optional passes (opt.cinema) once their pipelines are built (GpuContext::prepare_cinema,
    // in the background): the picture without them until then.
    if (opt.cinema.any() && !ctx_.cinema_ready()) {
        ctx_.prepare_cinema(opt.cinema.tier3 && opt.cinema.rt_mode > 0);
        DrawOptions plain = opt;
        plain.cinema = {};
        draw(renderer, rect, view, proj, eye, items, plain);
        return;
    }
    mods_this_draw_ = mods_wanted(opt);
    // Logical (UI) rectangle -> physical pixels.
    float sx = 1, sy = 1;
    int lw = 0, lh = 0;
    SDL_RendererLogicalPresentation mode;
    SDL_FRect lr;
    if (SDL_GetRenderLogicalPresentation(renderer, &lw, &lh, &mode) && lw > 0 && lh > 0 &&
        SDL_GetRenderLogicalPresentationRect(renderer, &lr)) {
        sx = lr.w / float(lw);
        sy = lr.h / float(lh);
    }
    // The picture: render_scale < 1 renders smaller and the 2D renderer upscales it; above 1
    // (supersampling) larger, within platform::supersample_limit, and it is scaled down. The
    // targets are sized for the largest scale (render_ceiling), so the dynamic scale only changes
    // how much of them a frame uses.
    const float out_w = rect.w * sx, out_h = rect.h * sy; // on screen
    const float limit = opt.repeated ? 1.0f : std::min(scale_cap_, platform::supersample_limit(out_w, out_h));
    const float scale = std::min(ctx_.render_scale(), limit);
    const float alloc = std::clamp(std::max(scale, ctx_.render_ceiling()), 0.5f, limit);
    auto px = [](float v) { return std::max(1, int(std::lround(v))); };
    int pw = px(out_w * scale), ph = px(out_h * scale);
    int aw = px(out_w * alloc), ah = px(out_h * alloc);
    if (opt.fixed_width > 0 && opt.fixed_height > 0) aw = pw = opt.fixed_width, ah = ph = opt.fixed_height;
    // A still scene, everything it is drawn from as the frame before: its picture is in the targets. (The game goes on as
    // if it had been drawn, so a scene that moves again goes on from it.)
    const bool moving = opt.cinema.any() || mods_this_draw_ || opt.snapshot || opt.dissolve > 0 || opt.trail > 0 ||
                        opt.accumulate != DrawOptions::Accumulate::Off || capture_.count > 0;
    if (moving) drawn_.drawn = false;
    else if (unchanged(drawn_, pw, ph, view, proj, eye, items, opt) && composed_.texture && width_ == std::max(aw, pw) &&
             height_ == std::max(ah, ph) && samples_ == ctx_.msaa()) {
        flush_batch();
        composite(renderer, rect, opt);
        ctx_.note_shown_again();
        return;
    }
    if (!ensure_target(renderer, std::max(aw, pw), std::max(ah, ph))) {
        flush_batch();
        // Supersampled targets the GPU could not create (memory, size): smaller from the next frame.
        if (alloc > 1.0f && opt.fixed_width <= 0) {
            scale_cap_ = std::max(1.0f, alloc * 0.75f);
            LOG_WARN("3D view: supersampling at most %d%% from now on", int(std::lround(scale_cap_ * 100)));
        }
        return;
    }
    used_w_ = pw, used_h_ = ph;
    // Supersampled targets are not cycled: SDL keeps a cycled target once for every frame in flight
    // (about three copies), and 400% of 3840x2160 with 4x MSAA then needed over 20 GB, spilled out
    // of a 10 GB RTX 3080's memory into system memory and drew a frame a second. Uncycled, SDL
    // orders the frames' uses of each target with barriers (the GPU is the limit at that size).
    const bool cycle = !(alloc > 1.0f && opt.fixed_width <= 0);
    SDL_SetTextureScaleMode(wrapper_, opt.nearest ? SDL_SCALEMODE_NEAREST : SDL_SCALEMODE_LINEAR);
    const SDL_GPUViewport used_viewport{0, 0, float(pw), float(ph), 0, 1};
    const SDL_Rect used_rect{0, 0, pw, ph};

    batch_ = false;
    SDL_GPUCommandBuffer* cmd = pending_cmd_ ? pending_cmd_ : SDL_AcquireGPUCommandBuffer(ctx_.device());
    pending_cmd_ = nullptr;
    if (!cmd) return;

    // Photo mode: the mean of the pictures added so far, shown again without drawing the scene.
    // With none, or another size since (the window changed), drawn as usual and a new mean begun.
    if (opt.accumulate == DrawOptions::Accumulate::Show) {
        if (accum_count_ > 0 && accum_w_ == pw && accum_h_ == ph) {
            flush_last(cmd); // (show_accumulated overwrites color_)
            if (show_accumulated(cmd, pw, ph)) {
                color_ungraded_ = false;
                present(renderer, rect, opt, cmd, pw, ph, out_w, out_h, cycle, false);
                return;
            }
        }
        accum_count_ = 0;
    }
    // The last picture is copied only when this frame reads it (the snapshot below, the trail pass) or, a quiet
    // draw not being kept as the last one, before this one writes color_.
    if (opt.snapshot || opt.trail > 0 || opt.accumulate_quiet) flush_last(cmd);
    // The dissolve's frozen picture: the last one shown.
    if (opt.snapshot) {
        snap_valid_ = last_valid_ && ensure_post(&snap_);
        if (snap_valid_) {
            snap_w_ = last_w_, snap_h_ = last_h_;
            copy_picture(cmd, last_, snap_, last_w_, last_h_, cycle);
        }
    }
    // Initialising the cube opens six 1x1 render passes. Do that outside the scene pass
    // so SDL's debug viewport checks still see this view's dimensions.
    if (!opt.env_cube && !placeholder_cube_) placeholder_cube();
    // The screen draws of the passes after the scene (presentation §L6), uploaded first.
    sync_pipeline_cache();
    const ScreenUpload screen = upload_screen(cmd, opt, pw, ph);
    // The off-screen particles' passes (DrawOptions::offscreen_particles), before the scene's: laid over it where the
    // late items go (encode_after_scene).
    osp_ready_ = false;
    if (const int div = offscreen_division(opt);
        div > 0 && opt.offscreen_far != 0 && std::any_of(items.begin(), items.end(), [](const DrawItem& i) { return i.late; }))
        osp_ready_ = ensure_quad() && ensure_osp(div) && encode_offscreen_particles(cmd, view, proj, eye, items, opt, cycle);
    // So are the pieces of the triangles GT3 clips at the guard band.
    guard_on_ = opt.guard_near > 0 && upload_clipped(cmd, view, proj, eye, items, opt);
    if (has_depth_reset(items)) ensure_quad();
    // Cinema's auxiliary pass already draws a sampleable depth, even with MSAA. Otherwise keep
    // the scene depth at 1x, or draw it once at one sample for the entire chain.
    const bool want_depth = mods_this_draw_ && ctx_.mod_shaders()->needs_depth() &&
                            !(opt.accumulate == DrawOptions::Accumulate::Add && opt.accumulate_quiet);
    mod_depth_ = {nullptr, proj.at(2, 2), proj.at(2, 3)};
    if (want_depth && !opt.cinema.needs_aux() && ensure_mod_depth()) {
        if (!msaa_) mod_depth_.texture = depth_;
        else if (encode_mod_depth(cmd, view, proj, eye, items, opt, cycle)) mod_depth_.texture = mod_depth_target_;
    }
    const bool keep_depth = mod_depth_.texture == depth_;
    // With tier3 (lights, materials, shadows, SSGI) the scene is drawn into the usual 8-bit targets, and CinemaPass
    // lights it in linear HDR and adds the cars' lamps, flames and brake rotors in its own emissive pass. The view's
    // grade, lenses, glow and depth of field are left out then; the vignette, the dissolve and the trail go over
    // CinemaPass's picture (hdr_overlay_post). The scene's own HDR targets (hdr_pass, ensure_hdr) are not drawn into.
    const bool cinema_hdr = opt.cinema.tier3 && !opt.transmission && !opt.repeated;
    const bool hdr_pass = false;
    const bool vignette = screen.ok && opt.vignette && !opt.vignette->empty();
    const bool want_grade_only = !cinema_hdr && opt.post_grade.on && !vignette &&
                                 !(opt.dissolve > 0 && snap_valid_) && !(opt.trail > 0 && last_valid_);
    const bool fused_grade = want_grade_only && !ctx_.gles() && !opt.cinema.any() && !mods_this_draw_ &&
                             opt.accumulate == DrawOptions::Accumulate::Off && !opt.keep_last &&
                             !opt.transmission && opt.clear[3] >= 1.0f && opt.composite_alpha >= 1.0f &&
                             opt.fixed_width <= 0 && capture_.count == 0 &&
                             ensure_grade_state(renderer, cmd, opt.post_grade);
    const bool post = !cinema_hdr && !fused_grade && (post_wanted(opt) || vignette) && ensure_post(&scene_);
    const bool hdr_overlay_post = cinema_hdr && (vignette || (opt.dissolve > 0 && snap_valid_) ||
                                                 (opt.trail > 0 && last_valid_ && !(opt.cinema.tier2 && opt.cinema.motion_blur)));
    // The depth of field reads the picture and its depth, then writes the post passes' picture
    // (dof_) or, without them, the finished one.
    const float aspect = out_w / std::max(out_h, 1.0f);
    const bool cinema_replaces_dof = (opt.cinema.tier2 && opt.cinema.bokeh_dof) || cinema_hdr;
    const bool dof = !cinema_replaces_dof && dof_wanted(opt) && ensure_post(&scene_) &&
                     ensure_dof_levels(aspect, pw, ph, opt.dof.pyramid) && ensure_quad() && (!post || ensure_post(&dof_));
    SDL_GPUTexture* active_msaa = msaa_;
    SDL_GPUTexture* scene_target = (post || dof) ? scene_ : color_;
    // The picture after the scene and the depth of field: the passes after them draw into it, the
    // post-process passes start from it.
    SDL_GPUTexture* staged = !dof ? scene_target : post ? dof_ : color_;
    // The heat haze samples the picture as the scene (or the depth of field) left it: that pass
    // keeps its picture and depth, a copy is taken, and a second pass draws the lenses, the late
    // items and the overlay. Depth-of-field frames get the second pass too (the smoke and the glare
    // come after its composite); other frames end the scene pass with them.
    const bool lenses = !cinema_hdr && screen.ok && opt.haze && !opt.haze->empty() && ensure_post(&haze_src_);
    // Above the original's 448 lines the lenses displace the picture at the size of the original's
    // display field and keep this picture's finer detail (presentation §L6): its seams then are no
    // sharper than the original's were, so the lenses show as there, plainly in telephoto shots
    // and hardly in wide ones.
    haze_low_valid_ = lenses && ph > 448 && ensure_quad() &&
                      ensure_dof_texture(haze_low_, std::max(1, int(std::lround(480.0f * aspect))), 224);
    // The glow (DrawOptions::glow) is drawn from the picture the scene (or the depth of field)
    // left, at the start of the second pass.
    // Its picture is half as wide and a quarter as tall as the picture at most 448 lines tall (its
    // points lie radius / samples apart, wider than its texels: finer adds only work).
    const float glow_k = std::min(1.0f, 448.0f / float(std::max(ph, 1)));
    const bool glow = !cinema_hdr && opt.glow.on && opt.glow.gain > 0 && opt.glow.samples > 0 && opt.glow.radius > 0 && ensure_quad() &&
                      ensure_dof_texture(glow_, std::max(1, int(float(pw) * glow_k) / 2), std::max(1, int(float(ph) * glow_k) / 4));
    const bool after_pass = lenses || dof || glow;
    // A glow alone (multisampled, without the lenses or the depth of field) keeps no multisampled picture between the
    // passes: the scene's samples are resolved into the lenses' copy (free then), the glow's picture is taken from it,
    // and the second pass lays it back over every sample before the glow and what follows it. Its depth is kept only
    // when something after the scene tests against it (the late items, the overlay, the rims' mask); with nothing after
    // the scene the glow is added to the resolved picture alone, one sample and no depth. Storing and loading the
    // samples cost more than the glow's own work on tile GPUs; the picture is the same but where a pixel's samples
    // saturate apart.
    const bool reseed = glow && active_msaa && !lenses && !dof && ensure_post(&haze_src_);
    // The spinning rims' mask is drawn over the finished scene's depth (spin_resolve).
    const bool spin_mask = spin_mask_wanted(items);
    const bool after_depth = !reseed || spin_mask || (screen.ok && opt.overlay && !opt.overlay->empty()) ||
                             std::any_of(items.begin(), items.end(), [](const DrawItem& i) { return i.late; });
    const bool flat = reseed && !after_depth;

    hdr_active_ = hdr_pass;
    SDL_GPUColorTargetInfo ct{};
    ct.clear_color = {opt.clear[0], opt.clear[1], opt.clear[2], opt.clear[3]};
    ct.load_op = SDL_GPU_LOADOP_CLEAR;
    ct.cycle = cycle && !(opt.repeated && active_msaa);
    if (active_msaa) {
        ct.texture = active_msaa;
        // (The second pass goes on in it, unless the depth of field composites into it afresh.)
        ct.store_op = (lenses || glow) && !dof && !reseed ? SDL_GPU_STOREOP_RESOLVE_AND_STORE : SDL_GPU_STOREOP_RESOLVE;
        ct.resolve_texture = reseed && !flat ? haze_src_ : scene_target;
        ct.cycle_resolve_texture = cycle;
    } else {
        ct.texture = scene_target;
        ct.store_op = SDL_GPU_STOREOP_STORE;
    }
    SDL_GPUDepthStencilTargetInfo dt{};
    dt.texture = depth_;
    dt.clear_depth = kFarDepth;
    dt.load_op = SDL_GPU_LOADOP_CLEAR;
    dt.store_op = (after_pass && after_depth) || spin_mask || keep_depth ? SDL_GPU_STOREOP_STORE : SDL_GPU_STOREOP_DONT_CARE;
    dt.stencil_load_op = ctx_.stencil() ? dt.load_op : SDL_GPU_LOADOP_DONT_CARE; // (the frame alpha's full bit: PipelineKey::stencil)
    dt.stencil_store_op = ctx_.stencil() ? dt.store_op : SDL_GPU_STOREOP_DONT_CARE;
    dt.cycle = cycle && !opt.repeated;
    SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &ct, 1, &dt);
    if (ctx_.stencil()) SDL_SetGPUStencilReference(pass, 1);
    SDL_SetGPUViewport(pass, &used_viewport);
    SDL_SetGPUScissor(pass, &used_rect);
    frame_alpha_written_ = false;
    spin_rects_.clear();
    spin_px_ = 0.5f * float(pw);
    encode(cmd, pass, view, proj, eye, items, opt, Items::Early);
    spin_px_ = 0;
    if (!after_pass) encode_after_scene(cmd, pass, view, proj, eye, items, opt, screen);
    SDL_EndGPURenderPass(pass);
    if (dof) encode_dof(cmd, opt, proj, aspect, staged, cycle);
    if (after_pass) {
        if (glow) { // the glow's picture: the mean of the thresholded taps at half width, a quarter height
            SDL_GPURenderPass* gp = begin_picture_pass(cmd, glow_.tex, glow_.w, glow_.h, cycle);
            const float W = float(width_), H = float(height_);
            const int n = std::clamp(opt.glow.samples, 1, 16);
            const float diag = std::sqrt(float(pw) * float(pw) + float(ph) * float(ph));
            const float step = opt.glow.radius * diag / float(n);
            Resample r = Resample::corner(float(pw), float(ph), W, H);
            r.offset[0] = opt.glow.offset[0] * diag / W, r.offset[1] = opt.glow.offset[1] * diag / H;
            r.taps[0] = r.taps[1] = float(opt.glow.tent ? 2 * n - 1 : n);
            if (opt.glow.tent) r.sigma[0] = r.sigma[1] = -float(n); // (weights n - |k|)
            r.step[0] = step / W, r.step[1] = step / H;
            r.threshold = std::max(opt.glow.threshold, 0.0f);
            r.gain[0] = r.gain[1] = r.gain[2] = std::max(opt.glow.sum, 0.0f);
            encode_resample(cmd, gp, reseed && !flat ? haze_src_ : staged, r, 1.0f, 0.0f, true);
            SDL_EndGPURenderPass(gp);
        }
        if (lenses) copy_picture(cmd, staged, haze_src_, pw, ph, cycle);
        if (haze_low_valid_) { // the copy at the field's size: the mean of the texels under each texel
            SDL_GPURenderPass* lp = begin_picture_pass(cmd, haze_low_.tex, haze_low_.w, haze_low_.h, cycle);
            const float W = float(width_), H = float(height_);
            const float fx = float(pw) / float(haze_low_.w), fy = float(ph) / float(haze_low_.h);
            Resample r = Resample::corner(float(pw), float(ph), W, H);
            r.taps[0] = std::clamp(std::ceil(fx * 0.5f), 1.0f, 8.0f), r.taps[1] = std::clamp(std::ceil(fy * 0.5f), 1.0f, 8.0f);
            r.step[0] = fx / r.taps[0] / W, r.step[1] = fy / r.taps[1] / H;
            encode_resample(cmd, lp, haze_src_, r, 1.0f, 0.0f, true);
            SDL_EndGPURenderPass(lp);
        }
        SDL_GPUColorTargetInfo ht{};
        ht.load_op = reseed && !flat ? SDL_GPU_LOADOP_DONT_CARE : SDL_GPU_LOADOP_LOAD;
        if (msaa_ && !flat) {
            ht.texture = msaa_;
            ht.store_op = SDL_GPU_STOREOP_RESOLVE;
            ht.resolve_texture = staged;
        } else {
            ht.texture = staged;
            ht.store_op = SDL_GPU_STOREOP_STORE;
        }
        SDL_GPUDepthStencilTargetInfo hd = dt;
        hd.load_op = after_depth ? SDL_GPU_LOADOP_LOAD : SDL_GPU_LOADOP_CLEAR;
        hd.store_op = spin_mask || keep_depth ? SDL_GPU_STOREOP_STORE : SDL_GPU_STOREOP_DONT_CARE;
        hd.cycle = false;
        pass = SDL_BeginGPURenderPass(cmd, &ht, 1, flat ? nullptr : &hd);
        if (ctx_.stencil()) SDL_SetGPUStencilReference(pass, 1);
        if (glow) { // added over the picture, stretched to it (at the nearest depth: over everything)
            SDL_SetGPUViewport(pass, &used_viewport);
            SDL_SetGPUScissor(pass, &used_rect);
            if (reseed && !flat) { // (the resolved scene over every sample first)
                const float W = float(width_), H = float(height_);
                const Resample c = Resample::corner(float(pw), float(ph), W, H);
                encode_resample(cmd, pass, haze_src_, c, 1.0f, 1.0f, false);
            }
            const float gw = float(glow_.cap_w), gh = float(glow_.cap_h);
            Resample r = Resample::corner(float(glow_.w), float(glow_.h), gw, gh);
            r.gain[0] = r.gain[1] = r.gain[2] = opt.glow.gain;
            r.additive = true;
            // Only the flat pass omits depth. Even at 1x the pipeline must match the attachment.
            encode_resample(cmd, pass, glow_.tex, r, 1.0f, 1.0f, flat);
        }
        if (lenses) encode_screen(cmd, pass, *opt.haze, screen.haze, true);
        if (!flat) encode_after_scene(cmd, pass, view, proj, eye, items, opt, screen);
        SDL_EndGPURenderPass(pass);
    }
    guard_on_ = false; // (the other entry points draw every triangle themselves)
    if (spin_filter_wanted()) { // (a copy a sample: nothing to even out)
        spin_px_ = 0.5f * float(pw); // (the copies as the scene pass drew them)
        spin_resolve(cmd, staged, pw, ph, cycle, spin_mask && encode_spin_mask(cmd, view, proj, eye, items, opt, pw, ph));
        spin_px_ = 0;
    }
    hdr_active_ = false;
    // The vignette, the frozen picture and the last one over the picture (the trail left out under tier2's motion blur).
    auto encode_overlays = [&](bool single) {
        if (vignette) encode_screen(cmd, pass, *opt.vignette, screen.vignette, false, single);
        if (opt.dissolve > 0 && snap_valid_)
            encode_post(cmd, pass, snap_, snap_w_, snap_h_, std::min(opt.dissolve, 1.0f), nullptr, nullptr, single);
        if (opt.trail > 0 && last_valid_ && !(opt.cinema.tier2 && opt.cinema.motion_blur))
            encode_post(cmd, pass, last_, last_w_, last_h_, std::min(opt.trail, 1.0f), nullptr, nullptr, single);
    };
    if (post) {
        // The finished picture (graded), then the frozen one and the last one over it.
        // The passes' quads cover the whole picture, so every sample of a multisampled target gets the same
        // colour: without a vignette (a shape with edges) they draw straight into the one-sample picture,
        // with no resolve and no depth.
        const bool single = !vignette;
        SDL_GPUColorTargetInfo pt{};
        pt.load_op = SDL_GPU_LOADOP_DONT_CARE;
        if (msaa_ && !single) {
            pt.texture = msaa_;
            pt.store_op = SDL_GPU_STOREOP_RESOLVE;
            pt.resolve_texture = color_;
            pt.cycle_resolve_texture = cycle;
        } else {
            pt.texture = color_;
            pt.store_op = SDL_GPU_STOREOP_STORE;
        }
        pt.cycle = cycle;
        SDL_GPUDepthStencilTargetInfo pd = dt;
        pd.store_op = SDL_GPU_STOREOP_DONT_CARE;
        SDL_GPUTexture* table = opt.post_grade.on && opt.post_grade.own_table ? grade_table_texture(cmd, opt.post_grade) : nullptr;
        pass = SDL_BeginGPURenderPass(cmd, &pt, 1, single ? nullptr : &pd);
        if (ctx_.stencil()) SDL_SetGPUStencilReference(pass, 1);
        encode_post(cmd, pass, staged, pw, ph, 1.0f, opt.post_grade.on ? &opt.post_grade : nullptr, table, single);
        encode_overlays(single);
        SDL_EndGPURenderPass(pass);
    }
    if (opt.cinema.any()) {
        // The scene's commands are submitted first: the GPU draws them while CinemaPass's passes are recorded.
        ctx_.note_submit();
        SDL_SubmitGPUCommandBuffer(cmd);
        cmd = SDL_AcquireGPUCommandBuffer(ctx_.device());
        if (!cmd) return;
        if (!cinema_) cinema_ = std::make_unique<CinemaPass>(ctx_);
        SDL_GPUTexture* depth = cinema_->encode(cmd, color_, color_, cinema_hdr, pw, ph, width_, height_,
                                                view, proj, eye, items, opt, cycle);
        if (want_depth && depth) mod_depth_.texture = depth;
    }
    if (hdr_overlay_post) {
        // The overlays over CinemaPass's picture (color_), in one single-sample pass.
        SDL_GPUColorTargetInfo pt{};
        pt.texture = color_;
        pt.load_op = SDL_GPU_LOADOP_LOAD;
        pt.store_op = SDL_GPU_STOREOP_STORE;
        pt.cycle = false;
        pass = SDL_BeginGPURenderPass(cmd, &pt, 1, nullptr);
        encode_overlays(true);
        SDL_EndGPURenderPass(pass);
    }
    if (opt.accumulate == DrawOptions::Accumulate::Add && opt.accumulate_quiet) {
        add_accumulated(cmd, pw, ph, false); // (into the mean only: the frame's last render shows it)
        ctx_.note_submit();
        SDL_SubmitGPUCommandBuffer(cmd);
        return;
    }
    if (opt.accumulate == DrawOptions::Accumulate::Add) add_accumulated(cmd, pw, ph); // (color_ then holds the mean)
    if (opt.keep_last && ensure_post(&last_)) {
        // Not copied yet: color_ keeps this picture until the next draw writes it (flush_last).
        last_valid_ = true;
        last_pending_ = true;
        last_w_ = pw, last_h_ = ph;
        last_cycle_ = cycle;
    } else {
        // (Nothing kept, or no texture to keep it in: a pending picture is not copied after color_ is rewritten,
        // and last_ no longer holds the last picture.)
        last_pending_ = false;
        last_valid_ = false;
    }
    color_ungraded_ = fused_grade;
    if (fused_grade) color_grade_ = opt.post_grade;
    present(renderer, rect, opt, cmd, pw, ph, out_w, out_h, cycle, fused_grade);
    drawn_.drawn = !moving && ctx_.scene_still();
}

void View3D::present(SDL_Renderer* renderer, const SDL_FRect& rect, const DrawOptions& opt, SDL_GPUCommandBuffer* cmd,
                     int pw, int ph, float out_w, float out_h, bool cycle, bool fused_grade) {
    // The shader mods' passes over the finished picture: their last picture is the one shown.
    SDL_GPUTexture* picture = color_;
    SDL_Texture* shown = wrapper_;
    if (mods_this_draw_ && !fused_grade) {
        ModShaders& mods = *ctx_.mod_shaders();
        const auto alpha = opt.transmission ? ModShaders::Alpha::Transmission
                         : opt.clear[3] < 1 ? ModShaders::Alpha::Coverage : ModShaders::Alpha::Ignore;
        if (ensure_mod_target(renderer, mod_a_, mod_a_wrapper_) &&
            (mods.chain_size() < 2 || ensure_mod_target(renderer, mod_b_, mod_b_wrapper_)))
            if (SDL_GPUTexture* out = mods.encode(cmd, color_, mod_a_, mod_b_, pw, ph, width_, height_, cycle, alpha, mod_depth_)) {
                picture = out;
                shown = out == mod_a_ ? mod_a_wrapper_ : mod_b_wrapper_;
                SDL_SetTextureScaleMode(shown, opt.nearest ? SDL_SCALEMODE_NEAREST : SDL_SCALEMODE_LINEAR);
            }
    }
    shown_ = picture;
    if (capture_.count > 0) capture_frame(cmd);
    // Supersampled past twice the on-screen size: halved first by a linear blit (each pixel the
    // mean of 2 x 2), so the 2D renderer's linear scaling, which reads 2 x 2 texels per pixel,
    // still takes in every one (4x: a 4 x 4 box in all).
    int sw = pw, sh = ph, tw = width_, th = height_;
    if (opt.fixed_width <= 0 && (float(pw) > 2.0f * out_w + 0.5f || float(ph) > 2.0f * out_h + 0.5f) &&
        ensure_half(renderer)) {
        sw = (pw + 1) / 2, sh = (ph + 1) / 2;
        SDL_GPUBlitInfo bi{};
        bi.source.texture = picture, bi.source.w = u32(pw), bi.source.h = u32(ph);
        bi.destination.texture = half_, bi.destination.w = u32(sw), bi.destination.h = u32(sh);
        bi.load_op = SDL_GPU_LOADOP_DONT_CARE;
        bi.filter = SDL_GPU_FILTER_LINEAR;
        bi.cycle = cycle;
        SDL_BlitGPUTexture(cmd, &bi);
        shown = half_wrapper_, tw = half_w_, th = half_h_;
    }
    ctx_.note_submit();
    SDL_SubmitGPUCommandBuffer(cmd);
    if (capture_.count > 0 && capture_.frame == capture_.first + capture_.count) write_capture();

    // The used corner, scaled. Linear filtering would blend the texel beyond its right and
    // bottom edges (unused, the clear colour) into the last pixels: stop half a texel short.
    const float inset = opt.nearest ? 0.0f : 0.5f;
    composed_.texture = shown;
    composed_.src = {0, 0, float(sw) - (sw < tw ? inset : 0.0f), float(sh) - (sh < th ? inset : 0.0f)};
    // DrawItem::frame_alpha left the PS2-style frame alpha in the target, or a shader mod wrote an alpha of its own:
    // copy the colour only (the 2D frame keeps its own opaque alpha).
    composed_.color_only = frame_alpha_written_ || picture != color_;
    composed_.graded = fused_grade;
    composite(renderer, rect, opt);
}

// The last picture drawn (composed_) over what the 2D renderer already holds.
void View3D::composite(SDL_Renderer* renderer, const SDL_FRect& rect, const DrawOptions& opt) {
    SDL_Texture* shown = composed_.texture;
    // Opaque pictures replace what is behind (texel alpha is reflectivity, not coverage);
    // a transparent clear or a partial composite blends over it.
    bool over = opt.clear[3] < 1.0f || opt.composite_alpha < 1.0f;
    SDL_SetTextureBlendMode(shown, over ? SDL_BLENDMODE_BLEND : SDL_BLENDMODE_NONE);
    if (!over && composed_.color_only) {
        static const SDL_BlendMode kColourOnly =
            SDL_ComposeCustomBlendMode(SDL_BLENDFACTOR_ONE, SDL_BLENDFACTOR_ZERO, SDL_BLENDOPERATION_ADD,
                                       SDL_BLENDFACTOR_ZERO, SDL_BLENDFACTOR_ONE, SDL_BLENDOPERATION_ADD);
        SDL_SetTextureBlendMode(shown, kColourOnly);
    }
    SDL_SetTextureAlphaModFloat(shown, std::clamp(opt.composite_alpha, 0.0f, 1.0f));
    // A transmission picture: its colour as is, and the target's alpha (1 there) times what the
    // picture lets through: 1 - that = the coverage.
    if (opt.transmission) {
        static const SDL_BlendMode kCoverage = SDL_ComposeCustomBlendMode(
            SDL_BLENDFACTOR_ONE, SDL_BLENDFACTOR_ZERO, SDL_BLENDOPERATION_ADD, SDL_BLENDFACTOR_ZERO,
            SDL_BLENDFACTOR_ONE_MINUS_SRC_ALPHA, SDL_BLENDOPERATION_ADD);
        SDL_SetTextureBlendMode(shown, kCoverage);
        SDL_SetTextureAlphaModFloat(shown, 1.0f);
    }
#if SDL_VERSION_ATLEAST(3, 4, 0)
    if (composed_.graded && grade_state_) SDL_SetGPURenderState(renderer, grade_state_);
#endif
    SDL_RenderTexture(renderer, shown, &composed_.src, &rect);
#if SDL_VERSION_ATLEAST(3, 4, 0)
    if (composed_.graded && grade_state_) SDL_SetGPURenderState(renderer, nullptr);
#endif
    SDL_SetTextureAlphaModFloat(shown, 1.0f);
}

void View3D::release_grade_state() {
#if SDL_VERSION_ATLEAST(3, 4, 0)
    if (grade_state_) SDL_DestroyGPURenderState(grade_state_);
    grade_state_ = nullptr;
#endif
    grade_state_renderer_ = nullptr;
    grade_state_table_ = nullptr;
}

bool View3D::ensure_grade_state(SDL_Renderer* renderer, SDL_GPUCommandBuffer* cmd, const DrawOptions::PostGrade& g) {
#if SDL_VERSION_ATLEAST(3, 4, 0)
    SDL_GPUShader* fs = ctx_.present_grade_shader();
    if (!fs || !renderer) return false;
    SDL_GPUTexture* table = g.own_table ? grade_table_texture(cmd, g) : nullptr;
    SDL_GPUTexture* bound_table = table ? table : ctx_.white_texture();
    if (!grade_state_ || grade_state_renderer_ != renderer || grade_state_table_ != bound_table ||
        grade_state_samplers_ != ctx_.sampler_generation()) {
        release_grade_state();
        SDL_GPUTextureSamplerBinding tb{bound_table, ctx_.sampler(true, true, true)};
        SDL_GPURenderStateCreateInfo si{};
        si.fragment_shader = fs;
        si.num_sampler_bindings = 1;
        si.sampler_bindings = &tb;
        grade_state_ = SDL_CreateGPURenderState(renderer, &si);
        if (!grade_state_) return false;
        grade_state_renderer_ = renderer;
        grade_state_table_ = bound_table;
        grade_state_samplers_ = ctx_.sampler_generation();
    }
    struct PresentGradeUniforms {
        float grade[4];
        float levels[4];
        float diag[4];
        float off[4];
    } pgu{};
    const float d = g.white - g.black;
    pgu.grade[0] = std::clamp(g.curve[0], 0.0f, 1.0f);
    pgu.grade[1] = std::clamp(g.curve[1], 0.0f, 1.0f);
    pgu.grade[2] = std::clamp(g.curve[2], 0.0f, 1.0f);
    pgu.grade[3] = d == 0.0f ? 0.0f : 1.0f / d;
    pgu.levels[0] = g.black;
    pgu.levels[1] = table ? 2.0f : 1.0f;
    const float sp = std::min(128.0f * g.saturation, 255.0f);
    const float m = std::max(128.0f - sp, 0.0f);
    const float w[3] = {0.30f, 0.59f, 0.11f};
    for (int i = 0; i < 3; ++i) {
        pgu.off[i] = std::floor(m * w[i]);
        pgu.diag[i] = std::floor(std::clamp(sp + m * w[i], 0.0f, 255.0f));
    }
    return SDL_SetGPURenderStateFragmentUniforms(grade_state_, 0, &pgu, sizeof(pgu));
#else
    (void)renderer;
    (void)cmd;
    (void)g;
    return false;
#endif
}

// Upgrade only the depth attachment, leaving snapshots and the photo accumulation intact.
bool View3D::ensure_mod_depth() {
    if (depth_sampleable_ || mod_depth_target_) return true;
    SDL_GPUTextureCreateInfo ti{};
    ti.type = SDL_GPU_TEXTURETYPE_2D;
    ti.format = ctx_.depth_format();
    ti.usage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
    ti.width = u32(width_), ti.height = u32(height_);
    ti.layer_count_or_depth = 1;
    ti.num_levels = 1;
    ti.sample_count = SDL_GPU_SAMPLECOUNT_1;
    SDL_GPUDevice* dev = ctx_.device();
    if (!SDL_GPUTextureSupportsFormat(dev, ti.format, ti.type, ti.usage)) return false;
    SDL_GPUTexture* t = SDL_CreateGPUTexture(dev, &ti);
    if (!t) return false;
    if (msaa_) mod_depth_target_ = t;
    else {
        SDL_ReleaseGPUTexture(dev, depth_);
        depth_ = t;
        depth_sampleable_ = true;
    }
    return true;
}

// SDL resolves colour only. Reuse the particles' single-sample depth pipelines over the whole
// view, with the scene's own geometry. The first mod target doubles as the unused colour attachment.
bool View3D::encode_mod_depth(SDL_GPUCommandBuffer* cmd, const Mat4& view, const Mat4& proj, const Vec3& eye,
                              const std::vector<DrawItem>& items, const DrawOptions& opt, bool cycle) {
    if (!ensure_post(&mod_a_)) return false;
    SDL_GPUColorTargetInfo ct{};
    ct.texture = mod_a_;
    ct.load_op = SDL_GPU_LOADOP_DONT_CARE;
    ct.store_op = SDL_GPU_STOREOP_DONT_CARE;
    ct.cycle = cycle;
    SDL_GPUDepthStencilTargetInfo dt{};
    dt.texture = mod_depth_target_;
    dt.clear_depth = kFarDepth;
    dt.load_op = SDL_GPU_LOADOP_CLEAR;
    dt.store_op = SDL_GPU_STOREOP_STORE;
    dt.stencil_load_op = SDL_GPU_LOADOP_DONT_CARE;
    dt.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE;
    dt.cycle = cycle;
    SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &ct, 1, &dt);
    if (!pass) return false;
    const SDL_GPUViewport vp{0, 0, float(used_w_), float(used_h_), 0, 1};
    const SDL_Rect sc{0, 0, used_w_, used_h_};
    SDL_SetGPUViewport(pass, &vp);
    SDL_SetGPUScissor(pass, &sc);
    osp_pass_ = 1;
    encode(cmd, pass, view, proj, eye, items, opt, Items::ModDepth);
    osp_pass_ = 0;
    SDL_EndGPURenderPass(pass);
    return true;
}

bool View3D::mods_wanted(const DrawOptions& o) {
    ModShaders* mods = ctx_.mod_shaders();
    return mods && o.allows_mod_shaders() && mods->ready();
}

// A picture of the shader mods' passes, target-sized (made when first needed).
bool View3D::ensure_mod_target(SDL_Renderer* renderer, SDL_GPUTexture*& t, SDL_Texture*& wrapper) {
    if (wrapper) return true;
    if (!ensure_post(&t)) return false;
    wrapper = wrap_texture(renderer, t, width_, height_);
    if (!wrapper) {
        SDL_ReleaseGPUTexture(ctx_.device(), t);
        t = nullptr;
    }
    return wrapper != nullptr;
}

bool View3D::post_wanted(const DrawOptions& o) const {
    return o.post_grade.on || (o.dissolve > 0 && snap_valid_) || (o.trail > 0 && last_valid_);
}

// A picture-sized texture of the post-process passes (created on first use), `what` naming it in the log.
bool View3D::ensure_post(SDL_GPUTexture** t, SDL_GPUTextureFormat format, const char* what) {
    if (*t) return true;
    if (width_ <= 0 || height_ <= 0) return false;
    SDL_GPUTextureCreateInfo ti{};
    ti.type = SDL_GPU_TEXTURETYPE_2D;
    ti.width = u32(width_), ti.height = u32(height_);
    ti.layer_count_or_depth = 1;
    ti.num_levels = 1;
    ti.format = format;
    ti.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
    ti.sample_count = SDL_GPU_SAMPLECOUNT_1;
    *t = SDL_CreateGPUTexture(ctx_.device(), &ti);
    if (!*t) LOG_WARN("3D %s target %dx%d: %s", what, width_, height_, SDL_GetError());
    return *t != nullptr;
}

void View3D::release_accumulation() {
    accum_count_ = 0;
    if (accum_) SDL_ReleaseGPUTexture(ctx_.device(), accum_), accum_ = nullptr;
}

// The finished picture (color_) into the running mean (photo mode's, DrawOptions::accumulate: accum_, target-sized
// as the post-process pictures): the k-th at weight 1 / k over the mean of the k - 1 before it (the first replaces what
// was there), then the mean back into color_ to be shown. The mean is never cycled: each picture reads the last one's.
bool View3D::add_accumulated(SDL_GPUCommandBuffer* cmd, int pw, int ph, bool show) {
    if (!ensure_post(&accum_, ctx_.accum_format(), "accumulation") || !ensure_quad()) return false;
    if (accum_w_ != pw || accum_h_ != ph) accum_count_ = 0; // (another size: a new mean)
    accum_w_ = pw, accum_h_ = ph;
    const float W = float(width_), H = float(height_);
    // One bilinear tap at each texel's centre: the texel itself.
    Resample r = Resample::corner(float(pw), float(ph), W, H);
    r.transfer = accum_linear() ? 1 : 0;
    const SDL_GPUViewport vp{0, 0, float(pw), float(ph), 0, 1};
    const SDL_Rect sc{0, 0, pw, ph};
    SDL_GPUColorTargetInfo at{};
    at.texture = accum_;
    at.load_op = accum_count_ == 0 ? SDL_GPU_LOADOP_DONT_CARE : SDL_GPU_LOADOP_LOAD;
    at.store_op = SDL_GPU_STOREOP_STORE;
    SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &at, 1, nullptr);
    SDL_SetGPUViewport(pass, &vp);
    SDL_SetGPUScissor(pass, &sc);
    encode_resample(cmd, pass, color_, r, 1.0f / float(accum_count_ + 1), 0.0f, true, nullptr, true);
    SDL_EndGPURenderPass(pass);
    ++accum_count_;
    return !show || show_accumulated(cmd, pw, ph);
}

// The running mean into color_ (to the colour format), for the composite.
bool View3D::show_accumulated(SDL_GPUCommandBuffer* cmd, int pw, int ph) {
    const float W = float(width_), H = float(height_);
    Resample r = Resample::corner(float(pw), float(ph), W, H);
    r.transfer = accum_linear() ? 2 : 0;
    const SDL_GPUViewport vp{0, 0, float(pw), float(ph), 0, 1};
    const SDL_Rect sc{0, 0, pw, ph};
    SDL_GPUColorTargetInfo ct{};
    ct.texture = color_;
    ct.load_op = SDL_GPU_LOADOP_LOAD; // (its alpha: the frame alpha the composite may keep)
    ct.store_op = SDL_GPU_STOREOP_STORE;
    SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr);
    SDL_SetGPUViewport(pass, &vp);
    SDL_SetGPUScissor(pass, &sc);
    encode_resample(cmd, pass, accum_, r, 1.0f, 0.0f, true);
    SDL_EndGPURenderPass(pass);
    return true;
}

// The last picture shown still sits in color_ (draw did not copy it): copy it to last_ before color_ is
// written again. Every writer of color_ that does not replace or invalidate last_ calls this first.
void View3D::flush_last(SDL_GPUCommandBuffer* cmd) {
    if (!last_pending_) return;
    last_pending_ = false;
    if (last_valid_ && last_ && color_) copy_picture(cmd, color_, last_, last_w_, last_h_, last_cycle_);
}

void View3D::copy_picture(SDL_GPUCommandBuffer* cmd, SDL_GPUTexture* from, SDL_GPUTexture* to, int w, int h,
                          bool cycle) {
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
    SDL_GPUTextureLocation src{}, dst{};
    src.texture = from, dst.texture = to;
    SDL_CopyGPUTextureToTexture(cp, &src, &dst, u32(w), u32(h), 1, cycle); // the picture's corner
    SDL_EndGPUCopyPass(cp);
}

// One picture (its picture_w x picture_h corner of a target-sized texture) over this frame's
// picture through the model shader's post mode (params.w 5): sampled 1:1 when the sizes match
// (scaled when the dynamic scale changed since it was taken), graded when `grade` is given,
// blended at `alpha` (1: replaces); `single`: drawn into a one-sample target with no depth.
void View3D::encode_post(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, SDL_GPUTexture* picture, int picture_w,
                         int picture_h, float alpha, const DrawOptions::PostGrade* grade, SDL_GPUTexture* table,
                         bool single) {
    // The quad's texture coordinates span the whole texture: a viewport that many target-sizes
    // across puts the picture's corner over this frame's (the whole target when the sizes match);
    // the scissor keeps to this frame's.
    SDL_GPUViewport vp{0, 0, float(width_), float(height_), 0, 1};
    if (picture_w != used_w_ || picture_h != used_h_) {
        vp.w = float(used_w_) * float(width_) / float(picture_w);
        vp.h = float(used_h_) * float(height_) / float(picture_h);
        // Past the smallest viewport limit Vulkan allows: an old picture from a much smaller scale.
        if (vp.w > std::max(4096.0f, float(width_)) || vp.h > std::max(4096.0f, float(height_))) return;
    }
    const SDL_Rect sc{0, 0, used_w_, used_h_};
    SDL_SetGPUViewport(pass, &vp);
    SDL_SetGPUScissor(pass, &sc);
    if (!ensure_quad()) return;
    PipelineKey key;
    key.blend = alpha >= 1.0f ? BlendMode::Opaque : BlendMode::Alpha;
    key.cull = CullMode::None;
    key.depth_write = false;
    key.single = single;
    key.post = true;
    SDL_GPUGraphicsPipeline* p = get_pipeline(key);
    if (!p) return;
    SDL_BindGPUGraphicsPipeline(pass, p);
    SDL_GPUBufferBinding vb{quad_vb_, 0}, ib{quad_ib_, 0};
    SDL_BindGPUVertexBuffers(pass, 0, &vb, 1);
    SDL_BindGPUIndexBuffer(pass, &ib, SDL_GPU_INDEXELEMENTSIZE_32BIT);
    push_picture_uniforms(cmd);
    SDL_GPUTextureSamplerBinding sbs[3] = {{picture, ctx_.sampler(true, true)},
                                           {placeholder_cube(), ctx_.sampler(true, true)},
                                           {table ? table : ctx_.white_texture(), ctx_.sampler(true, true, true)}};
    SDL_BindGPUFragmentSamplers(pass, 0, sbs, 3);
    FragmentUniforms fu{};
    fu.params[0] = -1, fu.params[1] = 1, fu.params[3] = 5;
    fu.tint[0] = fu.tint[1] = fu.tint[2] = 1, fu.tint[3] = alpha;
    if (grade) {
        for (int i = 0; i < 3; ++i) fu.grade[i] = grade->curve[i];
        fu.grade[3] = grade->saturation;
        fu.grade2[0] = grade->black, fu.grade2[1] = grade->white, fu.grade2[2] = table ? 2.0f : 1.0f;
    }
    SDL_PushGPUFragmentUniformData(cmd, 0, &fu, sizeof(fu));
    SDL_DrawGPUIndexedPrimitives(pass, 6, 1, 0, 0, 0);
    ++stats_.draw_calls;
}

// --- The passes after the scene (presentation §L6) -------------------------------------------

View3D::ScreenUpload View3D::upload_screen(SDL_GPUCommandBuffer* cmd, const DrawOptions& o, int picture_w,
                                           int picture_h) {
    ScreenUpload up;
    const ScreenBatch* batches[3] = {o.haze, o.overlay, o.vignette};
    u32* firsts[3] = {&up.haze, &up.overlay, &up.vignette};
    std::vector<scene::Vertex> verts;
    std::vector<u32> idx;
    for (int k = 0; k < 3; ++k) {
        const ScreenBatch* b = batches[k];
        *firsts[k] = u32(idx.size());
        if (!b || b->empty()) continue;
        const u32 base = u32(verts.size());
        const float rw = std::max(b->rect.w, 1e-6f), rh = std::max(b->rect.h, 1e-6f);
        for (const ScreenBatch::Vertex& s : b->verts) {
            scene::Vertex v{};
            const float nx = (s.x - b->rect.x) / rw, ny = (s.y - b->rect.y) / rh;
            v.pos[0] = 2.0f * nx - 1.0f, v.pos[1] = 1.0f - 2.0f * ny, v.pos[2] = s.depth;
            if (k == 0) v.pos[2] = 1.0f; // the haze: in front of everything
            v.normal[2] = 1;
            if (k == 0) { // the haze: texture coordinates in the rect's units, on the copy's picture corner
                v.uv[0] = (s.u - b->rect.x) / rw * float(picture_w) / float(std::max(width_, 1));
                v.uv[1] = (s.v - b->rect.y) / rh * float(picture_h) / float(std::max(height_, 1));
            } else {
                v.uv[0] = s.u, v.uv[1] = s.v;
            }
            u32 c = 0;
            for (int i = 0; i < 4; ++i) c |= u32(std::lround(std::clamp(s.rgba[i], 0.0f, 1.0f) * 255.0f)) << (8 * i);
            v.color = c;
            verts.push_back(v);
        }
        for (u32 i : b->idx) idx.push_back(base + i);
    }
    if (verts.empty() || idx.empty()) return up;
    up.ok = screen_.upload(ctx_.device(), cmd, verts.data(), u32(verts.size() * sizeof(scene::Vertex)), idx.data(),
                           u32(idx.size() * sizeof(u32)));
    return up;
}

bool View3D::upload_clipped(SDL_GPUCommandBuffer* cmd, const Mat4& view, const Mat4& proj, const Vec3& eye,
                            const std::vector<DrawItem>& items, const DrawOptions& opt) {
    clipped_.clear();
    const Mat4 view_proj = proj * view;
    float planes[6][4];
    frustum_planes(view_proj, planes);
    auto& corners = clip_corners_;
    auto& tris = clip_tris_;
    auto& soa = clip_soa_;
    auto& outside = clip_outside_;
    corners.clear();
    tris.clear();
    for (const DrawItem& item : items) {
        const GpuModel* model = item.model;
        const GpuModel::Geometry* g = model ? model->geometry() : nullptr;
        if (!item.guard_band || !g || !model->valid() || item.late) continue;
        const float near_w = opt.guard_near / clip_scale(item);
        const float far_w = item_far(item, opt);
        const int lod = item_lod(item, opt);
        const GuardBand band(view_proj, near_w, far_w);
        const std::vector<GpuModel::MeshInfo>& meshes = model->meshes();
        for_each_mesh(item, [&](size_t mi) {
            const GpuModel::MeshInfo& mesh = meshes[mi];
            if (lod >= 0 && mesh.lod != lod) return;
            const Placed m = place(item, mesh, eye);
            if (culled(item, m, opt, planes, view) || band.inside(m.center, m.radius))
                return;
            // The mesh's vertices in clip space, and whether GT3's VU clips them: with a margin, so
            // every vertex model.vert finds outside is (a triangle the static draw leaves out is
            // always here; the clipped draw drops what the GPU keeps itself).
            const size_t first = size_t(mesh.vertex_offset);
            const size_t end = mi + 1 < meshes.size() ? size_t(meshes[mi + 1].vertex_offset) : g->vertices.size();
            if (end <= first || end > g->vertices.size()) return; // (no vertices: no triangle to clip)
            const Mat4 mvp = view_proj * m.world;
            const size_t nv = end - first;
            // The vertices in clip space (x, y, w, in runs), and their positions: the geometry's own
            // runs (Geometry::positions), else copied here as the vertices are reached.
            const size_t all = g->vertices.size();
            const bool runs = g->positions.size() == 3 * all;
            soa.resize(runs ? 3 * nv : 6 * nv);
            outside.assign(nv, 0xFF); // 0xFF: not transformed yet; else clip_transform's flags
            float* const cx = soa.data();
            float* const cy = cx + nv;
            float* const cw = cy + nv;
            float* const own = cw + nv; // (without the geometry's runs)
            const float* const px = runs ? g->positions.data() + first : own;
            const float* const py = runs ? px + all : own + nv;
            const float* const pz = runs ? py + all : own + 2 * nv;
            const float near_guard = near_w * (1.0f + 1e-4f) + 1e-6f;
            const float far_guard = far_w * (1.0f - 1e-4f);
            const ClipXform xf{mvp.m[0], mvp.m[4], mvp.m[8],  mvp.m[12], // x row
                               mvp.m[1], mvp.m[5], mvp.m[9],  mvp.m[13], // y row
                               mvp.m[3], mvp.m[7], mvp.m[11], mvp.m[15], // w row
                               near_w,   far_w,    near_guard, far_guard};
            const scene::Vertex* vbase = g->vertices.data() + first;
            // Vertices [lo, end): their positions in runs, then into clip space (doing a vertex
            // again gives the same result).
            auto transform = [&](size_t lo, size_t end) {
                if (!runs)
                    for (size_t k = lo; k < end; ++k)
                        own[k] = vbase[k].pos[0], own[nv + k] = vbase[k].pos[1], own[2 * nv + k] = vbase[k].pos[2];
                clip_transform(xf, px, py, pz, cx, cy, cw, outside.data(), lo, end);
            };
            auto vertex = [&](u32 k) {
                if (outside[k] == 0xFF) transform(k, size_t(k) + 1);
            };
            // The primitives to walk (those their spheres leave open), each with the run of vertices
            // its triangles use when that run is about its own size: GT3's packets own their
            // vertices, so neighbours' runs join and the vertices are transformed a run at a time.
            auto& walk = clip_walk_;
            walk.clear();
            const size_t isz = g->indices.size();
            for (size_t pi = 0; pi < mesh.primitives.size(); ++pi) {
                const scene::Primitive& p = mesh.primitives[pi];
                // A primitive wholly inside (none of its triangles clipped) or wholly past the far
                // plane (all culled; the primitive's own draw leaves them out too) needs nothing.
                if (pi < mesh.primitive_spheres.size()) {
                    const GpuModel::MeshInfo::Sphere& ps = mesh.primitive_spheres[pi];
                    const Vec3 c = m.world.transform_point(ps.center);
                    const float r = ps.radius * m.scale;
                    if (opt.frustum_cull && sphere_outside_frustum(planes, c, r)) continue;
                    if (band.inside(c, r)) continue;
                    if (far_w > 0 && eye_depth(view, c) - r > far_w) continue;
                }
                ClipWalk w{u32(pi), 0, 0};
                const size_t base = size_t(mesh.index_offset) + p.first_index;
                const size_t nidx = (base < isz ? std::min<size_t>(p.index_count, isz - base) : 0) / 3 * 3;
                if (nidx && nv) {
                    const u32* ix = g->indices.data() + base;
                    u32 lo = ix[0], hi = ix[0];
                    for (size_t i = 1; i < nidx; ++i) lo = std::min(lo, ix[i]), hi = std::max(hi, ix[i]);
                    hi = u32(std::min<size_t>(hi, nv - 1));
                    if (lo <= hi && size_t(hi - lo) < nidx + 32) w.lo = lo, w.end = hi + 1;
                }
                walk.push_back(w);
            }
            size_t run_lo = 0, run_end = 0;
            for (const ClipWalk& w : walk) {
                if (w.end == 0) continue; // (vertex by vertex, as its triangles reach them)
                if (run_end && w.lo >= run_lo && w.lo <= run_end + 16) {
                    run_end = std::max<size_t>(run_end, w.end);
                    continue;
                }
                if (run_end) transform(run_lo, run_end);
                run_lo = w.lo, run_end = w.end;
            }
            if (run_end) transform(run_lo, run_end);
            for (const ClipWalk& w : walk) {
                const size_t pi = w.prim;
                const scene::Primitive& p = mesh.primitives[pi];
                const u32 tri_first = u32(tris.size());
                bool had_outside = false;
                const size_t base = size_t(mesh.index_offset) + p.first_index;
                const u32 clip_sz = u32(nv);
                for (u32 t = 0; t + 2 < p.index_count && base + t + 2 < g->indices.size(); t += 3) {
                    const u32* abc = &g->indices[base + t];
                    const u32 a0 = abc[0], a1 = abc[1], a2 = abc[2];
                    if (a0 >= clip_sz || a1 >= clip_sz || a2 >= clip_sz) continue;
                    if (!w.end) vertex(a0), vertex(a1), vertex(a2); // (else all done above)
                    const u8 o0 = outside[a0], o1 = outside[a1], o2 = outside[a2];
                    if (((o0 | o1 | o2) & 0x40) == 0) continue; // (all inside the guard band: drawn whole)
                    if ((o0 & o1 & o2 & 0x3F) != 0) {           // (all beyond one plane: not seen)
                        // Wholly past GT3's far plane, which the GPU's own far plane doesn't cut: the
                        // main draw drops it, so the primitive is listed (and so keeps its discard,
                        // View3D::encode's prim_no_clip). Nearer than GT3's near plane needs nothing:
                        // the GPU's (0.1 m) leaves a band of about 3 cm in front of the camera.
                        if ((o0 & o1 & o2 & 0x10) != 0) had_outside = true;
                        continue;
                    }
                    had_outside = true;
                    // Clipped in the order of their positions (clip_order), the same for every pass
                    // that lists this triangle; the stored order is a rotation of it (even) or not.
                    const float* const pos[3] = {g->vertices[first + abc[0]].pos, g->vertices[first + abc[1]].pos,
                                                 g->vertices[first + abc[2]].pos};
                    int order[3];
                    clip_order(pos, order);
                    const u32 s[3] = {abc[order[0]], abc[order[1]], abc[order[2]]};
                    const bool even = (abc[0] == s[0] && abc[1] == s[1]) || (abc[0] == s[1] && abc[1] == s[2]) ||
                                      (abc[0] == s[2] && abc[1] == s[0]);
                    const ClipPos v[3] = {{cx[s[0]], cy[s[0]], cw[s[0]]}, {cx[s[1]], cy[s[1]], cw[s[1]]},
                                          {cx[s[2]], cy[s[2]], cw[s[2]]}};
                    ClipCorner out[kMaxClipCorners];
                    const int n = guard_clip(v, near_w, far_w, out);
                    if (n < 3) continue;
                    const u32 at = u32(corners.size());
                    for (int i = 0; i < n; ++i) {
                        ClipVertex cv;
                        for (int k = 0; k < 3; ++k) cv.v[k] = g->vertices[first + s[k]], cv.b[k] = out[i].b[k];
                        corners.push_back(cv);
                    }
                    // GT3's strip, each piece wound as the stored triangle: the sign of the
                    // determinant of its corners' weights is the sign of its turn about the
                    // triangle's.
                    for (int i = 0; i + 2 < n; ++i) {
                        const float* a = out[i].b;
                        const float* b = out[i + 1].b;
                        const float* c = out[i + 2].b;
                        const float det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) +
                                          a[2] * (b[0] * c[1] - b[1] * c[0]);
                        if (det == 0) continue;
                        const u32 j = (det > 0) == even ? 1 : 2; // the second corner (else swapped)
                        tris.insert(tris.end(), {at + u32(i), at + u32(i) + j, at + u32(i) + 3 - j});
                    }
                }
                if (had_outside || tris.size() > tri_first)
                    clipped_[{&item, &mesh, pi}] = {tri_first, u32(tris.size()) - tri_first};
            }
        });
    }
    return tris.empty() || clip_.upload(ctx_.device(), cmd, corners.data(), u32(corners.size() * sizeof(ClipVertex)),
                                        tris.data(), u32(tris.size() * sizeof(u32)));
}

void View3D::encode_screen(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const ScreenBatch& b, u32 first_index,
                           bool frame, bool single) {
    const SDL_GPUViewport vp{0, 0, float(used_w_), float(used_h_), 0, 1};
    const SDL_Rect sc{0, 0, used_w_, used_h_};
    SDL_SetGPUViewport(pass, &vp);
    SDL_SetGPUScissor(pass, &sc);
    SDL_GPUBufferBinding vb{screen_.vb, 0}, ib{screen_.ib, 0};
    push_picture_uniforms(cmd);
    for (const ScreenBatch::Draw& d : b.draws) {
        PipelineKey key;
        key.blend = d.blend;
        key.cull = CullMode::None;
        key.depth_write = false;
        key.single = single;
        key.fx = frame && haze_low_valid_;
        key.hdr = hdr_active_;
        SDL_GPUGraphicsPipeline* p = get_pipeline(key);
        if (!p || d.count == 0) continue;
        SDL_BindGPUGraphicsPipeline(pass, p);
        SDL_BindGPUVertexBuffers(pass, 0, &vb, 1);
        SDL_BindGPUIndexBuffer(pass, &ib, SDL_GPU_INDEXELEMENTSIZE_32BIT);
        SDL_GPUTexture* tex = frame ? haze_src_ : d.texture && d.texture->gpu() ? d.texture->gpu() : ctx_.white_texture();
        const bool low = frame && haze_low_valid_;
        SDL_GPUTextureSamplerBinding sbs[3] = {{tex, ctx_.sampler(true, true, true)},
                                               {placeholder_cube(), ctx_.sampler(true, true)},
                                               {low ? haze_low_.tex : ctx_.white_texture(), ctx_.sampler(true, true, true)}};
        SDL_BindGPUFragmentSamplers(pass, 0, sbs, 3);
        FragmentUniforms fu{};
        fu.params[0] = -1; // no alpha test
        fu.params[1] = 1;  // unlit: texture x vertex colour
        if (hdr_active_ && !frame) {
            fu.picture[2] = 1.0f / std::max(1.0f, float(d.passes)); // (a lamp drawn in several passes keeps its size)
            fu.picture[3] = 3.0f; // the HDR target: lamp bulbs and the sun's disc brightened at their cores
        }
        for (float& t : fu.tint) t = 1;
        if (frame) {
            // The post mode: the picture's copy, its alpha ignored; GS ALPHA FIX 64 = 0.5.
            fu.params[3] = 5;
            fu.tint[3] = 0.5f;
            if (low) { // the field-sized copy displaced, plus this pixel's finer detail (model.frag)
                const float px = float(used_w_) / float(width_), py = float(used_h_) / float(height_);
                const float lx = float(haze_low_.w) / float(haze_low_.cap_w), ly = float(haze_low_.h) / float(haze_low_.cap_h);
                fu.view_row0[0] = px, fu.view_row0[1] = py, fu.view_row0[2] = lx, fu.view_row0[3] = ly;
                fu.view_row1[0] = lx / px, fu.view_row1[1] = ly / py;
                fu.flat_color[3] = 1;
            }
        }
        SDL_PushGPUFragmentUniformData(cmd, 0, &fu, sizeof(fu));
        for (int k = 0; k < d.passes; ++k) {
            SDL_DrawGPUIndexedPrimitives(pass, d.count, 1, first_index + d.first, 0, 0);
            ++stats_.draw_calls;
        }
    }
}

// --- Off-screen particles (DrawOptions::offscreen_particles) ---------------------------------------------------

int View3D::offscreen_division(const DrawOptions& o) {
    int d = o.offscreen_particles;
    if (d < 0) {
        static const int env = [] {
            const char* v = SDL_getenv("GT3R_OFFSCREEN_PARTICLES");
            return v ? std::atoi(v) : 0;
        }();
        d = env;
    }
    return d == 1 || d == 2 || d == 4 ? d : 0;
}

void View3D::release_osp() {
    for (SDL_GPUTexture** t : {&osp_color_, &osp_through_, &osp_depth_}) {
        if (*t) SDL_ReleaseGPUTexture(ctx_.device(), *t);
        *t = nullptr;
    }
    osp_w_ = osp_h_ = osp_div_ = 0;
}

bool View3D::ensure_osp(int div) {
    if (ctx_.gles() || width_ <= 0 || height_ <= 0) return false;
    const int w = std::max(1, (width_ + div - 1) / div), h = std::max(1, (height_ + div - 1) / div);
    if (osp_color_ && osp_w_ == w && osp_h_ == h) return true;
    release_osp();
    SDL_GPUDevice* dev = ctx_.device();
    SDL_GPUTextureCreateInfo ti{};
    ti.type = SDL_GPU_TEXTURETYPE_2D;
    ti.width = u32(w), ti.height = u32(h);
    ti.layer_count_or_depth = 1, ti.num_levels = 1;
    ti.sample_count = SDL_GPU_SAMPLECOUNT_1;
    ti.format = GpuContext::kColorFormat;
    ti.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
    osp_color_ = SDL_CreateGPUTexture(dev, &ti);
    osp_through_ = SDL_CreateGPUTexture(dev, &ti);
    ti.format = ctx_.depth_format();
    ti.usage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET;
    osp_depth_ = SDL_CreateGPUTexture(dev, &ti);
    if (!osp_color_ || !osp_through_ || !osp_depth_) {
        LOG_WARN("Off-screen particle targets %dx%d failed: %s", w, h, SDL_GetError());
        release_osp();
        return false;
    }
    osp_w_ = w, osp_h_ = h, osp_div_ = div;
    LOG_INFO("Off-screen particles: %dx%d (1/%d of %dx%d)", w, h, div, width_, height_);
    return true;
}

// Three one-sample passes at 1 / osp_div_ of the view: the scene's depth (the items before the late ones, each pass
// that writes depth), the late items' colour over black and their transmittance over white, both tested against
// that depth. The view then shows scene x transmittance + colour (encode_osp_composite): what drawing them back to
// front over it gives, for the alpha-blended and the additive draws alike.
bool View3D::encode_offscreen_particles(SDL_GPUCommandBuffer* cmd, const Mat4& view, const Mat4& proj, const Vec3& eye,
                                        const std::vector<DrawItem>& items, const DrawOptions& opt, bool cycle) {
    // Compute conservative screen-space scissor of visible late items (expanded for the 5x5 tent composite).
    float min_x = 2.0f, max_x = -2.0f, min_y = 2.0f, max_y = -2.0f;
    bool any_vis = false, full_rect = false;
    for (const DrawItem& item : items) {
        if (!item.late || !item.model || !item.model->valid() || item.cinema_class == 2 || item.spin_mask_shape) continue;
        const int lod = item_lod(item, opt);
        for_each_mesh(item, [&](size_t mi) {
            if (full_rect) return;
            const GpuModel::MeshInfo& mesh = item.model->meshes()[mi];
            if (lod >= 0 && mesh.lod != lod) return;
            const Placed m = place(item, mesh, eye);
            const Vec3 ec = view.transform_point(m.center);
            const float r = m.radius * 1.05f;
            if (ec.z - r > 0.0f) return; // wholly behind camera
            if (ec.z + r >= -0.05f) {
                any_vis = full_rect = true;
                return;
            }
            for (int sx : {-1, 1})
                for (int sy : {-1, 1})
                    for (int sz : {-1, 1}) {
                        const float x = ec.x + sx * r, y = ec.y + sy * r, z = ec.z + sz * r;
                        const float cw = proj.at(3, 0) * x + proj.at(3, 1) * y + proj.at(3, 2) * z + proj.at(3, 3);
                        if (cw <= 1e-4f) {
                            any_vis = full_rect = true;
                            return;
                        }
                        const float cx = (proj.at(0, 0) * x + proj.at(0, 1) * y + proj.at(0, 2) * z + proj.at(0, 3)) / cw;
                        const float cy = (proj.at(1, 0) * x + proj.at(1, 1) * y + proj.at(1, 2) * z + proj.at(1, 3)) / cw;
                        min_x = std::min(min_x, cx), max_x = std::max(max_x, cx);
                        min_y = std::min(min_y, cy), max_y = std::max(max_y, cy);
                        any_vis = true;
                    }
        });
        if (full_rect) break;
    }
    if (!any_vis) return false;
    if (full_rect) {
        osp_scissor_ = {0, 0, used_w_, used_h_};
    } else {
        const int pad = 5 * osp_div_ + 4;
        const int x0 = std::clamp(int(std::floor((min_x * 0.5f + 0.5f) * float(used_w_))) - pad, 0, used_w_);
        const int x1 = std::clamp(int(std::ceil((max_x * 0.5f + 0.5f) * float(used_w_))) + pad, 0, used_w_);
        const int y0 = std::clamp(int(std::floor((0.5f - max_y * 0.5f) * float(used_h_))) - pad, 0, used_h_);
        const int y1 = std::clamp(int(std::ceil((0.5f - min_y * 0.5f) * float(used_h_))) + pad, 0, used_h_);
        if (x1 <= x0 || y1 <= y0) return false;
        osp_scissor_ = {x0, y0, x1 - x0, y1 - y0};
    }
    const float lw = float(used_w_) / float(osp_div_), lh = float(used_h_) / float(osp_div_);
    const SDL_GPUViewport vp{0, 0, lw, lh, 0, 1};
    const int max_lw = std::min(osp_w_, int(std::ceil(lw)));
    const int max_lh = std::min(osp_h_, int(std::ceil(lh)));
    const int lx0 = std::clamp(osp_scissor_.x / osp_div_ - 4, 0, max_lw);
    const int ly0 = std::clamp(osp_scissor_.y / osp_div_ - 4, 0, max_lh);
    const int lx1 = std::clamp((osp_scissor_.x + osp_scissor_.w + osp_div_ - 1) / osp_div_ + 4, lx0, max_lw);
    const int ly1 = std::clamp((osp_scissor_.y + osp_scissor_.h + osp_div_ - 1) / osp_div_ + 4, ly0, max_lh);
    const SDL_Rect sc{lx0, ly0, lx1 - lx0, ly1 - ly0};
    if (sc.w <= 0 || sc.h <= 0) return false;
    const DrawStats kept = stats_;
    for (int k = 1; k <= 3; ++k) {
        SDL_GPUColorTargetInfo ct{};
        ct.texture = k == 3 ? osp_through_ : osp_color_;
        const float c = k == 3 ? 1.0f : 0.0f;
        ct.clear_color = {c, c, c, 1};
        ct.load_op = SDL_GPU_LOADOP_CLEAR;
        ct.store_op = SDL_GPU_STOREOP_STORE;
        SDL_GPUDepthStencilTargetInfo dt{};
        dt.texture = osp_depth_;
        dt.clear_depth = kFarDepth;
        dt.load_op = k == 1 ? SDL_GPU_LOADOP_CLEAR : SDL_GPU_LOADOP_LOAD;
        dt.store_op = k < 3 ? SDL_GPU_STOREOP_STORE : SDL_GPU_STOREOP_DONT_CARE;
        dt.stencil_load_op = SDL_GPU_LOADOP_DONT_CARE, dt.stencil_store_op = SDL_GPU_STOREOP_DONT_CARE;
        if (k == 1) ct.load_op = SDL_GPU_LOADOP_DONT_CARE, ct.store_op = SDL_GPU_STOREOP_DONT_CARE; // (no colour written)
        // Each target is wholly cleared (or, the colour of the depth pass, unused) before it is drawn into, so each
        // frame takes a fresh one, as the view's other targets do: the colour in the depth pass (the colour pass then
        // draws into that one), the transmittance in its own pass, the depth in the depth pass.
        ct.cycle = cycle && k != 2;
        dt.cycle = cycle && k == 1;
        SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &ct, 1, &dt);
        if (!pass) return false;
        SDL_SetGPUViewport(pass, &vp);
        SDL_SetGPUScissor(pass, &sc);
        osp_pass_ = k;
        encode(cmd, pass, view, proj, eye, items, opt, k == 1 ? Items::Early : Items::Late);
        osp_pass_ = 0;
        SDL_EndGPURenderPass(pass);
    }
    stats_ = kept;
    return true;
}

// The off-screen particles over the view (in its pass, where the late items go): the view times their
// transmittance, then their colour added, each stretched from 1 / osp_div_ of the size. Where an object cuts them, a
// step of a fifth or more per texel in their opacity or brightness (model.frag's dof_sample: 4 bilinear taps a texel out
// diagonally, a smoothed Sobel filter; their own borders fade more gently), a tent of 5 x 5 taps a texel apart (1, 2/3,
// 1/3) blurs the blocks of the smaller depth's test into each other; bilinear elsewhere.
void View3D::encode_osp_composite(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass) {
    const float W = float(osp_w_), H = float(osp_h_);
    const float lw = float(used_w_) / float(osp_div_), lh = float(used_h_) / float(osp_div_);
    Resample r = Resample::corner(lw, lh, W, H);
    r.guide = osp_through_, r.edges = 0.2f;
    r.taps[0] = r.taps[1] = 5;
    r.step[0] = 1.0f / W, r.step[1] = 1.0f / H;
    r.sigma[0] = r.sigma[1] = -3.0f;
    if (osp_scissor_.w > 0 && osp_scissor_.h > 0) SDL_SetGPUScissor(pass, &osp_scissor_);
    r.multiply = true;
    encode_resample(cmd, pass, osp_through_, r, 1.0f, 1.0f, false);
    r.multiply = false, r.additive = true;
    encode_resample(cmd, pass, osp_color_, r, 1.0f, 1.0f, false);
    const SDL_Rect full_sc{0, 0, used_w_, used_h_};
    SDL_SetGPUScissor(pass, &full_sc);
}

void View3D::encode_after_scene(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const Mat4& view, const Mat4& proj,
                                const Vec3& eye, const std::vector<DrawItem>& items, const DrawOptions& o,
                                const ScreenUpload& up) {
    const SDL_GPUViewport vp{0, 0, float(used_w_), float(used_h_), 0, 1};
    const SDL_Rect sc{0, 0, used_w_, used_h_};
    SDL_SetGPUViewport(pass, &vp);
    SDL_SetGPUScissor(pass, &sc);
    // The late items (the tyre smoke), with the scene's depth; their counts add to the scene's.
    const DrawStats early = stats_;
    // Drawn off screen before the scene (encode_offscreen_particles), then the passes the off-screen ones leave out,
    // straight into the view (osp_rest_).
    if (osp_ready_) encode_osp_composite(cmd, pass), osp_rest_ = true;
    encode(cmd, pass, view, proj, eye, items, o, Items::Late);
    osp_rest_ = false;
    stats_.meshes_drawn += early.meshes_drawn, stats_.meshes_culled += early.meshes_culled;
    stats_.draw_calls += early.draw_calls, stats_.triangles += early.triangles;
    if (up.ok && o.overlay && !o.overlay->empty()) encode_screen(cmd, pass, *o.overlay, up.overlay, false);
}

// A quad over the viewport: clip-space corners (an identity transform), texture rows from the
// top (SDL_GPU), v_uv 0..1 across.
bool View3D::ensure_quad() {
    if (quad_vb_ && quad_ib_) return true;
    scene::Vertex v[4] = {};
    const float xy[4][2] = {{-1, 1}, {1, 1}, {-1, -1}, {1, -1}}, uv[4][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
    for (int i = 0; i < 4; ++i) {
        v[i].pos[0] = xy[i][0], v[i].pos[1] = xy[i][1], v[i].pos[2] = 0;
        v[i].normal[2] = 1;
        v[i].uv[0] = uv[i][0], v[i].uv[1] = uv[i][1];
    }
    const u32 idx[6] = {0, 2, 1, 1, 2, 3};
    Uploader up(ctx_.device());
    if (!quad_vb_) quad_vb_ = up.buffer(SDL_GPU_BUFFERUSAGE_VERTEX, v, sizeof(v));
    if (!quad_ib_) quad_ib_ = up.buffer(SDL_GPU_BUFFERUSAGE_INDEX, idx, sizeof(idx));
    up.submit();
    return quad_vb_ && quad_ib_;
}

void View3D::release_dof_levels() {
    for (DofLevel* set : {dof_level_, dof_tmp_, &haze_low_, &glow_})
        for (int k = 0; k < (set == dof_level_ ? 5 : set == dof_tmp_ ? 2 : 1); ++k) {
            if (set[k].tex) SDL_ReleaseGPUTexture(ctx_.device(), set[k].tex);
            set[k] = {};
        }
}

// A w x h picture in the corner of `l`'s texture (created on first use; again only when a larger
// picture needs more).
bool View3D::ensure_dof_texture(DofLevel& l, int w, int h) {
    w = std::max(w, 1), h = std::max(h, 1);
    if (!l.tex || l.cap_w < w || l.cap_h < h) {
        if (l.tex) SDL_ReleaseGPUTexture(ctx_.device(), l.tex);
        const int cw = std::max(w, l.cap_w), ch = std::max(h, l.cap_h);
        SDL_GPUTextureCreateInfo ti{};
        ti.type = SDL_GPU_TEXTURETYPE_2D;
        ti.width = u32(cw), ti.height = u32(ch);
        ti.layer_count_or_depth = 1;
        ti.num_levels = 1;
        ti.format = GpuContext::kColorFormat;
        ti.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
        ti.sample_count = SDL_GPU_SAMPLECOUNT_1;
        l.tex = SDL_CreateGPUTexture(ctx_.device(), &ti);
        l.cap_w = cw, l.cap_h = ch;
        if (!l.tex) {
            LOG_WARN("Depth of field target %dx%d: %s", cw, ch, SDL_GetError());
            release_dof_levels();
            return false;
        }
    }
    l.w = w, l.h = h;
    return true;
}

// The downsampled pictures for a pw x ph picture `aspect` times as wide as high. Up to the frame's
// 448 lines GT3's pyramid at its sizes; taller pictures get each level at their own resolution:
// `dx` x `dy` pixels a texel, as many as keep its blur (dof_level_blur) over 1.2 texels, and the
// two intermediate pictures of its blur.
bool View3D::ensure_dof_levels(float aspect, int pw, int ph, bool pyramid) {
    const bool frame = ph <= 448 || pyramid;
    const float px[2] = {float(pw) / (480.0f * aspect), float(ph) / 448.0f}; // picture pixels a frame pixel
    int tmp_w = 1, tmp_h = 1;
    for (int k = 0; k < 5; ++k) {
        DofLevel& l = dof_level_[k];
        std::array<int, 2> size = dof_level_size(k, aspect);
        l.dx = l.dy = 1;
        if (!frame) {
            const DofBlur b = dof_level_blur(k);
            int d[2] = {1, 1};
            for (int a = 0; a < 2; ++a)
                while (d[a] * 2 <= 16 && float(d[a] * 2) * 1.2f <= b.sigma[a] * px[a]) d[a] *= 2;
            l.dx = d[0], l.dy = d[1];
            size = {(pw + d[0] - 1) / d[0], (ph + d[1] - 1) / d[1]};
            tmp_w = std::max(tmp_w, size[0]), tmp_h = std::max(tmp_h, size[1]);
        }
        if (!ensure_dof_texture(l, size[0], size[1])) return false;
    }
    if (!frame)
        for (DofLevel& t : dof_tmp_)
            if (!ensure_dof_texture(t, tmp_w, tmp_h)) return false;
    return true;
}

void View3D::encode_resample(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, SDL_GPUTexture* src,
                             const Resample& r, float alpha, float depth, bool single, SDL_GPUTexture* mask, bool accum,
                             bool hdr) {
    PipelineKey key;
    key.accum = accum;
    key.hdr = hdr;
    key.blend = r.additive ? BlendMode::Additive : alpha >= 1.0f && !mask ? BlendMode::Opaque : BlendMode::Alpha;
    if (r.multiply) key.blend = BlendMode::Opaque, key.offscreen = 4;
    key.cull = CullMode::None;
    key.depth_write = false;
    key.single = single;
    key.resample = true;
    SDL_GPUGraphicsPipeline* p = get_pipeline(key);
    if (!p) return;
    SDL_BindGPUGraphicsPipeline(pass, p);
    SDL_GPUBufferBinding vb{quad_vb_, 0}, ib{quad_ib_, 0};
    SDL_BindGPUVertexBuffers(pass, 0, &vb, 1);
    SDL_BindGPUIndexBuffer(pass, &ib, SDL_GPU_INDEXELEMENTSIZE_32BIT);
    push_picture_uniforms(cmd, translate({0, 0, depth}));
    SDL_GPUTextureSamplerBinding sbs[3] = {{src, ctx_.sampler(true, true, true)},
                                           {placeholder_cube(), ctx_.sampler(true, true)},
                                           {mask ? mask : r.guide ? r.guide : ctx_.white_texture(), ctx_.sampler(true, true, true)}};
    SDL_BindGPUFragmentSamplers(pass, 0, sbs, 3);
    FragmentUniforms fu{};
    fu.params[0] = -1, fu.params[1] = 1, fu.params[2] = float(r.transfer), fu.params[3] = 6;
    if (r.edges > 0 && !mask) fu.picture[3] = 1, fu.picture[1] = r.edges; // (model.frag's dof_sample)
    fu.flat_color[2] = mask ? 1.0f : 0.0f;
    fu.flat_color[3] = r.threshold;
    fu.tint[0] = r.gain[0], fu.tint[1] = r.gain[1], fu.tint[2] = r.gain[2], fu.tint[3] = alpha;
    fu.view_row0[0] = r.scale[0], fu.view_row0[1] = r.scale[1];
    fu.view_row0[2] = r.offset[0], fu.view_row0[3] = r.offset[1];
    std::copy(r.clamp, r.clamp + 4, fu.view_row1);
    fu.grade[0] = r.taps[0], fu.grade[1] = r.taps[1], fu.grade[2] = r.step[0], fu.grade[3] = r.step[1];
    fu.flat_color[0] = r.sigma[0], fu.flat_color[1] = r.sigma[1];
    SDL_PushGPUFragmentUniformData(cmd, 0, &fu, sizeof(fu));
    SDL_DrawGPUIndexedPrimitives(pass, 6, 1, 0, 0, 0);
    ++stats_.draw_calls;
}

// A modelled rim's turned copies (DrawItem::spin_turn) leave each pixel the mean of the copies its
// samples hold, a different set from its neighbours' over a 2 x 2 or 4 x 4 cell pattern. Over each
// rim's place on screen the picture is then filtered by a kernel that weighs every cell alike
// (spin_copy_period's taps, from a copy of the picture): the mean of all the copies, at the weight
// of how far apart a pixel's own copies lie at the rim's edge (1 from a pixel on), so a rim hardly
// turning keeps its sharpness. The heat haze's copy of the picture is free by then and is reused.
// With the rims' mask (`masked`, encode_spin_mask: their shapes, DrawItem::spin_mask_shape) the filter
// reads and changes only the pixels of the rims' faces, at their coverage; without it, the whole
// rectangle (the body too).
void View3D::spin_resolve(SDL_GPUCommandBuffer* cmd, SDL_GPUTexture* picture, int pw, int ph, bool cycle,
                          bool masked) {
    const int samples = ctx_.gles() ? 1 : ctx_.msaa(); // (the OpenGL ES variant has no sample masks)
    auto weight_of = [&](const SpinRect& s) { return s.period < 2 ? 0.0f : std::min(s.spread_px / float(samples), 1.0f); };
    SDL_GPUTexture* copy_tex = hdr_active_ ? hdr_tmp_ : haze_src_;
    if ((!hdr_active_ && !ensure_post(&haze_src_)) || !copy_tex || !ensure_quad()) return;
    copy_picture(cmd, picture, copy_tex, pw, ph, cycle);
    SDL_GPUColorTargetInfo t{};
    t.texture = picture;
    t.load_op = SDL_GPU_LOADOP_LOAD;
    t.store_op = SDL_GPU_STOREOP_STORE;
    SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &t, 1, nullptr);
    if (!pass) return;
    const SDL_GPUViewport vp{0, 0, float(pw), float(ph), 0, 1};
    SDL_SetGPUViewport(pass, &vp);
    const float W = float(width_), H = float(height_);
    Resample r = Resample::corner(float(pw), float(ph), W, H);
    r.step[0] = 1.0f / W, r.step[1] = 1.0f / H;
    for (const SpinRect& s : spin_rects_) {
        const float weight = weight_of(s);
        r.taps[0] = r.taps[1] = float(s.period);
        const int x0 = std::clamp(int(std::floor((s.x0 * 0.5f + 0.5f) * float(pw))), 0, pw);
        const int x1 = std::clamp(int(std::ceil((s.x1 * 0.5f + 0.5f) * float(pw))), 0, pw);
        const int y0 = std::clamp(int(std::floor((0.5f - s.y1 * 0.5f) * float(ph))), 0, ph);
        const int y1 = std::clamp(int(std::ceil((0.5f - s.y0 * 0.5f) * float(ph))), 0, ph);
        if (weight < 0.02f || x1 <= x0 || y1 <= y0) continue;
        const SDL_Rect sc{x0, y0, x1 - x0, y1 - y0};
        SDL_SetGPUScissor(pass, &sc);
        encode_resample(cmd, pass, copy_tex, r, weight, 0.0f, true, masked ? spin_mask_ : nullptr, false, hdr_active_);
    }
    SDL_EndGPURenderPass(pass);
}

bool View3D::spin_mask_wanted(const std::vector<DrawItem>& items) const {
    return ctx_.spin_copies() && std::any_of(items.begin(), items.end(), [](const DrawItem& i) {
               return i.spin_mask_shape && !i.late;
           });
}

bool View3D::spin_filter_wanted() const {
    const int samples = ctx_.gles() ? 1 : ctx_.msaa();
    return std::any_of(spin_rects_.begin(), spin_rects_.end(), [&](const SpinRect& s) {
        return s.period >= 2 && std::min(s.spread_px / float(samples), 1.0f) >= 0.02f;
    });
}

bool View3D::encode_spin_mask(SDL_GPUCommandBuffer* cmd, const Mat4& view, const Mat4& proj, const Vec3& eye,
                              const std::vector<DrawItem>& items, const DrawOptions& o, int pw, int ph) {
    if (!ensure_post(&spin_mask_)) return false;
    SDL_GPUColorTargetInfo ct{};
    ct.clear_color = {1, 1, 1, 1};
    ct.load_op = SDL_GPU_LOADOP_CLEAR;
    if (msaa_) { // (free again: the scene's samples were resolved)
        ct.texture = msaa_;
        ct.store_op = SDL_GPU_STOREOP_RESOLVE;
        ct.resolve_texture = spin_mask_;
    } else {
        ct.texture = spin_mask_;
        ct.store_op = SDL_GPU_STOREOP_STORE;
    }
    SDL_GPUDepthStencilTargetInfo dt{};
    dt.texture = depth_;
    dt.load_op = SDL_GPU_LOADOP_LOAD;
    dt.store_op = mod_depth_.texture == depth_ ? SDL_GPU_STOREOP_STORE : SDL_GPU_STOREOP_DONT_CARE;
    dt.stencil_load_op = ctx_.stencil() ? dt.load_op : SDL_GPU_LOADOP_DONT_CARE; // (the frame alpha's full bit: PipelineKey::stencil)
    dt.stencil_store_op = ctx_.stencil() ? dt.store_op : SDL_GPU_STOREOP_DONT_CARE;
    SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &ct, 1, &dt);
    if (ctx_.stencil()) SDL_SetGPUStencilReference(pass, 1);
    if (!pass) return false;
    const SDL_GPUViewport vp{0, 0, float(pw), float(ph), 0, 1};
    const SDL_Rect sc{0, 0, pw, ph};
    SDL_SetGPUViewport(pass, &vp);
    SDL_SetGPUScissor(pass, &sc);
    const bool prev_hdr = hdr_active_;
    hdr_active_ = false;
    const DrawStats kept = stats_; // (the frame's counters stay the scene's)
    encode(cmd, pass, view, proj, eye, items, o, Items::SpinMask);
    stats_ = kept;
    hdr_active_ = prev_hdr;
    SDL_EndGPURenderPass(pass);
    return true;
}

// presentation §G17. The GS samples a pixel at its corner, the bilinear filter at the
// coordinate - 0.5: GT3's coordinates (+0.5 +0.5 in the pyramid, -0.5 +0.5 in the layers) make
// each level the mean of 2 x 2 texels of the one before, or of 2 x 1 / 1 x 2 where an axis keeps
// its size (a texel and the next one: that picture moves half a texel right / down), and show
// each pixel its level half a frame pixel up and left of its centre (the blurred picture moves
// half a pixel right and down). Ours keeps those offsets; its texel centres sit at +0.5.
void View3D::encode_dof(SDL_GPUCommandBuffer* cmd, const DrawOptions& o, const Mat4& proj, float aspect,
                        SDL_GPUTexture* out, bool cycle) {
    const int pw = used_w_, ph = used_h_;
    const float W = float(width_), H = float(height_);
    // The picture's texels in scene_ (the target's corner), clamped half a texel in.
    const Resample pic = Resample::corner(float(pw), float(ph), W, H);
    auto pass_into = [&](const DofLevel& l) { return begin_picture_pass(cmd, l.tex, l.w, l.h, cycle); };
    auto texels = [&](const DofLevel& l) { // a picture's texels in its texture, clamped half a texel in
        return Resample::corner(float(l.w), float(l.h), float(l.cap_w), float(l.cap_h));
    };
    // Mean of the picture's texels under each of `l`'s texels (bilinear taps 2 texels apart: exact
    // for an even number of texels).
    auto downsample = [&](const DofLevel& l, float fx, float fy) {
        SDL_GPURenderPass* pass = pass_into(l);
        Resample r = pic;
        r.scale[0] = float(l.w) * fx / W, r.scale[1] = float(l.h) * fy / H;
        r.taps[0] = std::clamp(std::ceil(fx * 0.5f), 1.0f, 8.0f);
        r.taps[1] = std::clamp(std::ceil(fy * 0.5f), 1.0f, 8.0f);
        r.step[0] = fx / r.taps[0] / W, r.step[1] = fy / r.taps[1] / H;
        encode_resample(cmd, pass, scene_, r, 1.0f, 0.0f, true);
        SDL_EndGPURenderPass(pass);
    };
    const bool frame = ph <= 448 || o.dof.pyramid;
    const float frame_w = 480.0f * aspect; // the frame's pixels across (its 448 lines at their spacing)
    if (frame) {
        // Level 0: GT3's 2 x 2 mean of its 640 x 448 frame; levels 1-4 from the one before: a
        // halved axis samples between two texels (their mean), a kept one half a texel on (a
        // texel and the next).
        downsample(dof_level_[0], float(pw) / float(dof_level_[0].w), float(ph) / float(dof_level_[0].h));
        for (int k = 1; k < 5; ++k) {
            const DofLevel &src = dof_level_[k - 1], &dst = dof_level_[k];
            SDL_GPURenderPass* pass = pass_into(dst);
            Resample r = texels(src);
            if (dst.w == src.w) r.offset[0] = 0.5f / float(src.cap_w);
            if (dst.h == src.h) r.offset[1] = 0.5f / float(src.cap_h);
            encode_resample(cmd, pass, src.tex, r, 1.0f, 0.0f, true);
            SDL_EndGPURenderPass(pass);
        }
    } else {
        // A taller picture: each level at its own resolution (dx x dy pixels a texel: their mean),
        // then a Gaussian across and down that brings the spread to the original level's
        // (dof_level_blur, in this picture's pixels; the layers' bilinear filter adds its share).
        const float px[2] = {float(pw) / frame_w, float(ph) / 448.0f};
        for (int k = 0; k < 5; ++k) {
            DofLevel& l = dof_level_[k];
            const DofBlur b = dof_level_blur(k);
            const int d[2] = {l.dx, l.dy};
            float sigma[2];
            for (int a = 0; a < 2; ++a) {
                const float s = b.sigma[a] * px[a], dd = float(d[a]);
                const float rest = s * s - (dd * dd - 1.0f) / 12.0f - dd * dd / 6.0f;
                sigma[a] = std::sqrt(std::max(rest, 0.0625f)) / dd;
            }
            DofLevel &t0 = dof_tmp_[0], &t1 = dof_tmp_[1];
            t0.w = t1.w = l.w, t0.h = t1.h = l.h;
            downsample(t0, float(d[0]), float(d[1]));
            for (int a = 0; a < 2; ++a) {
                const DofLevel& src = a == 0 ? t0 : t1;
                SDL_GPURenderPass* pass = pass_into(a == 0 ? t1 : l);
                Resample r = texels(src);
                const float n = std::min(2.0f * std::ceil(2.5f * sigma[a]) + 1.0f, 15.0f);
                r.taps[a] = n, r.sigma[a] = sigma[a];
                r.step[a] = 1.0f / float(a == 0 ? src.cap_w : src.cap_h);
                encode_resample(cmd, pass, src.tex, r, 1.0f, 0.0f, true);
                SDL_EndGPURenderPass(pass);
            }
        }
    }
    // The layers, each tested (GEQUAL on the reversed depth) at its distance against the scene's
    // depth: the multisampled one with MSAA, so the layers' edges are smooth. The picture and the
    // depth stay for the passes after it (the haze, the smoke, the glare: View3D::draw).
    SDL_GPUColorTargetInfo ct{};
    ct.clear_color = {0, 0, 0, 1};
    ct.load_op = SDL_GPU_LOADOP_CLEAR;
    ct.cycle = cycle;
    if (msaa_) {
        ct.texture = msaa_;
        ct.store_op = SDL_GPU_STOREOP_RESOLVE_AND_STORE;
        ct.resolve_texture = out;
        ct.cycle_resolve_texture = cycle;
    } else {
        ct.texture = out;
        ct.store_op = SDL_GPU_STOREOP_STORE;
    }
    SDL_GPUDepthStencilTargetInfo dt{};
    dt.texture = depth_;
    dt.load_op = SDL_GPU_LOADOP_LOAD;
    dt.store_op = SDL_GPU_STOREOP_STORE;
    dt.stencil_load_op = ctx_.stencil() ? dt.load_op : SDL_GPU_LOADOP_DONT_CARE; // (the frame alpha's full bit: PipelineKey::stencil)
    dt.stencil_store_op = ctx_.stencil() ? dt.store_op : SDL_GPU_STOREOP_DONT_CARE;
    SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &ct, 1, &dt);
    if (ctx_.stencil()) SDL_SetGPUStencilReference(pass, 1);
    const SDL_GPUViewport vp{0, 0, float(pw), float(ph), 0, 1};
    const SDL_Rect sc{0, 0, pw, ph};
    SDL_SetGPUViewport(pass, &vp);
    SDL_SetGPUScissor(pass, &sc);
    // A distance as this projection's depth (column vectors: clip z = m22 z + m23, w = -z); the
    // near plane's is 1.
    const float m22 = proj.at(2, 2), m23 = proj.at(2, 3);
    const float near = m23 / std::max(1.0f + m22, 1e-6f);
    auto depth_at = [&](float dist) { return dist <= 0 ? 1.0f : std::clamp((m23 - m22 * dist) / dist, 0.0f, 1.0f); };
    for (const DofLayer& layer : dof_layers(o.dof, proj.at(1, 1), near)) {
        if (layer.level < 0) {
            encode_resample(cmd, pass, scene_, pic, 1.0f, depth_at(layer.distance), false);
            continue;
        }
        const DofLevel& l = dof_level_[layer.level];
        Resample r = texels(l);
        if (frame) { // half a frame pixel up and left (the pyramid made the rest of the shift)
            r.offset[0] = -0.5f / frame_w * r.scale[0], r.offset[1] = -0.5f / 448.0f * r.scale[1];
        } else { // the level's texels over the picture's pixels, the original level's whole shift
            const DofBlur b = dof_level_blur(layer.level);
            r.scale[0] = float(pw) / float(l.dx * l.cap_w), r.scale[1] = float(ph) / float(l.dy * l.cap_h);
            r.offset[0] = -b.shift[0] / frame_w * r.scale[0], r.offset[1] = -b.shift[1] / 448.0f * r.scale[1];
        }
        encode_resample(cmd, pass, l.tex, r, layer.alpha, depth_at(layer.distance), false);
    }
    SDL_EndGPURenderPass(pass);
}

// The targets of a pass over `o` into `target`: the color (resolved into `target` from o.msaa, if any) cleared to
// opt.clear, the depth to the far plane, both cycled (the previous frame's commands may still sample them).
void View3D::offscreen_targets(const Offscreen& o, SDL_GPUTexture* target, const DrawOptions& opt, SDL_GPUColorTargetInfo& ct,
                               SDL_GPUDepthStencilTargetInfo& dt) const {
    ct.clear_color = {opt.clear[0], opt.clear[1], opt.clear[2], opt.clear[3]};
    ct.load_op = SDL_GPU_LOADOP_CLEAR;
    if (o.msaa) {
        ct.texture = o.msaa;
        ct.store_op = SDL_GPU_STOREOP_RESOLVE;
        ct.resolve_texture = target;
        ct.cycle = true;
        ct.cycle_resolve_texture = true;
    } else {
        ct.texture = target;
        ct.store_op = SDL_GPU_STOREOP_STORE;
        ct.cycle = true;
    }
    dt.texture = o.depth;
    dt.clear_depth = kFarDepth;
    dt.load_op = SDL_GPU_LOADOP_CLEAR;
    dt.store_op = SDL_GPU_STOREOP_DONT_CARE;
    dt.stencil_load_op = ctx_.stencil() ? dt.load_op : SDL_GPU_LOADOP_DONT_CARE; // (the frame alpha's full bit: PipelineKey::stencil)
    dt.stencil_store_op = ctx_.stencil() ? dt.store_op : SDL_GPU_STOREOP_DONT_CARE;
    dt.cycle = true;
}

bool View3D::draw_to(SDL_GPUTexture* target, int w, int h, const Mat4& view, const Mat4& proj, const Vec3& eye,
                     const std::vector<DrawItem>& items, const DrawOptions& opt,
                     SDL_GPUCommandBuffer* batch_cmd, bool one_sample) {
    if (!target || w <= 0 || h <= 0) return false;
    SDL_GPUDevice* dev = ctx_.device();
    Offscreen& o = direct_;
    const int want_samples = one_sample ? 1 : ctx_.msaa();
    const SDL_GPUSampleCount sc = one_sample ? SDL_GPU_SAMPLECOUNT_1 : ctx_.sample_count();
    if (!o.depth || o.w != w || o.h != h || o.samples != want_samples) {
        for (SDL_GPUTexture** t : {&o.msaa, &o.depth}) {
            if (*t) SDL_ReleaseGPUTexture(dev, *t);
            *t = nullptr;
        }
        SDL_GPUTextureCreateInfo ti{};
        ti.type = SDL_GPU_TEXTURETYPE_2D;
        ti.width = u32(w), ti.height = u32(h);
        ti.layer_count_or_depth = 1;
        ti.num_levels = 1;
        ti.sample_count = sc;
        if (sc != SDL_GPU_SAMPLECOUNT_1) {
            ti.format = GpuContext::kColorFormat;
            ti.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET;
            o.msaa = SDL_CreateGPUTexture(dev, &ti);
        }
        ti.format = ctx_.depth_format();
        ti.usage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET;
        o.depth = SDL_CreateGPUTexture(dev, &ti);
        o.w = w, o.h = h, o.samples = want_samples;
        if (!o.depth || (sc != SDL_GPU_SAMPLECOUNT_1 && !o.msaa)) {
            LOG_WARN("3D target %dx%d: %s", w, h, SDL_GetError());
            return false;
        }
    }
    if (has_depth_reset(items)) ensure_quad();
    SDL_GPUCommandBuffer* cmd = batch_cmd ? batch_cmd : SDL_AcquireGPUCommandBuffer(dev);
    if (!cmd) return false;
    SDL_GPUColorTargetInfo ct{};
    SDL_GPUDepthStencilTargetInfo dt{};
    offscreen_targets(o, target, opt, ct, dt);
    SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &ct, 1, &dt);
    const SDL_GPUViewport vp{0, 0, float(w), float(h), 0, 1};
    const SDL_Rect sc_rect{0, 0, w, h};
    SDL_SetGPUViewport(pass, &vp);
    SDL_SetGPUScissor(pass, &sc_rect);
    if (ctx_.stencil()) SDL_SetGPUStencilReference(pass, 1);
    frame_alpha_written_ = false;
    one_sample_pass_ = one_sample && ctx_.sample_count() != SDL_GPU_SAMPLECOUNT_1;
    encode(cmd, pass, view, proj, eye, items, opt, Items::Early);
    const DrawStats early = stats_;
    encode(cmd, pass, view, proj, eye, items, opt, Items::Late);
    one_sample_pass_ = false;
    stats_.meshes_drawn += early.meshes_drawn, stats_.meshes_culled += early.meshes_culled;
    stats_.draw_calls += early.draw_calls, stats_.triangles += early.triangles;
    SDL_EndGPURenderPass(pass);
    if (!batch_cmd) ctx_.note_submit(); // (render/gpu_context.h: the frame's GPU time)
    return batch_cmd ? true : SDL_SubmitGPUCommandBuffer(cmd);
}

bool View3D::blur_to(SDL_GPUTexture* src, int sw, int sh, SDL_GPUTexture* tmp, SDL_GPUTexture* dst, int dw, int dh,
                     int taps, float sigma, SDL_GPUCommandBuffer* batch_cmd) {
    if (!src || !tmp || !dst || sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0 || !ensure_quad()) return false;
    SDL_GPUCommandBuffer* cmd = batch_cmd ? batch_cmd : SDL_AcquireGPUCommandBuffer(ctx_.device());
    if (!cmd) return false;
    const float n = float(std::clamp(taps, 1, 15));
    SDL_GPUTexture* h_src = src;
    // When downsampling (e.g. 1080p/4K or 640x480 -> 320x224), run a bilinear box downsample into `dst` first
    // so every source pixel is covered without skipping rows/columns before the separable blur passes.
    if (sw != dw || sh != dh) {
        const int nx = std::clamp(int(std::ceil(float(sw) / float(dw) * 0.5f)), 1, 8);
        const int ny = std::clamp(int(std::ceil(float(sh) / float(dh) * 0.5f)), 1, 8);
        SDL_GPURenderPass* gp = begin_picture_pass(cmd, dst, dw, dh, true);
        Resample r = Resample::corner(float(sw), float(sh), float(sw), float(sh));
        r.taps[0] = float(nx), r.taps[1] = float(ny);
        r.step[0] = 1.0f / float(dw * nx), r.step[1] = 1.0f / float(dh * ny);
        encode_resample(cmd, gp, src, r, 1.0f, 0.0f, true);
        SDL_EndGPURenderPass(gp);
        h_src = dst;
    }
    const float fw = float(dw), fh = float(dh);
    for (int pass_idx = 0; pass_idx < 2; ++pass_idx) {
        SDL_GPUTexture* from = pass_idx == 0 ? h_src : tmp;
        SDL_GPUTexture* to = pass_idx == 0 ? tmp : dst;
        SDL_GPURenderPass* gp = begin_picture_pass(cmd, to, dw, dh, true);
        Resample r = Resample::corner(fw, fh, fw, fh);
        r.taps[pass_idx] = n;
        r.step[pass_idx] = pass_idx == 0 ? 1.0f / fw : 1.0f / fh;
        r.sigma[pass_idx] = sigma;
        encode_resample(cmd, gp, from, r, 1.0f, 0.0f, true);
        SDL_EndGPURenderPass(gp);
    }
    if (!batch_cmd) ctx_.note_submit(); // (render/gpu_context.h: the frame's GPU time)
    return batch_cmd ? true : SDL_SubmitGPUCommandBuffer(cmd);
}

void View3D::capture_from_env() {
    const char* e = SDL_getenv("GT3R_CAPTURE3D");
    if (!e || capture_.count > 0) return;
    std::string s = e;
    size_t a = s.find(','), b = a == std::string::npos ? a : s.find(',', a + 1);
    if (b == std::string::npos) return;
    capture_.first = std::atoi(s.substr(0, a).c_str());
    capture_.count = std::max(0, std::atoi(s.substr(a + 1, b - a - 1).c_str()));
    capture_.path = s.substr(b + 1);
}

void View3D::capture_frame(SDL_GPUCommandBuffer* cmd) {
    int k = capture_.frame++ - capture_.first;
    if (k < 0 || k >= capture_.count) return;
    if (k == 0) capture_.w = used_w_, capture_.h = used_h_;
    if (used_w_ != capture_.w || used_h_ != capture_.h) return; // one size per capture
    SDL_GPUTextureCreateInfo ti{};
    ti.type = SDL_GPU_TEXTURETYPE_2D;
    ti.format = GpuContext::kColorFormat;
    ti.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
    ti.width = u32(used_w_);
    ti.height = u32(used_h_);
    ti.layer_count_or_depth = 1;
    ti.num_levels = 1;
    SDL_GPUTexture* t = SDL_CreateGPUTexture(ctx_.device(), &ti);
    capture_.frames.push_back(t);
    if (t) copy_picture(cmd, shown_, t, used_w_, used_h_, false);
}

bool View3D::read_picture(std::vector<u32>& rgba, int& w, int& h) {
    if (!color_ || used_w_ <= 0 || used_h_ <= 0) return false;
    SDL_GPUDevice* dev = ctx_.device();
    const u32 pw = u32(used_w_), ph = u32(used_h_);
    SDL_GPUTransferBufferCreateInfo bi{};
    bi.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
    bi.size = pw * ph * 4;
    SDL_GPUTransferBuffer* tb = SDL_CreateGPUTransferBuffer(dev, &bi);
    if (!tb) return false;
    bool ok = false;
    if (SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(dev)) {
        SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
        SDL_GPUTextureRegion src{};
        src.texture = shown_ ? shown_ : color_; // (the picture's corner of the target)
        src.w = pw, src.h = ph, src.d = 1;
        SDL_GPUTextureTransferInfo dst{};
        dst.transfer_buffer = tb;
        SDL_DownloadFromGPUTexture(cp, &src, &dst);
        SDL_EndGPUCopyPass(cp);
        if (SDL_GPUFence* f = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd)) {
            SDL_WaitForGPUFences(dev, true, &f, 1);
            SDL_ReleaseGPUFence(dev, f);
            if (void* p = SDL_MapGPUTransferBuffer(dev, tb, false)) {
                rgba.resize(size_t(pw) * ph);
                std::memcpy(rgba.data(), p, rgba.size() * 4);
                SDL_UnmapGPUTransferBuffer(dev, tb);
                for (u32& c : rgba) {
                    if (color_ungraded_) {
                        const auto g = post_grade_pixel(color_grade_, u8(c & 0xFFu), u8((c >> 8) & 0xFFu), u8((c >> 16) & 0xFFu));
                        c = u32(g[0]) | (u32(g[1]) << 8) | (u32(g[2]) << 16) | 0xFF000000u;
                    } else {
                        c |= 0xFF000000u; // texel alpha is reflectivity
                    }
                }
                w = int(pw), h = int(ph);
                ok = true;
            }
        }
    }
    SDL_ReleaseGPUTransferBuffer(dev, tb);
    if (!ok) LOG_WARN("3D picture read back failed: %s", SDL_GetError());
    return ok;
}

void View3D::write_capture() {
    SDL_GPUDevice* dev = ctx_.device();
    SDL_WaitForGPUIdle(dev);
    u32 w = u32(capture_.w), h = u32(capture_.h);
    for (size_t k = 0; k < capture_.frames.size(); ++k) {
        SDL_GPUTexture* t = capture_.frames[k];
        if (!t) continue;
        SDL_GPUTransferBufferCreateInfo bi{};
        bi.usage = SDL_GPU_TRANSFERBUFFERUSAGE_DOWNLOAD;
        bi.size = w * h * 4;
        SDL_GPUTransferBuffer* tb = SDL_CreateGPUTransferBuffer(dev, &bi);
        SDL_GPUCommandBuffer* cmd = tb ? SDL_AcquireGPUCommandBuffer(dev) : nullptr;
        if (cmd) {
            SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
            SDL_GPUTextureRegion src{};
            src.texture = t;
            src.w = w, src.h = h, src.d = 1;
            SDL_GPUTextureTransferInfo dst{};
            dst.transfer_buffer = tb;
            SDL_DownloadFromGPUTexture(cp, &src, &dst);
            SDL_EndGPUCopyPass(cp);
            SDL_GPUFence* f = SDL_SubmitGPUCommandBufferAndAcquireFence(cmd);
            if (f) {
                SDL_WaitForGPUFences(dev, true, &f, 1);
                SDL_ReleaseGPUFence(dev, f);
            }
            std::vector<u32> px(size_t(w) * h);
            if (void* p = SDL_MapGPUTransferBuffer(dev, tb, false)) {
                std::memcpy(px.data(), p, px.size() * 4);
                SDL_UnmapGPUTransferBuffer(dev, tb);
            }
            for (u32& c : px) c |= 0xFF000000u; // texel alpha is reflectivity
            std::string path = capture_.path;
            size_t dot = path.rfind('.');
            std::string suffix = "-" + std::to_string(k);
            path = dot == std::string::npos ? path + suffix : path.substr(0, dot) + suffix + path.substr(dot);
            if (write_host_file(path, encode_png(w, h, px))) LOG_INFO("3D capture saved: %s", path.c_str());
        }
        if (tb) SDL_ReleaseGPUTransferBuffer(dev, tb);
        SDL_ReleaseGPUTexture(dev, t);
    }
    capture_ = {};
}

SDL_GPUTexture* View3D::grade_table_texture(SDL_GPUCommandBuffer* cmd, const DrawOptions::PostGrade& g) {
    SDL_GPUDevice* dev = ctx_.device();
    if (!grade_table_) {
        SDL_GPUTextureCreateInfo ti{};
        ti.type = SDL_GPU_TEXTURETYPE_2D;
        ti.format = SDL_GPU_TEXTUREFORMAT_R8G8B8A8_UNORM;
        ti.usage = SDL_GPU_TEXTUREUSAGE_SAMPLER;
        ti.width = 256, ti.height = 1;
        ti.layer_count_or_depth = 1, ti.num_levels = 1;
        grade_table_ = SDL_CreateGPUTexture(dev, &ti);
        if (!grade_table_) return nullptr;
        grade_table_valid_ = false;
    }
    if (grade_table_valid_ && grade_table_bytes_ == g.table) return grade_table_;
    SDL_GPUTransferBufferCreateInfo bi{};
    bi.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
    bi.size = 256 * 4;
    SDL_GPUTransferBuffer* tb = SDL_CreateGPUTransferBuffer(dev, &bi);
    u8* p = tb ? static_cast<u8*>(SDL_MapGPUTransferBuffer(dev, tb, false)) : nullptr;
    if (!p) {
        if (tb) SDL_ReleaseGPUTransferBuffer(dev, tb);
        return nullptr;
    }
    for (size_t i = 0; i < 256; ++i) p[4 * i] = g.table[i][0], p[4 * i + 1] = g.table[i][1], p[4 * i + 2] = g.table[i][2], p[4 * i + 3] = 255;
    SDL_UnmapGPUTransferBuffer(dev, tb);
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
    SDL_GPUTextureTransferInfo src{};
    src.transfer_buffer = tb;
    src.pixels_per_row = 256, src.rows_per_layer = 1;
    SDL_GPUTextureRegion dst{};
    dst.texture = grade_table_;
    dst.w = 256, dst.h = 1, dst.d = 1;
    SDL_UploadToGPUTexture(cp, &src, &dst, true); // (the last frame's pass may still read it)
    SDL_EndGPUCopyPass(cp);
    SDL_ReleaseGPUTransferBuffer(dev, tb);
    grade_table_bytes_ = g.table;
    grade_table_valid_ = true;
    return grade_table_;
}

SDL_GPUTexture* View3D::placeholder_cube() {
    if (placeholder_cube_) return placeholder_cube_;
    SDL_GPUDevice* dev = ctx_.device();
    SDL_GPUTextureCreateInfo ti{};
    ti.type = SDL_GPU_TEXTURETYPE_CUBE;
    ti.format = GpuContext::kColorFormat;
    ti.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
    ti.width = ti.height = 1;
    ti.layer_count_or_depth = 6;
    ti.num_levels = 1;
    ti.sample_count = SDL_GPU_SAMPLECOUNT_1;
    placeholder_cube_ = SDL_CreateGPUTexture(dev, &ti);
    if (!placeholder_cube_) return nullptr;
    if (SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(dev)) {
        for (u32 f = 0; f < 6; ++f) {
            SDL_GPUColorTargetInfo ct{};
            ct.texture = placeholder_cube_;
            ct.layer_or_depth_plane = f;
            ct.clear_color = {0.5f, 0.5f, 0.5f, 1.0f};
            ct.load_op = SDL_GPU_LOADOP_CLEAR;
            ct.store_op = SDL_GPU_STOREOP_STORE;
            SDL_EndGPURenderPass(SDL_BeginGPURenderPass(cmd, &ct, 1, nullptr));
        }
        ctx_.note_submit();
        SDL_SubmitGPUCommandBuffer(cmd);
    }
    return placeholder_cube_;
}

void View3D::release_offscreen() {
    for (Offscreen* p : {&offscreen_[0], &offscreen_[1], &offscreen_[2], &offscreen_[3], &direct_}) {
        Offscreen& o = *p;
        ctx_.forget_target(o.color);
        for (SDL_GPUTexture** t : {&o.color, &o.msaa, &o.depth}) {
            if (*t) SDL_ReleaseGPUTexture(ctx_.device(), *t);
            *t = nullptr;
        }
        o.w = o.h = o.samples = 0;
    }
}

SDL_GPUTexture* View3D::render_offscreen(int slot, int w, int h, const Mat4& view, const Mat4& proj, const Vec3& eye,
                                         const std::vector<DrawItem>& items, const DrawOptions& opt) {
    if (slot < 0 || slot >= 4 || w <= 0 || h <= 0) return nullptr;
    Offscreen& o = offscreen_[slot];
    SDL_GPUDevice* dev = ctx_.device();
    Drawn& d = drawn_offscreen_[slot];
    if (!o.color || o.w != w || o.h != h || o.samples != ctx_.msaa()) {
        d.drawn = false;
        ctx_.forget_target(o.color);
        for (SDL_GPUTexture** t : {&o.color, &o.msaa, &o.depth}) {
            if (*t) SDL_ReleaseGPUTexture(dev, *t);
            *t = nullptr;
        }
        SDL_GPUTextureCreateInfo ti{};
        ti.type = SDL_GPU_TEXTURETYPE_2D;
        ti.format = GpuContext::kColorFormat;
        ti.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
        ti.width = u32(w), ti.height = u32(h);
        ti.layer_count_or_depth = 1;
        ti.num_levels = 1;
        ti.sample_count = SDL_GPU_SAMPLECOUNT_1;
        o.color = SDL_CreateGPUTexture(dev, &ti);
        // The scene pipelines are built for the context's sample count.
        if (ctx_.sample_count() != SDL_GPU_SAMPLECOUNT_1) {
            ti.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET;
            ti.sample_count = ctx_.sample_count();
            o.msaa = SDL_CreateGPUTexture(dev, &ti);
        }
        ti.format = ctx_.depth_format();
        ti.usage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET;
        ti.sample_count = ctx_.sample_count();
        o.depth = SDL_CreateGPUTexture(dev, &ti);
        o.w = w, o.h = h, o.samples = ctx_.msaa();
        if (!o.color || !o.depth || (ctx_.sample_count() != SDL_GPU_SAMPLECOUNT_1 && !o.msaa)) {
            LOG_WARN("Offscreen buffer %dx%d: %s", w, h, SDL_GetError());
            return nullptr;
        }
    }
    if (unchanged(d, w, h, view, proj, eye, items, opt)) return o.color;
    if (has_depth_reset(items)) ensure_quad();
    SDL_GPUCommandBuffer* cmd = batch_ ? (pending_cmd_ ? pending_cmd_ : (pending_cmd_ = SDL_AcquireGPUCommandBuffer(dev)))
                                       : SDL_AcquireGPUCommandBuffer(dev);
    if (!cmd) return nullptr;
    SDL_GPUColorTargetInfo ct{};
    SDL_GPUDepthStencilTargetInfo dt{};
    offscreen_targets(o, o.color, opt, ct, dt);
    DrawStats keep = stats_;
    SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &ct, 1, &dt);
    if (ctx_.stencil()) SDL_SetGPUStencilReference(pass, 1);
    offscreen_w_ = w, offscreen_h_ = h;
    encode(cmd, pass, view, proj, eye, items, opt);
    offscreen_w_ = offscreen_h_ = 0;
    SDL_EndGPURenderPass(pass);
    if (!batch_) ctx_.note_submit();
    if (!batch_) SDL_SubmitGPUCommandBuffer(cmd);
    stats_ = keep;
    ctx_.note_target_drawn(o.color);
    d.drawn = ctx_.scene_still();
    return o.color;
}

void View3D::release_cube() {
    SDL_GPUDevice* dev = ctx_.device();
    ctx_.forget_target(cube_);
    drawn_cube_.drawn = false;
    for (SDL_GPUTexture** t : {&cube_, &cube_depth_}) {
        if (*t) SDL_ReleaseGPUTexture(dev, *t);
        *t = nullptr;
    }
    cube_size_ = 0;
}

bool View3D::ensure_cube(int size) {
    if (cube_ && size == cube_size_) return true;
    SDL_GPUDevice* dev = ctx_.device();
    release_cube();
    SDL_GPUTextureCreateInfo ti{};
    ti.type = SDL_GPU_TEXTURETYPE_CUBE;
    ti.format = GpuContext::kColorFormat;
    ti.usage = SDL_GPU_TEXTUREUSAGE_COLOR_TARGET | SDL_GPU_TEXTUREUSAGE_SAMPLER;
    ti.width = ti.height = u32(size);
    ti.layer_count_or_depth = 6;
    ti.num_levels = 1;
    ti.sample_count = SDL_GPU_SAMPLECOUNT_1;
    cube_ = SDL_CreateGPUTexture(dev, &ti);
    // Render each face 1-sample straight into its cube layer (PipelineKey::offscreen == 5 when MSAA > 1):
    // avoids MSAA resolves and per-face texture copies on tile GPUs.
    ti.type = SDL_GPU_TEXTURETYPE_2D;
    ti.layer_count_or_depth = 1;
    ti.format = ctx_.depth_format();
    ti.usage = SDL_GPU_TEXTUREUSAGE_DEPTH_STENCIL_TARGET;
    cube_depth_ = SDL_CreateGPUTexture(dev, &ti);
    if (!cube_ || !cube_depth_) {
        LOG_WARN("Environment cube %d creation failed: %s", size, SDL_GetError());
        release_cube();
        return false;
    }
    cube_size_ = size;
    return true;
}

SDL_GPUTexture* View3D::render_env_cube(const Vec3& pos, const std::vector<DrawItem>& items, const DrawOptions& opt,
                                        int size, unsigned faces) {
    if (!ensure_cube(size)) return nullptr;
    if ((faces & 0x3Fu) != 0x3Fu) drawn_cube_.drawn = false;
    else if (unchanged(drawn_cube_, size, size, {}, {}, pos, items, opt)) return cube_;
    SDL_GPUCommandBuffer* cmd = batch_ ? (pending_cmd_ ? pending_cmd_ : (pending_cmd_ = SDL_AcquireGPUCommandBuffer(ctx_.device())))
                                       : SDL_AcquireGPUCommandBuffer(ctx_.device());
    if (!cmd) return nullptr;
    // Standard cube-map face frames (direction, up), as the sampler addresses them: texel row 0
    // of a side face is +Y, of +Y / -Y it is -Z / +Z. SDL_GPU stores a target's top row (NDC +Y)
    // first, so that direction is each face camera's up (OpenGL's table negates them for its
    // bottom-up rows; with the x mirror below it turned every face half a turn).
    static const Vec3 kDir[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    static const Vec3 kUp[6] = {{0, 1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}, {0, 1, 0}, {0, 1, 0}};
    // Cube faces are seen from inside, left-handed: mirror x in clip space.
    Mat4 proj = perspective(1.5707963f, 1.0f, 0.1f, std::max(opt.draw_distance, 10.0f) * 1.5f);
    for (int c = 0; c < 4; ++c) proj.at(0, c) = -proj.at(0, c);
    DrawStats keep = stats_;
    DrawOptions o = opt;
    o.env_cube = nullptr; // no reflections of reflections
    o.mirrored = !opt.mirrored;
    // Place and distance-cull every mesh once for all six faces instead of repeating it six times.
    cube_placed_.clear();
    for (const DrawItem& item : items) {
        const GpuModel* model = item.model;
        if (!model || !model->valid() || item.cinema_class == 2 || item.spin_mask_shape || item.offscreen_depth == 1)
            continue;
        const int lod = item_lod(item, o);
        const float max_dist = item.draw_distance >= 0 ? item.draw_distance : o.draw_distance;
        for_each_mesh(item, [&](size_t mi) {
            const GpuModel::MeshInfo& mesh = model->meshes()[mi];
            if (lod >= 0 && mesh.lod != lod) return;
            const Placed m = place(item, mesh, pos);
            if (!item.background && !item.helper && max_dist > 0 && m.dist - m.radius > max_dist) return;
            cube_placed_.push_back({&item, &mesh, m.world, m.center, m.radius, m.dist, m.scale});
        });
    }
    // The previous frame's command buffer may still be sampling the cube: a full refresh cycles
    // it (SDL_GPU: overwriting a texture a pending command references is undefined), at its first
    // face only - cycling undefines the whole cube. A partial refresh keeps the other faces.
    bool cycle = (faces & 0x3Fu) == 0x3Fu;
    bool first = true;
    one_sample_pass_ = ctx_.sample_count() != SDL_GPU_SAMPLECOUNT_1;
    for (int f = 0; f < 6; ++f) {
        if (!(faces & (1u << f))) continue;
        SDL_GPUColorTargetInfo ct{};
        ct.clear_color = {opt.clear[0], opt.clear[1], opt.clear[2], 1.0f};
        ct.load_op = SDL_GPU_LOADOP_CLEAR;
        ct.texture = cube_;
        ct.layer_or_depth_plane = u32(f);
        ct.store_op = SDL_GPU_STOREOP_STORE;
        ct.cycle = cycle;
        SDL_GPUDepthStencilTargetInfo dt{};
        dt.texture = cube_depth_;
        dt.clear_depth = kFarDepth;
        dt.load_op = SDL_GPU_LOADOP_CLEAR;
        dt.store_op = SDL_GPU_STOREOP_DONT_CARE;
        dt.stencil_load_op = ctx_.stencil() ? dt.load_op : SDL_GPU_LOADOP_DONT_CARE; // (the frame alpha's full bit: PipelineKey::stencil)
        dt.stencil_store_op = ctx_.stencil() ? dt.store_op : SDL_GPU_STOREOP_DONT_CARE;
        dt.cycle = first;
        cycle = first = false;
        SDL_GPURenderPass* pass = SDL_BeginGPURenderPass(cmd, &ct, 1, &dt);
        if (ctx_.stencil()) SDL_SetGPUStencilReference(pass, 1);
        encode(cmd, pass, look_at(pos, pos + kDir[f], kUp[f]), proj, pos, items, o, Items::All, &cube_placed_);
        SDL_EndGPURenderPass(pass);
    }
    one_sample_pass_ = false;
    if (!batch_) ctx_.note_submit();
    if (!batch_) SDL_SubmitGPUCommandBuffer(cmd);
    stats_ = keep;
    ctx_.note_target_drawn(cube_);
    drawn_cube_.drawn = ctx_.scene_still() && (faces & 0x3Fu) == 0x3Fu;
    return cube_;
}

} // namespace gt3r::render
