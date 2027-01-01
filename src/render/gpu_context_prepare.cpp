#include "render/gpu_context.h"
#include "render/texture_levels.h"

#include "base/flight_recorder.h"
#include "base/texel_hash.h"
#include "platform/render_scale.h"
#include "render/block_compress.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>

// What GpuContext does without the GPU: textures prepared (their levels, block compressed) and shared among models, the
// render scale, the count of changes to what the GPU holds. (gpu_context.cpp: the device.)

namespace gt3r::render {

void GpuContext::set_render_scale(float s) {
    const float was = render_scale_;
    render_scale_ = std::isfinite(s) ? std::clamp(s, platform::kMinRenderScale, platform::kMaxRenderScale) : 1.0f;
    flight_recorder::set_render_scale(int(std::lround(render_scale_ * 100)));
    if (render_scale_ != was) flight_recorder::record("gpu", "scale %d%%", int(std::lround(render_scale_ * 100)));
}

void GpuContext::set_render_ceiling(float s) {
    render_ceiling_ = std::isfinite(s) ? std::clamp(s, 0.0f, platform::kMaxRenderScale) : 0.0f;
    flight_recorder::set_render_ceiling(int(std::lround(render_ceiling_ * 100)));
}

SDL_GPUTexture* GpuContext::acquire_texture(Uploader& up, u32 w, u32 h, const u32* rgba, const std::array<u64, 2>* known,
                                            bool compress, bool* out_compressed, u8 coverage_ref) {
    if (w == 0 || h == 0) return nullptr;
    const bool use_comp = up.will_compress(w, h, true, compress) && opaque_texels(rgba, size_t(w) * h);
    if (out_compressed) *out_compressed = use_comp;
    // A 128-bit content key over the texels.
    const std::array<u64, 2> hash = known ? *known : texel_hash(rgba, size_t(w) * h);
    const TextureKey key{w, h, {hash[0], hash[1]}, use_comp, use_comp ? u8(0) : coverage_ref};
    return shared_texture(key, [&] { return up.texture_rgba(w, h, rgba, true, use_comp, out_compressed, coverage_ref); });
}

SDL_GPUTexture* GpuContext::acquire_prepared(Uploader& up, const PreparedTexture& p, const u32* rgba, bool compress, bool* out_compressed) {
    if (p.made_for != up.block_format())
        return acquire_texture(up, p.width, p.height, rgba, &p.hash, compress, out_compressed, p.coverage_ref);
    if (p.width == 0 || p.height == 0) return nullptr;
    if (out_compressed) *out_compressed = p.compressed;
    const TextureKey key{p.width, p.height, {p.hash[0], p.hash[1]}, p.compressed, p.compressed ? u8(0) : p.coverage_ref};
    return shared_texture(key, [&] { return up.texture_prepared(p, rgba, out_compressed); });
}

SDL_GPUTexture* GpuContext::shared_texture(const TextureKey& key, auto make) {
    if (auto it = textures_by_key_.find(key); it != textures_by_key_.end()) {
        ++shared_textures_[it->second].holders;
        return it->second;
    }
    SDL_GPUTexture* t = make();
    if (t) {
        textures_by_key_[key] = t;
        shared_textures_[t] = {key, 1};
    }
    return t;
}

// Coverage-preserving mipmaps (I. Castano, "Computing alpha mipmaps"), for the textures a game marks
// (scene::Texture::coverage_ref, its alpha-to-coverage scenery's cut-outs): every level keeps the share of its texels that
// pass the alpha test (alpha at or above `ref`). The plain mean of a fence's wires and gaps falls under the threshold a
// level or two down, and a distant fence went hollow. Unmarked textures (every GT3 texture; a car's, its alpha its
// reflectivity; a blend's) get the plain means and are not scanned.
CutCoverage cut_coverage(const u32* rgba, size_t n, u8 ref) {
    CutCoverage c;
    if (ref == 0) return c;
    c.ref = ref;
    for (size_t i = 0; i < n; ++i) c.pass += (rgba[i] >> 24) >= ref;
    c.count = n, c.on = c.pass > 0 && c.pass < n;
    return c;
}
constexpr float kCoverageCap = 2.0f;
// `level` (n texels) scaled in alpha towards level 0's share of its texels reaching the threshold.
void keep_coverage(std::vector<u32>& level, const CutCoverage& c) {
    if (!c.on || level.empty()) return;
    const size_t n = level.size(), want = std::max<size_t>(1, size_t(double(c.pass) * double(n) / double(c.count) + 0.5));
    std::array<size_t, 256> hist{};
    for (u32 t : level) ++hist[t >> 24];
    // The lowest alpha `low` with at least `want` texels at or above it (none: the lowest above 0).
    size_t above = 0;
    u32 low = 0;
    for (u32 a = 255; a >= 1; --a) {
        if (hist[a] == 0) continue;
        low = a, above += hist[a];
        if (above >= want) break;
    }
    if (low == 0 || low >= c.ref) return;
    // Half the way there (in scale, geometrically) and at most twice: at a glancing angle the filter's footprint spreads
    // across many texels of a level, and the full scale made a distant fence there denser than its wires (kCoverageCap).
    const float scale = std::min(std::sqrt(float(c.ref) / float(low)), kCoverageCap);
    for (u32& t : level) {
        const u32 a = std::min(255u, u32(float(t >> 24) * scale + 0.5f));
        t = (t & 0x00FFFFFFu) | (a << 24);
    }
}

PreparedTexture prepare_texture(BlockFormat compressed, u32 w, u32 h, const u32* rgba, const std::array<u64, 2>& hash, bool compress,
                                u8 coverage_ref) {
    PreparedTexture p;
    p.width = w, p.height = h, p.hash = hash, p.made_for = compressed, p.coverage_ref = coverage_ref;
    if (w == 0 || h == 0) return p;
    p.compressed = Uploader::compresses(compressed, w, h, true, compress) && opaque_texels(rgba, size_t(w) * h);
    const u32 n = mip_levels(w, h);
    const u32* above = rgba;
    u32 mw = w, mh = h;
    if (p.compressed) {
        p.blocks.resize(n);
        compress_rgba_blocks(compressed, rgba, w, h, p.blocks[0]);
        std::vector<u32> level;
        for (u32 i = 1; i < n; ++i) {
            level = half_size(above, mw, mh);
            mw = std::max(1u, mw / 2), mh = std::max(1u, mh / 2);
            compress_rgba_blocks(compressed, level.data(), mw, mh, p.blocks[i]);
            above = level.data();
        }
        return p;
    }
    p.texels.resize(n - 1);
    const CutCoverage cut = cut_coverage(rgba, size_t(w) * h, coverage_ref);
    std::vector<u32> plain; // (the levels' plain means, each from the one above: the scaled ones are not averaged again)
    for (u32 i = 1; i < n; ++i) {
        std::vector<u32> level = half_size(above, mw, mh);
        mw = std::max(1u, mw / 2), mh = std::max(1u, mh / 2);
        if (cut.on) plain = level, keep_coverage(level, cut);
        p.texels[i - 1] = std::move(level);
        above = cut.on ? plain.data() : p.texels[i - 1].data();
    }
    return p;
}

bool GpuContext::take_texture(SDL_GPUTexture* t) {
    auto it = shared_textures_.find(t);
    if (it == shared_textures_.end()) return true;
    if (it->second.holders > 1) return false;
    textures_by_key_.erase(it->second.key);
    shared_textures_.erase(it);
    return true;
}

namespace {
std::atomic<u64> g_gpu_changes{1}; // (uploads may be sent from a worker thread)
} // namespace

void note_gpu_change() { g_gpu_changes.fetch_add(1, std::memory_order_relaxed); }
u64 gpu_changes() { return g_gpu_changes.load(std::memory_order_relaxed); }

u32 mip_levels(u32 w, u32 h) {
    u32 levels = 1;
    while ((std::max(w, h) >> levels) > 0) ++levels;
    return levels;
}

void half_size_into(const u32* rgba, u32 w, u32 h, std::vector<u32>& out) {
    const u32 hw = std::max(1u, w / 2), hh = std::max(1u, h / 2);
    out.resize(size_t(hw) * hh);
    // Bit-exact SWAR 2x2 average: (a + b + c + d + 2) >> 2 for all four RGBA8 lanes in parallel.
    auto avg4 = [](u32 p0, u32 p1, u32 p2, u32 p3) -> u32 {
        const u32 rb = (((p0 & 0x00FF00FFu) + (p1 & 0x00FF00FFu) + (p2 & 0x00FF00FFu) + (p3 & 0x00FF00FFu) + 0x00020002u) >> 2) &
                       0x00FF00FFu;
        const u32 ga = ((((p0 >> 8) & 0x00FF00FFu) + ((p1 >> 8) & 0x00FF00FFu) + ((p2 >> 8) & 0x00FF00FFu) +
                         ((p3 >> 8) & 0x00FF00FFu) + 0x00020002u) >>
                        2) &
                       0x00FF00FFu;
        return rb | (ga << 8);
    };
    if (w >= 2 && h >= 2 && (w & 1u) == 0 && (h & 1u) == 0) {
        for (u32 y = 0; y < hh; ++y) {
            const u32* r0 = rgba + size_t(2 * y) * w;
            const u32* r1 = r0 + w;
            u32* dst = out.data() + size_t(y) * hw;
            for (u32 x = 0; x < hw; ++x) dst[x] = avg4(r0[2 * x], r0[2 * x + 1], r1[2 * x], r1[2 * x + 1]);
        }
        return;
    }
    for (u32 y = 0; y < hh; ++y) {
        const u32 y0 = std::min(2 * y, h - 1), y1 = std::min(2 * y + 1, h - 1);
        const u32* r0 = rgba + size_t(y0) * w;
        const u32* r1 = rgba + size_t(y1) * w;
        u32* dst = out.data() + size_t(y) * hw;
        for (u32 x = 0; x < hw; ++x) {
            const u32 x0 = std::min(2 * x, w - 1), x1 = std::min(2 * x + 1, w - 1);
            dst[x] = avg4(r0[x0], r0[x1], r1[x0], r1[x1]);
        }
    }
}

std::vector<u32> half_size(const u32* rgba, u32 w, u32 h) {
    std::vector<u32> out;
    half_size_into(rgba, w, h, out);
    return out;
}

} // namespace gt3r::render
