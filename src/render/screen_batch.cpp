#include "render/screen_batch.h"

#include "base/log.h"

#include <algorithm>

#if defined(__vita__)
#include "render/gxm/renderer2d.h"

#include <cstdlib>
#endif

namespace gt3r::render {

#if defined(__vita__)
namespace {
std::vector<gxm::Renderer2D::Ready> g_prepared; // (the main thread's: prepare_2d to submit_prepared_2d)
}

bool prepare_2d(SDL_Renderer* r, const ScreenBatch& b) {
    g_prepared.clear();
    static const int mode = [] {
        const char* e = std::getenv("GT3R_GXM_OVERLAY_READY");
        const int v = e && *e >= '0' && *e <= '2' ? *e - '0' : 1;
        if (v == 0) LOG_INFO("gxm: the screen overlay through SDL_RenderGeometry (GT3R_GXM_OVERLAY_READY=0)");
        if (v == 2) LOG_INFO("gxm: the screen overlay clipped by the GPU at the screen's edges (GT3R_GXM_OVERLAY_READY=2)");
        return v;
    }();
    gxm::Renderer2D* const r2 = mode ? gxm::renderer2d_of(r) : nullptr;
    if (!r2) return false;
    r2->ready_gpu_clips = mode == 2;
    for (const ScreenBatch::Draw& d : b.draws) {
        // (The draws submit_2d makes: its vertices from the least to the greatest index used.)
        const u32 end = std::min<u32>(d.first + d.count, u32(b.idx.size()));
        if (d.first >= end || d.passes <= 0) continue;
        u32 lo = b.idx[d.first], hi = lo;
        for (u32 i = d.first; i < end; ++i) lo = std::min(lo, b.idx[i]), hi = std::max(hi, b.idx[i]);
        if (hi >= b.verts.size() || hi - lo < 2) continue;
        SDL_Texture* const t = d.texture ? d.texture->sdl() : nullptr;
        if (t && !r2->owns(t)) return g_prepared.clear(), false;
        const ScreenBatch::Vertex& first = b.verts[lo];
        gxm::Renderer2D::ReadySource src;
        src.xy = &first.x, src.uv = &first.u, src.rgba = first.rgba;
        src.stride = sizeof(ScreenBatch::Vertex), src.count = hi - lo + 1;
        src.indices = b.idx.data() + d.first, src.index_count = (end - d.first) / 3 * 3, src.index_base = lo;
        gxm::Renderer2D::Ready ready;
        const SDL_BlendMode mode = d.blend == BlendMode::Alpha ? SDL_BLENDMODE_BLEND : SDL_BLENDMODE_ADD;
        if (!r2->make_ready(ready, t ? gxm::Renderer2D::cast(t) : nullptr, mode, unsigned(d.passes), src)) return g_prepared.clear(), false;
        if (ready.index_count) g_prepared.push_back(ready);
    }
    return true;
}

void submit_prepared_2d(SDL_Renderer* r) {
    if (gxm::Renderer2D* const r2 = gxm::renderer2d_of(r))
        for (const gxm::Renderer2D::Ready& d : g_prepared) r2->draw_ready(d);
    g_prepared.clear();
}
#endif

bool SpriteTexture::create(SDL_Renderer* r, GpuContext* gpu, int w, int h, const u32* rgba) {
    release();
    if (w <= 0 || h <= 0 || !rgba) return false;
    if (r) {
        sdl_ = SDL_CreateTexture(r, SDL_PIXELFORMAT_ABGR8888, SDL_TEXTUREACCESS_STATIC, w, h);
        if (sdl_) {
            SDL_UpdateTexture(sdl_, nullptr, rgba, w * 4);
            SDL_SetTextureBlendMode(sdl_, SDL_BLENDMODE_ADD);
            SDL_SetTextureScaleMode(sdl_, SDL_SCALEMODE_LINEAR);
        }
    }
    if (gpu) {
        Uploader up(gpu->device());
        gpu_ = up.texture_rgba(u32(w), u32(h), rgba, false);
        if (!up.submit() && gpu_) {
            gpu->release_texture(gpu_);
            gpu_ = nullptr;
        }
        if (gpu_) ctx_ = gpu;
        else LOG_WARN("Sprite texture %dx%d: %s", w, h, SDL_GetError());
    }
    return valid();
}

void SpriteTexture::release() {
    if (sdl_) SDL_DestroyTexture(sdl_);
    if (gpu_ && ctx_) ctx_->release_texture(gpu_);
    sdl_ = nullptr, gpu_ = nullptr, ctx_ = nullptr;
}

void ScreenBatch::add(const SpriteTexture* texture, const Vertex* vertices, size_t count, const u32* indices,
                      size_t index_count, int passes, BlendMode blend) {
    if (!count || index_count < 3 || passes <= 0) return;
    const u32 base = u32(verts.size()), first = u32(idx.size());
    verts.insert(verts.end(), vertices, vertices + count);
    for (size_t i = 0; i + 2 < index_count; i += 3)
        for (size_t k = 0; k < 3; ++k) idx.push_back(base + std::min(indices[i + k], u32(count - 1)));
    const u32 n = u32(idx.size()) - first;
    // Draws of the same texture, blend and weight in a row join.
    if (!draws.empty()) {
        Draw& d = draws.back();
        if (d.texture == texture && d.passes == passes && d.blend == blend && d.first + d.count == first) {
            d.count += n;
            return;
        }
    }
    draws.push_back({texture, first, n, passes, blend});
}

ScreenBatch::Vertex* ScreenBatch::add_unfilled(const SpriteTexture* texture, size_t count, const u32* indices, size_t index_count,
                                               int passes, BlendMode blend) {
    if (!count || index_count < 3 || passes <= 0) return nullptr;
    const u32 base = u32(verts.size()), first = u32(idx.size());
    verts.resize(verts.size() + count);
    const size_t n = index_count / 3 * 3;
    idx.resize(idx.size() + n);
    u32* out = idx.data() + first;
    for (size_t i = 0; i < n; ++i) out[i] = base + indices[i];
    Vertex* const v = verts.data() + base;
    if (!draws.empty()) { // (as add's)
        Draw& d = draws.back();
        if (d.texture == texture && d.passes == passes && d.blend == blend && d.first + d.count == first) {
            d.count += u32(n);
            return v;
        }
    }
    draws.push_back({texture, first, u32(n), passes, blend});
    return v;
}

void ScreenBatch::add_rect(const SpriteTexture* texture, const SDL_FRect& dst, const float rgba[4]) {
    Vertex v[4];
    const float xs[4] = {dst.x, dst.x + dst.w, dst.x, dst.x + dst.w}, ys[4] = {dst.y, dst.y, dst.y + dst.h, dst.y + dst.h};
    for (int i = 0; i < 4; ++i) {
        v[i].x = xs[i], v[i].y = ys[i];
        v[i].u = (i & 1) ? 1.0f : 0.0f, v[i].v = (i & 2) ? 1.0f : 0.0f;
        std::copy(rgba, rgba + 4, v[i].rgba);
    }
    const u32 tris[6] = {0, 1, 2, 1, 3, 2};
    add(texture, v, 4, tris, 6);
}

void submit_2d(SDL_Renderer* r, const ScreenBatch& b) {
    if (b.empty()) return;
    SDL_BlendMode prev = SDL_BLENDMODE_NONE;
    SDL_GetRenderDrawBlendMode(r, &prev);
    std::vector<SDL_Vertex> sv;
#if defined(__vita__)
    // The draw's vertices once, under its indices once for each pass: the same triangles in the same order as below,
    // in one call. (The race's lamp glows are some 7,000 indices over 4,000 vertices, drawn twice; the Vita's renderer
    // turns each vertex it is given into its own, so this is a quarter of that work.)
    std::vector<int> si;
    for (const ScreenBatch::Draw& d : b.draws) {
        const u32 end = std::min<u32>(d.first + d.count, u32(b.idx.size()));
        if (d.first >= end || d.passes <= 0) continue;
        u32 lo = b.idx[d.first], hi = lo;
        for (u32 i = d.first; i < end; ++i) lo = std::min(lo, b.idx[i]), hi = std::max(hi, b.idx[i]);
        if (hi >= b.verts.size() || hi - lo < 2) continue; // (under three vertices: no area)
        sv.resize(hi - lo + 1);
        for (u32 i = lo; i <= hi; ++i) {
            const ScreenBatch::Vertex& v = b.verts[i];
            SDL_Vertex& o = sv[i - lo];
            o.position = {v.x, v.y};
            o.color = {v.rgba[0], v.rgba[1], v.rgba[2], v.rgba[3]};
            o.tex_coord = {v.u, v.v};
        }
        si.clear();
        for (int p = 0; p < d.passes; ++p)
            for (u32 i = d.first; i < end; ++i) si.push_back(int(b.idx[i] - lo));
        SDL_Texture* t = d.texture ? d.texture->sdl() : nullptr;
        const SDL_BlendMode mode = d.blend == BlendMode::Alpha ? SDL_BLENDMODE_BLEND : SDL_BLENDMODE_ADD;
        if (t) SDL_SetTextureBlendMode(t, mode);
        SDL_SetRenderDrawBlendMode(r, mode);
        SDL_RenderGeometry(r, t, sv.data(), int(sv.size()), si.data(), int(si.size()));
        if (t) SDL_SetTextureBlendMode(t, SDL_BLENDMODE_ADD);
    }
    SDL_SetRenderDrawBlendMode(r, prev);
    return;
#endif
    for (const ScreenBatch::Draw& d : b.draws) {
        sv.clear();
        for (u32 i = d.first; i < d.first + d.count && i < b.idx.size(); ++i) {
            const ScreenBatch::Vertex& v = b.verts[b.idx[i]];
            SDL_Vertex o{};
            o.position = {v.x, v.y};
            o.color = {v.rgba[0], v.rgba[1], v.rgba[2], v.rgba[3]};
            o.tex_coord = {v.u, v.v};
            sv.push_back(o);
        }
        SDL_Texture* t = d.texture ? d.texture->sdl() : nullptr;
        const SDL_BlendMode mode = d.blend == BlendMode::Alpha ? SDL_BLENDMODE_BLEND : SDL_BLENDMODE_ADD;
        if (t) SDL_SetTextureBlendMode(t, mode);
        SDL_SetRenderDrawBlendMode(r, mode);
        for (int p = 0; p < d.passes; ++p) SDL_RenderGeometry(r, t, sv.data(), int(sv.size()), nullptr, 0);
        if (t) SDL_SetTextureBlendMode(t, SDL_BLENDMODE_ADD);
    }
    SDL_SetRenderDrawBlendMode(r, prev);
}

} // namespace gt3r::render
