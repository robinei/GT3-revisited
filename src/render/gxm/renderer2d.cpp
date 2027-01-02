#include "render/gxm/renderer2d.h"

#if defined(__vita__)

#include "base/log.h"
#include "render/gxm/shaders/generated/color_f_gxp.h"
#include "render/gxm/shaders/generated/fill_v_gxp.h"
#include "render/gxm/shaders/generated/sprite_v_gxp.h"
#include "render/gxm/shaders/generated/texture_f_gxp.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace gt3r::render::gxm {

namespace {

constexpr unsigned kMaxTextures = 4096;
constexpr unsigned kMaxTextureSize = 4096;
constexpr size_t kTextureAlign = 256;
constexpr unsigned kChunkVertices = 4096, kChunkIndices = 6144;

constexpr unsigned align_up(unsigned v, unsigned a) { return (v + a - 1) & ~(a - 1); }

uint8_t to_u8(float f) { return uint8_t(std::clamp(f, 0.0f, 1.0f) * 255.0f + 0.5f); }

bool pot(int v) { return v > 0 && (v & (v - 1)) == 0; }

// SDL's blend modes in their long form (SDL_render.c: SDL_GetLongBlendMode).
uint32_t long_blend(SDL_BlendMode m) {
    const auto compose = [](SDL_BlendFactor sc, SDL_BlendFactor dc, SDL_BlendOperation co, SDL_BlendFactor sa, SDL_BlendFactor da,
                            SDL_BlendOperation ao) {
        return uint32_t(co) | uint32_t(sc) << 4 | uint32_t(dc) << 8 | uint32_t(ao) << 16 | uint32_t(sa) << 20 | uint32_t(da) << 24;
    };
    using F = SDL_BlendFactor;
    constexpr auto add = SDL_BLENDOPERATION_ADD;
    switch (m) {
    case SDL_BLENDMODE_NONE: return compose(F::SDL_BLENDFACTOR_ONE, F::SDL_BLENDFACTOR_ZERO, add, F::SDL_BLENDFACTOR_ONE, F::SDL_BLENDFACTOR_ZERO, add);
    case SDL_BLENDMODE_BLEND:
        return compose(F::SDL_BLENDFACTOR_SRC_ALPHA, F::SDL_BLENDFACTOR_ONE_MINUS_SRC_ALPHA, add, F::SDL_BLENDFACTOR_ONE,
                       F::SDL_BLENDFACTOR_ONE_MINUS_SRC_ALPHA, add);
    case SDL_BLENDMODE_BLEND_PREMULTIPLIED:
        return compose(F::SDL_BLENDFACTOR_ONE, F::SDL_BLENDFACTOR_ONE_MINUS_SRC_ALPHA, add, F::SDL_BLENDFACTOR_ONE,
                       F::SDL_BLENDFACTOR_ONE_MINUS_SRC_ALPHA, add);
    case SDL_BLENDMODE_ADD:
        return compose(F::SDL_BLENDFACTOR_SRC_ALPHA, F::SDL_BLENDFACTOR_ONE, add, F::SDL_BLENDFACTOR_ZERO, F::SDL_BLENDFACTOR_ONE, add);
    case SDL_BLENDMODE_ADD_PREMULTIPLIED:
        return compose(F::SDL_BLENDFACTOR_ONE, F::SDL_BLENDFACTOR_ONE, add, F::SDL_BLENDFACTOR_ZERO, F::SDL_BLENDFACTOR_ONE, add);
    case SDL_BLENDMODE_MOD:
        return compose(F::SDL_BLENDFACTOR_ZERO, F::SDL_BLENDFACTOR_SRC_COLOR, add, F::SDL_BLENDFACTOR_ZERO, F::SDL_BLENDFACTOR_ONE, add);
    case SDL_BLENDMODE_MUL:
        return compose(F::SDL_BLENDFACTOR_DST_COLOR, F::SDL_BLENDFACTOR_ONE_MINUS_SRC_ALPHA, add, F::SDL_BLENDFACTOR_ZERO,
                       F::SDL_BLENDFACTOR_ONE, add);
    default: return uint32_t(m);
    }
}

// SDL's factors and operations are GXM's, one up (SDL counts from 1, GXM from 0 for factors; operations match).
bool blend_info(SDL_BlendMode m, SceGxmBlendInfo& out) {
    if (m == SDL_BLENDMODE_NONE) return false;
    const uint32_t l = long_blend(m);
    const auto factor = [](uint32_t f) { return uint8_t(f >= 1 && f <= 10 ? f - 1 : SCE_GXM_BLEND_FACTOR_ONE); };
    const auto op = [](uint32_t o) { return uint8_t(o >= 1 && o <= 5 ? o : SCE_GXM_BLEND_FUNC_ADD); };
    out = {};
    out.colorMask = SCE_GXM_COLOR_MASK_ALL;
    out.colorFunc = op(l & 0xF);
    out.colorSrc = factor((l >> 4) & 0xF);
    out.colorDst = factor((l >> 8) & 0xF);
    out.alphaFunc = op((l >> 16) & 0xF);
    out.alphaSrc = factor((l >> 20) & 0xF);
    out.alphaDst = factor((l >> 24) & 0xF);
    return true;
}

unsigned resource(SceGxmShaderPatcherId id, const char* name) {
    const SceGxmProgram* program = sceGxmShaderPatcherGetProgramFromId(id);
    const SceGxmProgramParameter* p = sceGxmProgramFindParameterByName(program, name);
    if (!p) LOG_ERROR("gxm 2D: no parameter %s", name);
    return p ? sceGxmProgramParameterGetResourceIndex(p) : 0;
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Set-up

bool Renderer2D::create(SDL_Window* window) {
    window_ = window;
    if (!device_.create()) return false;
    sprite_v_ = device_.register_program(shaders::sprite_v_gxp);
    fill_v_ = device_.register_program(shaders::fill_v_gxp);
    texture_f_ = device_.register_program(shaders::texture_f_gxp);
    color_f_ = device_.register_program(shaders::color_f_gxp);
    if (!sprite_v_ || !fill_v_ || !texture_f_ || !color_f_) return destroy(), false;

    const SceGxmVertexStream stream{sizeof(Vertex), SCE_GXM_INDEX_SOURCE_INDEX_16BIT};
    const SceGxmVertexAttribute sprite[3] = {
        {0, offsetof(Vertex, x), SCE_GXM_ATTRIBUTE_FORMAT_F32, 2, uint16_t(resource(sprite_v_, "position"))},
        {0, offsetof(Vertex, u), SCE_GXM_ATTRIBUTE_FORMAT_F32, 2, uint16_t(resource(sprite_v_, "texcoord"))},
        {0, offsetof(Vertex, rgba), SCE_GXM_ATTRIBUTE_FORMAT_U8N, 4, uint16_t(resource(sprite_v_, "color"))},
    };
    const SceGxmVertexAttribute fill[2] = {
        {0, offsetof(Vertex, x), SCE_GXM_ATTRIBUTE_FORMAT_F32, 2, uint16_t(resource(fill_v_, "position"))},
        {0, offsetof(Vertex, rgba), SCE_GXM_ATTRIBUTE_FORMAT_U8N, 4, uint16_t(resource(fill_v_, "color"))},
    };
    sprite_vp_ = device_.vertex_program(sprite_v_, sprite, 3, &stream, 1);
    fill_vp_ = device_.vertex_program(fill_v_, fill, 2, &stream, 1);
    if (!sprite_vp_ || !fill_vp_) return destroy(), false;
    sceGxmSetYuvProfile(device_.context(), 0, SCE_GXM_YUV_PROFILE_BT601_STANDARD); // SDL's default for IYUV

    textures_.resize(kMaxTextures);
    free_.reserve(kMaxTextures);
    for (unsigned i = kMaxTextures; i-- > 0;) free_.push_back(&textures_[i]);
    clip_in_.reserve(16), clip_out_.reserve(16);

    window_view_.reset(int(device_.options().width), int(device_.options().height), true);
    props_ = SDL_CreateProperties();
    SDL_SetStringProperty(props_, SDL_PROP_RENDERER_NAME_STRING, "vita gxm");
    SDL_SetPointerProperty(props_, SDL_PROP_RENDERER_WINDOW_POINTER, window);
    SDL_SetNumberProperty(props_, SDL_PROP_RENDERER_MAX_TEXTURE_SIZE_NUMBER, kMaxTextureSize);
    SDL_SetNumberProperty(props_, SDL_PROP_RENDERER_VSYNC_NUMBER, vsync);
    LOG_INFO("gxm 2D: SDL_Renderer calls drawn by the engine's GXM renderer");
    return true;
}

void Renderer2D::destroy() {
    if (device_.ready()) device_.finish();
    for (Texture2D& t : textures_)
        if (t.live) {
            if (t.pool) t.pool->release(t.data);
            if (t.props) SDL_DestroyProperties(t.props);
            t = Texture2D{};
        }
    textures_.clear(), free_.clear(), fragment_programs_.clear();
    if (props_) SDL_DestroyProperties(props_), props_ = 0;
    device_.destroy();
}

SceGxmFragmentProgram* Renderer2D::fragment_program(Kind kind, SDL_BlendMode blend) {
    for (const FragmentProgram& p : fragment_programs_)
        if (p.kind == kind && p.blend == blend) return p.program;
    SceGxmBlendInfo info;
    const bool blends = blend_info(blend, info);
    SceGxmFragmentProgram* p = kind == kSprite ? device_.fragment_program(texture_f_, sprite_v_, blends ? &info : nullptr)
                                               : device_.fragment_program(color_f_, fill_v_, blends ? &info : nullptr);
    if (p) fragment_programs_.push_back({kind, blend, p});
    return p;
}

// ---------------------------------------------------------------------------------------------------------------------
// Textures

bool Renderer2D::storage(Texture2D* t, bool keep_contents) {
    Pool* pool = &device_.cdram();
    void* p = pool->allocate(t->bytes, kTextureAlign);
    if (!p && t->access != SDL_TEXTUREACCESS_TARGET) { // targets need memory the GPU writes: video memory only
        pool = &device_.main_memory();
        p = pool->allocate(t->bytes, kTextureAlign);
    }
    if (!p) {
        SDL_SetError("gxm 2D: no memory for a %dx%d texture (%zu bytes)", t->pub.w, t->pub.h, t->bytes);
        return false;
    }
    if (t->data) {
        if (keep_contents && !t->blank) std::memcpy(p, t->data, t->bytes);
        device_.release_later(*t->pool, t->data);
    }
    t->pool = pool;
    t->data = static_cast<uint8_t*>(p);
    t->last_frame = UINT64_MAX;
    const SceGxmTextureFormat format = t->yuv ? (t->pub.format == SDL_PIXELFORMAT_YV12 ? SCE_GXM_TEXTURE_FORMAT_YVU420P3_CSC0
                                                                                        : SCE_GXM_TEXTURE_FORMAT_YUV420P3_CSC0)
                                              : SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR;
    const unsigned width = t->yuv ? t->stride : unsigned(t->pub.w);
    sceGxmTextureInitLinear(&t->gxm, t->data, format, width, unsigned(t->pub.h), 0);
    return true;
}

Texture2D* Renderer2D::create_texture(SDL_PixelFormat format, SDL_TextureAccess access, int w, int h) {
    const bool rgba = format == SDL_PIXELFORMAT_RGBA32 || format == SDL_PIXELFORMAT_ABGR8888;
    const bool yuv = format == SDL_PIXELFORMAT_IYUV || format == SDL_PIXELFORMAT_YV12;
    if ((!rgba && !yuv) || (yuv && access == SDL_TEXTUREACCESS_TARGET)) {
        SDL_SetError("gxm 2D: unsupported texture format %s", SDL_GetPixelFormatName(format));
        return nullptr;
    }
    if (w <= 0 || h <= 0 || unsigned(w) > kMaxTextureSize || unsigned(h) > kMaxTextureSize) {
        SDL_SetError("gxm 2D: texture size %dx%d", w, h);
        return nullptr;
    }
    if (free_.empty()) {
        SDL_SetError("gxm 2D: more than %u textures", kMaxTextures);
        return nullptr;
    }
    Texture2D* t = free_.back();
    *t = Texture2D{};
    t->pub.format = format, t->pub.w = w, t->pub.h = h, t->pub.refcount = 1;
    t->access = access;
    t->yuv = yuv;
    if (yuv) {
        const unsigned aw = align_up(unsigned(w), 16);
        t->stride = aw;
        t->bytes = size_t(aw) * unsigned(h) + 2 * size_t((aw + 1) / 2) * ((unsigned(h) + 1) / 2);
        t->u_scale = float(w) / float(aw);
    } else {
        t->stride = align_up(unsigned(w), 8) * 4;
        t->bytes = size_t(t->stride) * unsigned(h);
    }
    if (!storage(t, false)) return nullptr;
    ++device_.timing().textures_made, device_.timing().texture_bytes += t->bytes;
    if (yuv) { // black
        std::memset(t->data, 16, size_t(t->stride) * unsigned(h));
        std::memset(t->data + size_t(t->stride) * unsigned(h), 128, t->bytes - size_t(t->stride) * unsigned(h));
    } else if (access == SDL_TEXTUREACCESS_TARGET) {
        std::memset(t->data, 0, t->bytes);
    } else {
        t->blank = true; // (cleared when first drawn or partly updated: clear_blank)
    }
    t->blend = SDL_ISPIXELFORMAT_ALPHA(format) ? SDL_BLENDMODE_BLEND : SDL_BLENDMODE_NONE;
    if (access == SDL_TEXTUREACCESS_TARGET) {
        t->surface.width = unsigned(w), t->surface.height = unsigned(h);
        t->surface.target = device_.render_target(unsigned(w), unsigned(h));
        if (!t->surface.target ||
            sceGxmColorSurfaceInit(&t->surface.color, SCE_GXM_COLOR_FORMAT_A8B8G8R8, SCE_GXM_COLOR_SURFACE_LINEAR, SCE_GXM_COLOR_SURFACE_SCALE_NONE,
                                   SCE_GXM_OUTPUT_REGISTER_SIZE_32BIT, unsigned(w), unsigned(h), t->stride / 4, t->data) < 0) {
            t->pool->release(t->data);
            SDL_SetError("gxm 2D: no render target for %dx%d", w, h);
            return nullptr;
        }
        t->view.reset(w, h, false);
    }
    t->live = true;
    free_.pop_back();
    return t;
}

Texture2D* Renderer2D::wrap(const SceGxmTexture& gxm, int w, int h) {
    if (free_.empty()) {
        SDL_SetError("gxm 2D: more than %u textures", kMaxTextures);
        return nullptr;
    }
    Texture2D* t = free_.back();
    *t = Texture2D{};
    t->pub.format = SDL_PIXELFORMAT_RGBA32, t->pub.w = w, t->pub.h = h, t->pub.refcount = 1;
    t->gxm = gxm;
    t->blend = SDL_BLENDMODE_BLEND;
    t->live = true;
    free_.pop_back();
    return t;
}

// The frame begun, if none is (no scene yet): the device waits for the frame that last used this one's slice of the
// ring and starts the slice again, so nothing may take frame memory before it (Device::frame_alloc refuses).
void Renderer2D::begin_frame() {
    if (device_.in_frame()) return;
    device_.begin_frame(false);
    vertices_ = nullptr, indices_ = nullptr;
    vertex_cap_ = index_cap_ = vertex_start_ = vertex_end_ = index_start_ = index_end_ = 0;
}

void Renderer2D::end_scene() {
    begin_frame();
    flush();
    if (device_.in_scene()) device_.end_scene();
    state_set_ = false;
}

void Renderer2D::fill_scene(const SDL_FColor& c) {
    auto* v = static_cast<Vertex*>(device_.frame_alloc(4 * sizeof(Vertex), 16));
    auto* idx = static_cast<uint16_t*>(device_.frame_alloc(6 * sizeof(uint16_t), 16));
    if (!v || !idx) return;
    auto to_u8 = [](float f) { return uint32_t(std::lround(std::clamp(f, 0.0f, 1.0f) * 255.0f)); };
    const uint32_t rgba = to_u8(c.r) | to_u8(c.g) << 8 | to_u8(c.b) << 16 | to_u8(c.a) << 24;
    const float xy[4][2] = {{-1, 1}, {1, 1}, {-1, -1}, {1, -1}};
    for (int i = 0; i < 4; ++i) v[i] = {xy[i][0], xy[i][1], 0, 0, rgba};
    const uint16_t order[6] = {0, 1, 2, 1, 3, 2};
    std::memcpy(idx, order, sizeof order);
    SceGxmContext* ctx = device_.context();
    sceGxmSetVertexProgram(ctx, fill_vp_);
    sceGxmSetFragmentProgram(ctx, fragment_program(kFill, SDL_BLENDMODE_NONE));
    sceGxmSetFrontDepthFunc(ctx, SCE_GXM_DEPTH_FUNC_ALWAYS);
    sceGxmSetFrontDepthWriteEnable(ctx, SCE_GXM_DEPTH_WRITE_DISABLED);
    sceGxmSetCullMode(ctx, SCE_GXM_CULL_NONE);
    sceGxmSetFrontStencilFunc(ctx, SCE_GXM_STENCIL_FUNC_ALWAYS, SCE_GXM_STENCIL_OP_KEEP, SCE_GXM_STENCIL_OP_KEEP, SCE_GXM_STENCIL_OP_KEEP, 0, 0);
    sceGxmSetFrontDepthBias(ctx, 0, 0);
    sceGxmSetVertexStream(ctx, 0, v);
    sceGxmDraw(ctx, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, idx, 6);
    state_set_ = false;
}

void Renderer2D::destroy_texture(Texture2D* t) {
    if (!t->live) return;
    if (--t->pub.refcount > 0) return;
    if (state_.texture == t) flush(), state_.texture = nullptr;
    if (target_ == t) set_target(nullptr);
    if (t->pool) device_.release_later(*t->pool, t->data); // (none: wrap's)
    if (t->props) SDL_DestroyProperties(t->props);
    *t = Texture2D{};
    free_.push_back(t);
}

void Renderer2D::clear_blank(Texture2D* t) {
    if (!t->blank) return;
    std::memset(t->data, 0, t->bytes);
    t->blank = false;
}

// Before the CPU writes a texture: a draw not yet sent that uses it is sent first, and if the GPU may still read it, it
// moves to new memory (copying what the update leaves untouched) and the old is freed once the GPU is done.
void Renderer2D::prepare_update(Texture2D* t, bool whole) {
    if (state_.texture == t) flush();
    if (t->access == SDL_TEXTUREACCESS_TARGET || t->last_frame == UINT64_MAX || device_.finished(t->last_frame)) return;
    storage(t, !whole);
}

bool Renderer2D::update_texture(Texture2D* t, const SDL_Rect* rect, const void* pixels, int pitch) {
    SDL_Rect r{0, 0, t->pub.w, t->pub.h};
    if (rect && !SDL_GetRectIntersection(rect, &r, &r)) return true;
    if (t->yuv) { // planar, as SDL's Vita renderer takes it: Y, then U and V at half size, one after the other
        const auto* y = static_cast<const uint8_t*>(pixels);
        const int uv_pitch = (pitch + 1) / 2;
        const uint8_t* u = y + size_t(pitch) * unsigned(r.h);
        const uint8_t* v = u + size_t(uv_pitch) * unsigned((r.h + 1) / 2);
        return update_yuv(t, &r, y, pitch, u, uv_pitch, v, uv_pitch);
    }
    const bool whole = r.w == t->pub.w && r.h == t->pub.h;
    prepare_update(t, whole);
    if (whole) t->blank = false;
    else clear_blank(t);
    const size_t row = size_t(r.w) * 4;
    device_.timing().texture_bytes += row * unsigned(r.h);
    const auto* src = static_cast<const uint8_t*>(pixels);
    uint8_t* dst = t->data + size_t(r.y) * t->stride + size_t(r.x) * 4;
    if (row == size_t(pitch) && row == t->stride) {
        std::memcpy(dst, src, row * unsigned(r.h));
    } else {
        for (int i = 0; i < r.h; ++i) std::memcpy(dst + size_t(i) * t->stride, src + size_t(i) * unsigned(pitch), row);
    }
    return true;
}

bool Renderer2D::update_yuv(Texture2D* t, const SDL_Rect* rect, const uint8_t* y, int y_pitch, const uint8_t* u, int u_pitch,
                            const uint8_t* v, int v_pitch) {
    if (!t->yuv) return SDL_SetError("gxm 2D: not a YUV texture");
    SDL_Rect r{0, 0, t->pub.w, t->pub.h};
    if (rect && !SDL_GetRectIntersection(rect, &r, &r)) return true;
    prepare_update(t, r.w == t->pub.w && r.h == t->pub.h);
    const unsigned h = unsigned(t->pub.h), uv_stride = (t->stride + 1) / 2;
    const auto copy = [](uint8_t* dst, unsigned dst_pitch, const uint8_t* src, int src_pitch, int w, int rows) {
        for (int i = 0; i < rows; ++i) std::memcpy(dst + size_t(i) * dst_pitch, src + size_t(i) * unsigned(src_pitch), size_t(w));
    };
    copy(t->data + size_t(r.y) * t->stride + unsigned(r.x), t->stride, y, y_pitch, r.w, r.h);
    const SDL_Rect c{r.x / 2, r.y / 2, (r.w + 1) / 2, (r.h + 1) / 2};
    uint8_t* planes = t->data + size_t(t->stride) * h;
    uint8_t* first = planes + size_t(c.y) * uv_stride + unsigned(c.x);
    uint8_t* second = planes + size_t(uv_stride) * ((h + 1) / 2) + size_t(c.y) * uv_stride + unsigned(c.x);
    // The texture's planes are in its format's order (IYUV: U then V; YV12: V then U), as given.
    const bool yv12 = t->pub.format == SDL_PIXELFORMAT_YV12;
    copy(first, uv_stride, yv12 ? v : u, yv12 ? v_pitch : u_pitch, c.w, c.h);
    copy(second, uv_stride, yv12 ? u : v, yv12 ? u_pitch : v_pitch, c.w, c.h);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Frames, scenes, batches

void Renderer2D::set_target(Texture2D* t) {
    if (t == target_) return;
    device_.run_recorded(); // (a 3D scene recorded for the display is run while the 2D draws there)
    flush();
    target_ = t;
}

void Renderer2D::ensure_scene() {
    begin_frame();
    const Surface* want = target_ ? &target_->surface : nullptr;
    if (device_.in_scene() && device_.scene_surface() == want) {
        if (!want) emit_pending_clear();
        return;
    }
    flush();
    device_.begin_scene(want);
    scene_state(want);
    if (!want) emit_pending_clear();
}

// The 2D's own state in a scene on `want` (null: the display), after a scene began or the 3D renderer drew in it.
void Renderer2D::scene_state(const Surface* want) {
    state_set_ = false;
    SceGxmContext* ctx = device_.context();
    sceGxmSetFrontDepthFunc(ctx, SCE_GXM_DEPTH_FUNC_ALWAYS);
    sceGxmSetFrontDepthWriteEnable(ctx, SCE_GXM_DEPTH_WRITE_DISABLED);
    sceGxmSetCullMode(ctx, SCE_GXM_CULL_NONE);
    // What the 3D renderer's scenes set (render/gxm/gpu3d.cpp), the 2D's own again: the whole surface, no stencil or bias.
    const float hw = float(want ? want->width : device_.options().width) * 0.5f;
    const float hh = float(want ? want->height : device_.options().height) * 0.5f;
    sceGxmSetViewport(ctx, hw, hw, hh, -hh, 0.5f, 0.5f);
    sceGxmSetRegionClip(ctx, SCE_GXM_REGION_CLIP_NONE, 0, 0, 0, 0);
    sceGxmSetFrontStencilFunc(ctx, SCE_GXM_STENCIL_FUNC_ALWAYS, SCE_GXM_STENCIL_OP_KEEP, SCE_GXM_STENCIL_OP_KEEP, SCE_GXM_STENCIL_OP_KEEP, 0, 0);
    sceGxmSetFrontDepthBias(ctx, 0, 0);
}

// A whole-screen 3D picture in the display's scene (Gpu3D::begin_display_scene): the scene open, what the 2D drew so far
// emitted under it. A clear still pending is dropped: the picture covers the buffer. False while the 2D draws into a
// texture. end_3d sets the 2D's state again in the same scene.
bool Renderer2D::begin_3d() {
    if (target_) return false;
    pending_clear_ = false;
    ensure_scene();
    flush();
    state_set_ = false;
    return true;
}

void Renderer2D::end_3d() { scene_state(nullptr); }

void Renderer2D::emit_pending_clear() {
    if (!pending_clear_ || target_) return;
    pending_clear_ = false; // (first: emit_clear's ensure_scene comes back here)
    emit_clear(clear_color_);
}

void Renderer2D::bind(const State& s) {
    SceGxmContext* ctx = device_.context();
    sceGxmSetVertexProgram(ctx, s.kind == kSprite ? sprite_vp_ : fill_vp_);
    sceGxmSetFragmentProgram(ctx, fragment_program(s.kind, s.blend));
    if (s.kind == kSprite && s.texture) {
        SceGxmTexture tex = s.texture->gxm;
        const auto filter = s.linear ? SCE_GXM_TEXTURE_FILTER_LINEAR : SCE_GXM_TEXTURE_FILTER_POINT;
        sceGxmTextureSetMinFilter(&tex, filter);
        sceGxmTextureSetMagFilter(&tex, filter);
        sceGxmTextureSetUAddrMode(&tex, s.wrap_u ? SCE_GXM_TEXTURE_ADDR_REPEAT : SCE_GXM_TEXTURE_ADDR_CLAMP);
        sceGxmTextureSetVAddrMode(&tex, s.wrap_v ? SCE_GXM_TEXTURE_ADDR_REPEAT : SCE_GXM_TEXTURE_ADDR_CLAMP);
        sceGxmSetFragmentTexture(ctx, 0, &tex);
    }
    state_set_ = true;
}

void Renderer2D::flush() {
    if (index_end_ == index_start_) return;
    if (!state_set_ || !(bound_ == state_)) bind(state_), bound_ = state_;
    SceGxmContext* ctx = device_.context();
    sceGxmSetVertexStream(ctx, 0, vertices_ + vertex_start_);
    sceGxmDraw(ctx, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, indices_ + index_start_, index_end_ - index_start_);
    ++device_.timing().draws_2d, device_.timing().vertices_2d += vertex_end_ - vertex_start_;
    vertex_start_ = vertex_end_;
    index_start_ = index_end_;
}

void Renderer2D::begin_draw(const State& s, unsigned vertex_count, unsigned index_count) {
    device_.run_recorded(); // (the 3D recorded before this draw goes under it)
    ensure_scene();
    const bool same = s == state_;
    const bool room = vertices_ && vertex_end_ + vertex_count <= vertex_cap_ && index_end_ + index_count <= index_cap_ &&
                      vertex_end_ - vertex_start_ + vertex_count <= 65535;
    if (!same || !room) flush();
    state_ = s;
    if (s.texture) s.texture->last_frame = device_.frame();
    if (room) return;
    // A new chunk of the frame's ring.
    const unsigned vc = std::max(vertex_count, kChunkVertices), ic = std::max(index_count, kChunkIndices);
    vertices_ = static_cast<Vertex*>(device_.frame_alloc(sizeof(Vertex) * vc, 16));
    indices_ = static_cast<uint16_t*>(device_.frame_alloc(sizeof(uint16_t) * ic, 16));
    if (!vertices_ || !indices_) {
        LOG_ERROR("gxm 2D: the frame's ring is full");
        vertices_ = nullptr, indices_ = nullptr;
        vertex_cap_ = index_cap_ = 0;
    } else {
        vertex_cap_ = vc, index_cap_ = ic;
    }
    vertex_start_ = vertex_end_ = index_start_ = index_end_ = 0;
}

void Renderer2D::append(const Point* points, unsigned count, const uint16_t* indices, unsigned index_count) {
    // (begin_draw has made room)
    if (!vertices_) return;
    const float sx = 2.0f / float(target_ ? target_->pub.w : int(device_.options().width));
    const float sy = 2.0f / float(target_ ? target_->pub.h : int(device_.options().height));
    const float us = state_.texture ? state_.texture->u_scale : 1.0f;
    const unsigned base = vertex_end_ - vertex_start_;
    Vertex* out = vertices_ + vertex_end_;
    for (unsigned i = 0; i < count; ++i) {
        const Point& p = points[i];
        out[i] = {p.x * sx - 1.0f, 1.0f - p.y * sy, p.u * us, p.v,
                  uint32_t(to_u8(p.r)) | uint32_t(to_u8(p.g)) << 8 | uint32_t(to_u8(p.b)) << 16 | uint32_t(to_u8(p.a)) << 24};
    }
    uint16_t* idx = indices_ + index_end_;
    for (unsigned i = 0; i < index_count; ++i) idx[i] = uint16_t(base + indices[i]);
    vertex_end_ += count;
    index_end_ += index_count;
}

// Triangles in target pixels, cut to the view's clip (or `whole`: the whole target, for clears).
void Renderer2D::emit_triangles(const State& s, const Point* points, unsigned point_count, const uint16_t* indices, unsigned index_count) {
    const SDL_Rect sc = whole_ ? SDL_Rect{0, 0, target_ ? target_->pub.w : int(device_.options().width),
                                          target_ ? target_->pub.h : int(device_.options().height)}
                               : view().pixel_scissor();
    if (sc.w <= 0 || sc.h <= 0) return;
    const SDL_FRect clip{float(sc.x), float(sc.y), float(sc.w), float(sc.h)};
    float x0 = points[0].x, x1 = x0, y0 = points[0].y, y1 = y0;
    for (unsigned i = 1; i < point_count; ++i) {
        x0 = std::min(x0, points[i].x), x1 = std::max(x1, points[i].x);
        y0 = std::min(y0, points[i].y), y1 = std::max(y1, points[i].y);
    }
    if (x1 <= clip.x || y1 <= clip.y || x0 >= clip.x + clip.w || y0 >= clip.y + clip.h) return; // all outside
    if (x0 >= clip.x && y0 >= clip.y && x1 <= clip.x + clip.w && y1 <= clip.y + clip.h) { // all inside
        begin_draw(s, point_count, index_count);
        append(points, point_count, indices, index_count);
        return;
    }
    // Some of it crosses the clip. Many triangles (a mesh with a corner off the screen): their points go in once, and
    // the triangles follow in their order, those inside by their indices and those across the edge as their cut pieces.
    // Worth it when most points are used; a few triangles, or a mesh mostly outside, go one by one below.
    enum : uint8_t { kOut, kIn, kAcross };
    const auto where = [&](const Point& a, const Point& b, const Point& c) -> uint8_t {
        const float tx0 = std::min({a.x, b.x, c.x}), tx1 = std::max({a.x, b.x, c.x});
        const float ty0 = std::min({a.y, b.y, c.y}), ty1 = std::max({a.y, b.y, c.y});
        if (tx1 <= clip.x || ty1 <= clip.y || tx0 >= clip.x + clip.w || ty0 >= clip.y + clip.h) return kOut;
        return tx0 >= clip.x && ty0 >= clip.y && tx1 <= clip.x + clip.w && ty1 <= clip.y + clip.h ? kIn : kAcross;
    };
    if (index_count >= 48) {
        triangle_where_.resize(index_count / 3);
        unsigned in = 0, across = 0;
        for (unsigned i = 0; i + 2 < index_count; i += 3) {
            const uint8_t w = where(points[indices[i]], points[indices[i + 1]], points[indices[i + 2]]);
            triangle_where_[i / 3] = w;
            in += w == kIn, across += w == kAcross;
        }
        if (in + across == 0) return;
        const unsigned vertex_count = point_count + 7 * across, out_indices = 3 * in + 15 * across;
        if (6 * in >= point_count && vertex_count <= 65535) {
            begin_draw(s, vertex_count, out_indices);
            if (!vertices_) return;
            const unsigned base = vertex_end_ - vertex_start_;
            append(points, point_count, nullptr, 0);
            for (unsigned i = 0; i + 2 < index_count; i += 3) {
                const uint8_t w = triangle_where_[i / 3];
                if (w == kIn) {
                    uint16_t* idx = indices_ + index_end_;
                    for (unsigned k = 0; k < 3; ++k) idx[k] = uint16_t(base + indices[i + k]);
                    index_end_ += 3;
                } else if (w == kAcross) {
                    emit_clipped_triangle(points[indices[i]], points[indices[i + 1]], points[indices[i + 2]], clip);
                }
            }
            return;
        }
    }
    for (unsigned i = 0; i + 2 < index_count; i += 3) {
        const Point& a = points[indices[i]];
        const Point& b = points[indices[i + 1]];
        const Point& c = points[indices[i + 2]];
        const float tx0 = std::min({a.x, b.x, c.x}), tx1 = std::max({a.x, b.x, c.x});
        const float ty0 = std::min({a.y, b.y, c.y}), ty1 = std::max({a.y, b.y, c.y});
        if (tx1 <= clip.x || ty1 <= clip.y || tx0 >= clip.x + clip.w || ty0 >= clip.y + clip.h) continue;
        if (tx0 >= clip.x && ty0 >= clip.y && tx1 <= clip.x + clip.w && ty1 <= clip.y + clip.h) {
            static constexpr uint16_t tri[3] = {0, 1, 2};
            const Point p[3] = {a, b, c};
            begin_draw(s, 3, 3);
            append(p, 3, tri, 3);
            continue;
        }
        begin_draw(s, 7, 15);
        emit_clipped_triangle(a, b, c, clip);
    }
}

// Sutherland-Hodgman against the clip's four edges, every attribute interpolated: exact for 2D's affine mapping.
void Renderer2D::emit_clipped_triangle(const Point& a, const Point& b, const Point& c, const SDL_FRect& clip) {
    const unsigned count = clip_triangle(a, b, c, clip);
    if (count < 3) return;
    uint16_t fan[15];
    unsigned n = 0;
    for (unsigned i = 1; i + 1 < count && n + 3 <= 15; ++i) fan[n++] = 0, fan[n++] = uint16_t(i), fan[n++] = uint16_t(i + 1);
    append(clip_in_.data(), count, fan, n);
}

// The triangle's part inside `clip` as a convex polygon in clip_in_ (seven corners at most); its corners' count.
unsigned Renderer2D::clip_triangle(const Point& a, const Point& b, const Point& c, const SDL_FRect& clip) {
    clip_in_.assign({a, b, c});
    const auto lerp = [](const Point& p, const Point& q, float t) {
        return Point{p.x + (q.x - p.x) * t, p.y + (q.y - p.y) * t, p.u + (q.u - p.u) * t, p.v + (q.v - p.v) * t,
                     p.r + (q.r - p.r) * t, p.g + (q.g - p.g) * t, p.b + (q.b - p.b) * t, p.a + (q.a - p.a) * t};
    };
    const float edges[4] = {clip.x, clip.y, clip.x + clip.w, clip.y + clip.h};
    for (int e = 0; e < 4 && !clip_in_.empty(); ++e) {
        const auto dist = [&](const Point& p) { // positive inside
            switch (e) {
            case 0: return p.x - edges[0];
            case 1: return p.y - edges[1];
            case 2: return edges[2] - p.x;
            default: return edges[3] - p.y;
            }
        };
        clip_out_.clear();
        for (size_t i = 0; i < clip_in_.size(); ++i) {
            const Point& p = clip_in_[i];
            const Point& q = clip_in_[(i + 1) % clip_in_.size()];
            const float dp = dist(p), dq = dist(q);
            if (dp >= 0) clip_out_.push_back(p);
            if ((dp >= 0) != (dq >= 0)) clip_out_.push_back(lerp(p, q, dp / (dp - dq)));
        }
        clip_in_.swap(clip_out_);
    }
    return unsigned(std::min<size_t>(clip_in_.size(), 7));
}

void Renderer2D::emit_quad(const State& s, const Point quad[4]) { // corners: top left, top right, bottom left, bottom right
    static constexpr uint16_t idx[6] = {0, 1, 2, 2, 1, 3};
    emit_triangles(s, quad, 4, idx, 6);
}

Renderer2D::Point Renderer2D::to_point(float x, float y, float u, float v, const SDL_FColor& c) const {
    const RenderView& vw = const_cast<Renderer2D*>(this)->view();
    return {vw.to_pixel_x(x), vw.to_pixel_y(y), u, v, c.r, c.g, c.b, c.a};
}

Renderer2D::State Renderer2D::texture_state(Texture2D* t, bool wrap_u, bool wrap_v, SDL_BlendMode blend) const {
    State s;
    s.kind = kSprite;
    s.texture = t;
    s.blend = blend;
    s.linear = t->scale != SDL_SCALEMODE_NEAREST;
    s.wrap_u = wrap_u, s.wrap_v = wrap_v;
    return s;
}

// ---------------------------------------------------------------------------------------------------------------------
// Drawing

void Renderer2D::clear() {
    device_.run_recorded();
    if (!target_) { // (emit_pending_clear; a later clear covers it)
        pending_clear_ = true, clear_color_ = draw_color;
        if (device_.in_scene() && !device_.scene_surface()) emit_pending_clear(); // (a scene on it already open: in its order)
        return;
    }
    emit_clear(draw_color);
}

void Renderer2D::emit_clear(const SDL_FColor& c) {
    const float w = float(target_ ? target_->pub.w : int(device_.options().width));
    const float h = float(target_ ? target_->pub.h : int(device_.options().height));
    const Point q[4] = {{0, 0, 0, 0, c.r, c.g, c.b, c.a}, {w, 0, 0, 0, c.r, c.g, c.b, c.a}, {0, h, 0, 0, c.r, c.g, c.b, c.a},
                        {w, h, 0, 0, c.r, c.g, c.b, c.a}};
    State s;
    s.kind = kFill;
    s.blend = SDL_BLENDMODE_NONE;
    whole_ = true;
    emit_quad(s, q);
    whole_ = false;
}

void Renderer2D::fill_rects(const SDL_FRect* rects, int count) {
    State s;
    s.kind = kFill;
    s.blend = draw_blend;
    const SDL_Rect vp = view().viewport();
    const SDL_FRect whole{0, 0, float(vp.w), float(vp.h)};
    for (int i = 0; i < count; ++i) {
        const SDL_FRect& r = rects ? rects[i] : whole;
        const Point q[4] = {to_point(r.x, r.y, 0, 0, draw_color), to_point(r.x + r.w, r.y, 0, 0, draw_color),
                            to_point(r.x, r.y + r.h, 0, 0, draw_color), to_point(r.x + r.w, r.y + r.h, 0, 0, draw_color)};
        emit_quad(s, q);
    }
}

void Renderer2D::rect_outline(const SDL_FRect& r) {
    if (r.w <= 0 || r.h <= 0) return;
    const float t = 1.0f;
    const SDL_FRect sides[4] = {{r.x, r.y, r.w, t}, {r.x, r.y + r.h - t, r.w, t}, {r.x, r.y + t, t, r.h - 2 * t}, {r.x + r.w - t, r.y + t, t, r.h - 2 * t}};
    fill_rects(sides, r.h > 2 * t ? 4 : 2);
}

void Renderer2D::lines(const SDL_FPoint* points, int count) {
    State s;
    s.kind = kFill;
    s.blend = draw_blend;
    const RenderView& vw = view();
    const float thick = std::max(1.0f, std::max(vw.current_scale.x, vw.current_scale.y));
    const SDL_FColor& c = draw_color;
    for (int i = 0; i + 1 < count; ++i) {
        const float ax = vw.to_pixel_x(points[i].x), ay = vw.to_pixel_y(points[i].y);
        const float bx = vw.to_pixel_x(points[i + 1].x), by = vw.to_pixel_y(points[i + 1].y);
        float dx = bx - ax, dy = by - ay;
        const float len = std::sqrt(dx * dx + dy * dy);
        if (len < 1e-4f) dx = 1, dy = 0;
        else dx /= len, dy /= len;
        const float h = thick * 0.5f, nx = -dy * h, ny = dx * h;
        // Half a pixel past each end, so the end points are drawn as SDL draws them.
        const float sx = ax - dx * h + 0.5f, sy = ay - dy * h + 0.5f, ex = bx + dx * h + 0.5f, ey = by + dy * h + 0.5f;
        const Point q[4] = {{sx + nx, sy + ny, 0, 0, c.r, c.g, c.b, c.a}, {ex + nx, ey + ny, 0, 0, c.r, c.g, c.b, c.a},
                            {sx - nx, sy - ny, 0, 0, c.r, c.g, c.b, c.a}, {ex - nx, ey - ny, 0, 0, c.r, c.g, c.b, c.a}};
        emit_quad(s, q);
    }
}

void Renderer2D::texture(Texture2D* t, const SDL_FRect* src, const SDL_FRect* dst, double angle, const SDL_FPoint* center, SDL_FlipMode flip) {
    clear_blank(t);
    SDL_FRect s{0, 0, float(t->pub.w), float(t->pub.h)};
    if (src && !SDL_GetRectIntersectionFloat(src, &s, &s)) return;
    SDL_FRect d;
    if (dst) {
        d = *dst;
    } else {
        const SDL_Rect vp = view().viewport();
        d = {0, 0, float(vp.w), float(vp.h)};
    }
    float u0 = s.x / float(t->pub.w), u1 = (s.x + s.w) / float(t->pub.w);
    float v0 = s.y / float(t->pub.h), v1 = (s.y + s.h) / float(t->pub.h);
    if (flip & SDL_FLIP_HORIZONTAL) std::swap(u0, u1);
    if (flip & SDL_FLIP_VERTICAL) std::swap(v0, v1);
    const SDL_FColor& c = t->color;
    Point q[4];
    if (angle == 0.0) {
        q[0] = to_point(d.x, d.y, u0, v0, c);
        q[1] = to_point(d.x + d.w, d.y, u1, v0, c);
        q[2] = to_point(d.x, d.y + d.h, u0, v1, c);
        q[3] = to_point(d.x + d.w, d.y + d.h, u1, v1, c);
    } else {
        const SDL_FPoint ctr = center ? *center : SDL_FPoint{d.w / 2, d.h / 2};
        const float cx = d.x + ctr.x, cy = d.y + ctr.y;
        const double rad = angle * SDL_PI_D / 180.0;
        const float sn = float(std::sin(rad)), cs = float(std::cos(rad));
        const float minx = -ctr.x, maxx = d.w - ctr.x, miny = -ctr.y, maxy = d.h - ctr.y;
        const auto at = [&](float x, float y, float u, float v) { return to_point(cs * x - sn * y + cx, sn * x + cs * y + cy, u, v, c); };
        q[0] = at(minx, miny, u0, v0);
        q[1] = at(maxx, miny, u1, v0);
        q[2] = at(minx, maxy, u0, v1);
        q[3] = at(maxx, maxy, u1, v1);
    }
    emit_quad(texture_state(t, false, false, t->blend), q);
}

void Renderer2D::geometry(Texture2D* t, const SDL_Vertex* vertices, int vertex_count, const int* indices, int index_count) {
    if (vertex_count < 3) return;
    if (t) clear_blank(t);
    State s;
    if (t) {
        // SDL's address modes: auto wraps only if a coordinate leaves [0, 1]; textures not a power of two clamp.
        bool wrap_u = address_u == SDL_TEXTURE_ADDRESS_WRAP, wrap_v = address_v == SDL_TEXTURE_ADDRESS_WRAP;
        if (address_u == SDL_TEXTURE_ADDRESS_AUTO || address_v == SDL_TEXTURE_ADDRESS_AUTO) {
            bool out_u = false, out_v = false;
            for (int i = 0; i < vertex_count; ++i) {
                const SDL_FPoint& uv = vertices[i].tex_coord;
                out_u |= uv.x < 0 || uv.x > 1;
                out_v |= uv.y < 0 || uv.y > 1;
            }
            if (address_u == SDL_TEXTURE_ADDRESS_AUTO) wrap_u = out_u;
            if (address_v == SDL_TEXTURE_ADDRESS_AUTO) wrap_v = out_v;
        }
        if (!pot(t->pub.w)) wrap_u = false;
        if (!pot(t->pub.h)) wrap_v = false;
        s = texture_state(t, wrap_u, wrap_v, t->blend);
    } else {
        s.kind = kFill;
        s.blend = draw_blend;
    }
    const RenderView& vw = view();
    const auto point = [&](const SDL_Vertex& v) {
        return Point{vw.to_pixel_x(v.position.x), vw.to_pixel_y(v.position.y), v.tex_coord.x, v.tex_coord.y, v.color.r, v.color.g, v.color.b, v.color.a};
    };
    const int count = indices ? index_count : vertex_count;
    if (vertex_count <= 65535) {
        geometry_points_.resize(size_t(vertex_count));
        for (int i = 0; i < vertex_count; ++i) geometry_points_[size_t(i)] = point(vertices[i]);
        geometry_indices_.resize(size_t(count - count % 3));
        for (size_t i = 0; i < geometry_indices_.size(); ++i) geometry_indices_[i] = uint16_t(indices ? indices[i] : int(i));
        // Whole while it is a few chunks' worth (the race's lamp glows: some 4,000 vertices under 14,000 indices, which
        // in pieces were copied out vertex by index): begin_draw takes a chunk of its size.
        if (geometry_indices_.size() <= 4 * kChunkIndices) {
            emit_triangles(s, geometry_points_.data(), unsigned(geometry_points_.size()), geometry_indices_.data(),
                           unsigned(geometry_indices_.size()));
            return;
        }
        // In pieces the ring's chunks hold.
        for (size_t at = 0; at < geometry_indices_.size(); at += kChunkIndices - kChunkIndices % 3) {
            const size_t n = std::min<size_t>(kChunkIndices - kChunkIndices % 3, geometry_indices_.size() - at);
            if (at == 0 && n == geometry_indices_.size()) {
                emit_triangles(s, geometry_points_.data(), unsigned(geometry_points_.size()), geometry_indices_.data(), unsigned(n));
            } else { // each piece with only its own vertices
                piece_points_.clear(), piece_indices_.clear();
                for (size_t i = 0; i < n; ++i) {
                    piece_points_.push_back(geometry_points_[geometry_indices_[at + i]]);
                    piece_indices_.push_back(uint16_t(i));
                }
                emit_triangles(s, piece_points_.data(), unsigned(piece_points_.size()), piece_indices_.data(), unsigned(n));
            }
        }
        return;
    }
    // More vertices than 16-bit indices reach: triangle by triangle.
    static constexpr uint16_t tri[3] = {0, 1, 2};
    for (int i = 0; i + 2 < count; i += 3) {
        const Point p[3] = {point(vertices[indices ? indices[i] : i]), point(vertices[indices ? indices[i + 1] : i + 1]),
                            point(vertices[indices ? indices[i + 2] : i + 2])};
        emit_triangles(s, p, 3, tri, 3);
    }
}

// geometry()'s draw made ready ahead (renderer2d.h): the same state, the same vertices (the view's and append's arithmetic
// in the same order), the triangles in the same order, those across the clip cut by the same steps.
bool Renderer2D::make_ready(Ready& out, Texture2D* t, SDL_BlendMode blend, unsigned passes, const ReadySource& src) {
    out = {};
    if (src.count < 3 || src.index_count < 3 || !passes) return true;
    if (src.count > 65535 || whole_) return false;
    begin_frame(); // (the frame's memory is taken below)
    const int tw = target_ ? target_->pub.w : int(device_.options().width), th = target_ ? target_->pub.h : int(device_.options().height);
    const SDL_Rect sc = view().pixel_scissor();
    if (sc.w <= 0 || sc.h <= 0) return true;
    const SDL_FRect clip{float(sc.x), float(sc.y), float(sc.w), float(sc.h)};
    // The clip's edges cut at here: all, or (ready_gpu_clips) those inside the target, the GPU clipping at the target's own.
    const bool all = !ready_gpu_clips;
    const bool in_left = all || sc.x > 0, in_top = all || sc.y > 0, in_right = all || sc.x + sc.w < tw, in_bottom = all || sc.y + sc.h < th;
    const bool inner = in_left || in_top || in_right || in_bottom;
    const float x0 = clip.x, y0 = clip.y, x1 = clip.x + clip.w, y1 = clip.y + clip.h;
    const RenderView& vw = view();
    const auto at = [&](const float* first, unsigned i) { return reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(first) + src.stride * i); };
    // The vertices in target pixels, and each against those edges; SDL's address modes as geometry() finds them.
    const bool auto_u = t && address_u == SDL_TEXTURE_ADDRESS_AUTO, auto_v = t && address_v == SDL_TEXTURE_ADDRESS_AUTO;
    bool out_u = false, out_v = false;
    ready_xy_.resize(size_t(src.count) * 2);
    if (inner) ready_code_.resize(src.count);
    for (unsigned i = 0; i < src.count; ++i) {
        const float* p = at(src.xy, i);
        const float x = vw.to_pixel_x(p[0]), y = vw.to_pixel_y(p[1]);
        ready_xy_[2 * i] = x, ready_xy_[2 * i + 1] = y;
        if (inner)
            ready_code_[i] = uint8_t((in_left && x < x0 ? 1 : 0) | (in_top && y < y0 ? 2 : 0) | (in_right && x > x1 ? 4 : 0) |
                                     (in_bottom && y > y1 ? 8 : 0));
        if (auto_u || auto_v) {
            const float* uv = at(src.uv, i);
            out_u |= uv[0] < 0 || uv[0] > 1;
            out_v |= uv[1] < 0 || uv[1] > 1;
        }
    }
    const unsigned triangles = src.index_count / 3;
    const auto index = [&](unsigned i) { return src.indices[i] - src.index_base; };
    // Each triangle against those edges: beyond one of them (not drawn), across one (cut below), or neither.
    enum : uint8_t { kOut, kIn, kAcross };
    unsigned in = triangles, across = 0;
    if (inner) {
        triangle_where_.resize(triangles);
        in = 0;
        for (unsigned k = 0; k < triangles; ++k) {
            const uint32_t a = index(3 * k), b = index(3 * k + 1), c = index(3 * k + 2);
            if (a >= src.count || b >= src.count || c >= src.count) return false;
            const uint8_t ca = ready_code_[a], cb = ready_code_[b], cc = ready_code_[c];
            const uint8_t w = (ca & cb & cc) ? kOut : (ca | cb | cc) ? kAcross : kIn;
            triangle_where_[k] = w;
            in += w == kIn, across += w == kAcross;
        }
        if (in + across == 0) return true;
    } else {
        for (unsigned i = 0; i < 3 * triangles; ++i)
            if (index(i) >= src.count) return false;
    }
    const unsigned vertex_count = src.count + 7 * across, index_count = 3 * in + 15 * across;
    if (vertex_count > 65535) return false;
    if (t) clear_blank(t);
    auto* const v = static_cast<Vertex*>(device_.frame_alloc(sizeof(Vertex) * vertex_count, 16));
    auto* const idx = v ? static_cast<uint16_t*>(device_.frame_alloc(sizeof(uint16_t) * index_count, 16)) : nullptr;
    if (!idx) return false;
    const float sx = 2.0f / float(tw), sy = 2.0f / float(th);
    const float us = t ? t->u_scale : 1.0f;
    const auto vertex = [&](const Point& p) {
        return Vertex{p.x * sx - 1.0f, 1.0f - p.y * sy, p.u * us, p.v,
                      uint32_t(to_u8(p.r)) | uint32_t(to_u8(p.g)) << 8 | uint32_t(to_u8(p.b)) << 16 | uint32_t(to_u8(p.a)) << 24};
    };
    const auto point = [&](unsigned i) {
        const float* uv = at(src.uv, i);
        const float* c = at(src.rgba, i);
        return Point{ready_xy_[2 * i], ready_xy_[2 * i + 1], uv[0], uv[1], c[0], c[1], c[2], c[3]};
    };
    for (unsigned i = 0; i < src.count; ++i) v[i] = vertex(point(i));
    unsigned vn = src.count, ni = 0;
    if (!inner) {
        for (unsigned i = 0; i < 3 * triangles; ++i) idx[i] = uint16_t(index(i));
        ni = 3 * triangles;
    } else {
        for (unsigned k = 0; k < triangles; ++k) {
            const uint8_t w = triangle_where_[k];
            if (w == kIn) {
                for (unsigned j = 0; j < 3; ++j) idx[ni++] = uint16_t(index(3 * k + j));
            } else if (w == kAcross) {
                const unsigned count = clip_triangle(point(index(3 * k)), point(index(3 * k + 1)), point(index(3 * k + 2)), clip);
                if (count < 3) continue;
                for (unsigned j = 0; j < count; ++j) v[vn + j] = vertex(clip_in_[j]);
                for (unsigned j = 1; j + 1 < count; ++j) idx[ni++] = uint16_t(vn), idx[ni++] = uint16_t(vn + j), idx[ni++] = uint16_t(vn + j + 1);
                vn += count;
            }
        }
    }
    if (!ni) return true;
    out.vertices = v, out.indices = idx, out.vertex_count = vn, out.index_count = ni;
    out.blend = blend, out.passes = passes;
    if (t) {
        out.texture = t;
        bool wrap_u = address_u == SDL_TEXTURE_ADDRESS_WRAP, wrap_v = address_v == SDL_TEXTURE_ADDRESS_WRAP;
        if (auto_u) wrap_u = out_u;
        if (auto_v) wrap_v = out_v;
        out.wrap_u = wrap_u && pot(t->pub.w), out.wrap_v = wrap_v && pot(t->pub.h);
    }
    return true;
}

void Renderer2D::draw_ready(const Ready& r) {
    if (!r.vertices || !r.indices || !r.index_count) return;
    device_.run_recorded(); // (as begin_draw)
    ensure_scene();
    flush(); // (what is batched goes under it)
    State s;
    if (r.texture) {
        s = texture_state(r.texture, r.wrap_u, r.wrap_v, r.blend);
        r.texture->last_frame = device_.frame();
    } else {
        s.kind = kFill;
        s.blend = r.blend;
    }
    if (!state_set_ || !(bound_ == s)) bind(s), bound_ = s;
    SceGxmContext* ctx = device_.context();
    sceGxmSetVertexStream(ctx, 0, r.vertices);
    for (unsigned p = 0; p < r.passes; ++p) {
        sceGxmDraw(ctx, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U16, r.indices, r.index_count);
        ++device_.timing().draws_2d;
    }
    device_.timing().vertices_2d += r.vertex_count;
}

SDL_Surface* Renderer2D::read_pixels(const SDL_Rect* rect) {
    SDL_Rect r = view().pixel_viewport;
    if (rect && !SDL_GetRectIntersection(rect, &r, &r)) {
        SDL_SetError("Can't read outside the current viewport");
        return nullptr;
    }
    const SDL_Rect whole{0, 0, target_ ? target_->pub.w : int(device_.options().width), target_ ? target_->pub.h : int(device_.options().height)};
    if (!SDL_GetRectIntersection(&r, &whole, &r)) return nullptr;
    device_.run_recorded();
    if (!target_ && pending_clear_) ensure_scene(); // (the clear drawn)
    flush();
    device_.finish();
    SDL_Surface* out = SDL_CreateSurface(r.w, r.h, SDL_PIXELFORMAT_RGBA32);
    if (!out) return nullptr;
    const uint8_t* base = target_ ? target_->data : static_cast<const uint8_t*>(device_.back_buffer());
    const size_t stride = target_ ? target_->stride : size_t(device_.back_buffer_stride()) * 4;
    for (int y = 0; y < r.h; ++y)
        std::memcpy(static_cast<uint8_t*>(out->pixels) + size_t(y) * unsigned(out->pitch), base + size_t(r.y + y) * stride + size_t(r.x) * 4,
                    size_t(r.w) * 4);
    // The display's buffer is opaque whatever its alpha bytes hold (the display does not read them): a 3D picture drawn
    // straight into its scene (Gpu3D::begin_display_scene) leaves the scene's own alpha there (a texel's reflectivity, the
    // frame alpha), which a saved shot would carry as transparency. A target texture's alpha is its own.
    if (!target_) {
        for (int y = 0; y < r.h; ++y) {
            uint8_t* row = static_cast<uint8_t*>(out->pixels) + size_t(y) * unsigned(out->pitch);
            for (int x = 0; x < r.w; ++x) row[size_t(x) * 4 + 3] = 255;
        }
    }
    return out;
}

void Renderer2D::present() {
    device_.run_recorded();
    if (pending_clear_) { // (the clear drawn)
        Texture2D* target = target_;
        target_ = nullptr;
        ensure_scene();
        target_ = target;
    }
    if (!device_.in_frame()) ensure_scene();
    flush();
    if (device_.scenes_this_frame() > max_scenes_) {
        max_scenes_ = device_.scenes_this_frame();
        if (max_scenes_ > 4) LOG_INFO("gxm 2D: %u scenes in a frame", max_scenes_);
    }
    device_.end_frame();
    vertices_ = nullptr, indices_ = nullptr;
    vertex_cap_ = index_cap_ = vertex_start_ = vertex_end_ = index_start_ = index_end_ = 0;
    state_set_ = false;
}

} // namespace gt3r::render::gxm

#endif
