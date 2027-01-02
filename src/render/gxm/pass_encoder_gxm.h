#pragma once
// View3D::encode's calls on the Vita's GXM device (render/pass_encoder.h has the desktop's, on SDL_GPU): the same state,
// set on the 2D renderer's context inside a 3D scene (gxm::Gpu3D::begin_scene).
#if defined(__vita__)
#include "base/log.h"
#include "render/gxm/gpu3d.h"
#include "render/gxm/recorder.h"
#include "render/view3d_internal.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace gt3r::render {

// What the intent programs (gxm::Gpu3D::intent) read in place of View3D's blocks: what a draw's uniforms decide, computed
// here once a draw. (psp2cgc runs a choice among uniforms in every pixel.)
namespace gxm_intent {

using view3d_internal::FastFragmentUniforms;
using view3d_internal::FragmentUniforms;
using view3d_internal::VertexLighting;

// model_intent_f.cg's IntentFragment (its account there). The last four rows: the programs with a texture region only.
struct Fragment {
    float fog[4], scale[4], offs[4], test[4];
    float lo[4], hi[4], inset[4], size[4];
};
constexpr u32 kFragmentBytes = 64, kFragmentRegionBytes = 128;

// The alpha test of params.x (discard alpha <= x; x >= 2: keep only alpha <= x - 2; x < 0: none; alpha-to-coverage's
// x + 4 and x + 8 are the plain test here) as alpha out[0] + out[1] >= 0. A quarter of an 8-bit step puts a texel at the
// reference on the GS's side whatever the rounding.
inline void alpha_test(float x, float* out) {
    const float margin = 1.0f / 1024.0f;
    if (x >= 8.0f) x -= 8.0f;
    else if (x >= 4.0f) x -= 4.0f;
    if (x < 0.0f) out[0] = 0.0f, out[1] = 1.0f;
    else if (x < 2.0f) out[0] = 1.0f, out[1] = -(x + margin);
    else out[0] = -1.0f, out[1] = x - 2.0f + margin;
}

// The texture region `r` (min u, min v, max u, max v; an axis with max <= min: none) of a w x h texture, as model_f.cg's
// region_uv bounds it: an edge inside the texture comes in by half a texel of the mip level, never past the region's
// middle (or its other edge, where that one is the texture's). False without a region on either axis.
inline bool region(const float* r, float w, float h, bool mips, Fragment& o) {
    const float size[2] = {std::max(w, 1.0f), std::max(h, 1.0f)};
    bool any = false;
    for (int i = 0; i < 2; ++i) {
        const float a = r[i], b = r[2 + i];
        const bool on = b > a, lo_in = a > 0.0f, hi_in = b < 1.0f;
        const float mid = 0.5f * (a + b);
        o.lo[i] = on ? a : -1e30f, o.lo[2 + i] = on ? (lo_in ? (hi_in ? mid : b) : a) : -1e30f;
        o.hi[i] = on ? b : 1e30f, o.hi[2 + i] = on ? (hi_in ? (lo_in ? mid : a) : b) : 1e30f;
        o.inset[i] = on && lo_in ? 1.0f / size[i] : 0.0f, o.inset[2 + i] = on && hi_in ? 1.0f / size[i] : 0.0f;
        o.size[i] = mips ? size[i] : 0.0f, o.size[2 + i] = 0.0f;
        any = any || on;
    }
    return any;
}

// FastFragmentUniforms (its first `size` bytes: 48, or 80 with the region). Returns the block's bytes.
inline u32 fragment(const FastFragmentUniforms& u, u32 size, Fragment& o) {
    const float on = u.fog_color[3] > 0.0f ? 1.0f : 0.0f;
    for (int i = 0; i < 3; ++i) o.fog[i] = u.fog_color[i] * (1.0f / 255.0f), o.scale[i] = 255.0f * u.picture[0];
    o.fog[3] = on, o.scale[3] = 1.0f;
    o.offs[0] = u.picture[1], o.offs[1] = 0.0f, o.offs[2] = 1.0f - on, o.offs[3] = 0.0f;
    alpha_test(u.params[0], o.test);
    o.test[2] = 0.0f, o.test[3] = 1.0f;
    if (size <= 48) return kFragmentBytes;
    region(u.uv_region, u.tex_size[0], u.tex_size[1], u.picture[2] >= 0.5f, o);
    return kFragmentRegionBytes;
}

// FragmentUniforms, for the Plain, Opaque and Filter stages' programs and the reflection's (params.w 3), its texture
// tex_w x tex_h. `has_region`: the draw has a texture region. Returns the block's bytes.
inline u32 fragment(const FragmentUniforms& u, float tex_w, float tex_h, bool& has_region, Fragment& o) {
    const bool env = u.params[3] > 2.5f, sheen = u.params[3] > 1.5f && !env;
    const float on = u.fog_color[3] > 0.0f ? 1.0f : 0.0f;
    const float picture = 1.0f + u.picture[0];
    // (The sheen and the reflection are fogged to black, and take no tint: model_f.cg.)
    for (int i = 0; i < 3; ++i) {
        o.fog[i] = sheen || env ? 0.0f : u.fog_color[i];
        o.scale[i] = (sheen || env ? 1.0f : u.tint[i]) * picture;
    }
    o.fog[3] = on;
    o.offs[0] = u.picture[1], o.offs[2] = 1.0f - on;
    has_region = false;
    if (env) {
        // x: the alpha under which the pass below failed (none: under every alpha); y, z: with the inverse test only
        // those pixels; w: TEST.DATE drops a pixel at full alpha.
        const bool inverse = u.params[0] >= 2.0f;
        o.scale[3] = u.tint[3];
        o.offs[1] = 0.0f, o.offs[3] = u.env_c1[3];
        o.test[0] = u.params[0] - (inverse ? 2.0f : 0.0f) + 1.0f / 1024.0f;
        o.test[1] = inverse ? 1.0f : 0.0f, o.test[2] = inverse ? -0.5f : 1.0f;
        o.test[3] = u.output[3] > 0.5f ? 254.5f / 255.0f : 4.0f;
        return kFragmentBytes;
    }
    const bool a1 = u.grade2[3] > 0.5f && !sheen; // (the alpha written as 1)
    o.scale[3] = a1 ? 0.0f : sheen ? 1.0f : u.tint[3];
    o.offs[1] = a1 ? 1.0f : 0.0f, o.offs[3] = 0.0f;
    if (sheen) o.test[0] = 0.0f, o.test[1] = 1.0f;
    else alpha_test(u.params[0], o.test);
    // DrawItem::fade: the share z of the pixels drawn (noise < z), or with z < 0 all but the share 1 + z.
    const float z = u.wheel_blur[2];
    o.test[2] = z > 0.0f ? -1.0f : z < 0.0f ? 1.0f : 0.0f;
    o.test[3] = z > 0.0f ? z : z < 0.0f ? -1.0f - z : 1.0f;
    has_region = region(u.uv_region, tex_w, tex_h, u.picture[2] >= 0.5f, o);
    return has_region ? kFragmentRegionBytes : kFragmentBytes;
}

// model_frag_i_wheel's block: Fragment's first four rows, then the spin blur's (model_intent_f.cg's WHEEL).
struct FragmentWheel {
    float fog[4], scale[4], offs[4], test[4];
    float taps[8][4], blur[4];
};

// Whether the Model stage's draw with these uniforms, in a pipeline that writes no colour, is model_frag_i_mask's: the
// texel's alpha times the vertex's against the alpha test, DrawItem::fade and the far plane, as model_f.cg's shade()
// tests them after its special passes (params.w: a flat colour, the sheen, a reflection, a sphere map, the haze's copy).
inline bool mask_draw(const FragmentUniforms& u) { return u.params[3] < 0.5f; }

// Whether the Fx stage's draw is model_frag_i_wheel's: a wheel face's spin blur (DrawItem::wheel_blur 2) or an
// untextured primitive of its item (wheel_blur.x 0: the white texture), unlit or lit per vertex by a GT3 material, with
// none of the special passes, the GS's filter (output.z) or the gradient's environment (params.z, lit draws only).
inline bool wheel_draw(const FragmentUniforms& u) {
    const bool unlit = u.params[1] > 0.5f;
    return u.params[3] < 0.5f && u.output[2] < 0.5f && (u.wheel_blur[0] > 1.5f || u.wheel_blur[0] < 0.5f) &&
           (unlit || (u.mat_ambient[3] > 0.5f && u.params[2] == 0.0f));
}

// model_frag_i_wheel's block of a draw wheel_draw allows: `f` its Fragment (fragment() below), and the sixteen copies'
// turns, every sum of a subset of wheel_steps' four angles (model_f.cg's rim_turn), as cosines and sines.
inline void wheel(const FragmentUniforms& u, const Fragment& f, FragmentWheel& o) {
    std::memcpy(&o, &f, kFragmentBytes);
    const bool blurred = u.wheel_blur[0] > 1.5f;
    for (int k = 0; k < 16; ++k) {
        float a = 0.0f;
        for (int b = 0; b < 4; ++b)
            if (blurred && (k >> b & 1)) a += u.wheel_steps[b];
        o.taps[k / 2][2 * (k & 1)] = std::cos(a), o.taps[k / 2][2 * (k & 1) + 1] = std::sin(a);
    }
    o.blur[0] = blurred ? u.wheel_blur[1] : 0.0f, o.blur[1] = o.blur[2] = o.blur[3] = 0.0f;
}

// model_v.cg's IntentLights: GT3's lights (VertexLighting::eye_dir.w 1) as model_vert_i_lights sums them, a row a
// component with the four lights across.
struct Lights {
    float base[4];
    float l[3][4], d[3][4], h[3][4], s[3][4];
    float pick[4];
};

// False when the material has no specular term (model_vert_i_lights_flat draws it).
inline bool lights(const VertexLighting& v, Lights& o) {
    auto unit = [](float* a) {
        const float n = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        const float k = n > 1e-6f ? 1.0f / n : 0.0f;
        a[0] *= k, a[1] *= k, a[2] *= k;
    };
    float eye[3] = {v.eye_dir[0], v.eye_dir[1], v.eye_dir[2]};
    unit(eye);
    const float scale = v.mat_diffuse[3], e = v.mat_specular[3];
    for (int c = 0; c < 3; ++c) o.base[c] = (v.mat_emission[c] + v.light_ambient[c] * v.mat_ambient[c]) * scale;
    o.base[3] = v.mat_emission[3];
    bool specular = false;
    for (int i = 0; i < 4; ++i) {
        const bool on = v.light_dir[i][3] >= 0.5f;
        float dir[3] = {v.light_dir[i][0], v.light_dir[i][1], v.light_dir[i][2]};
        unit(dir);
        float half[3] = {dir[0] + eye[0], dir[1] + eye[1], dir[2] + eye[2]};
        unit(half);
        for (int c = 0; c < 3; ++c) {
            o.l[c][i] = on ? dir[c] : 0.0f, o.h[c][i] = on ? half[c] : 0.0f;
            o.d[c][i] = on ? v.light_diffuse[i][c] * v.mat_diffuse[c] * scale : 0.0f;
            o.s[c][i] = on && e > 0.0f ? v.light_specular[i][c] * v.mat_specular[c] * scale : 0.0f;
            specular = specular || o.s[c][i] != 0.0f;
        }
    }
    // The exponent: 4, 8 or 16 (View3D's put_material).
    o.pick[0] = e > 0.0f && e < 6.0f ? 1.0f : 0.0f, o.pick[1] = e >= 6.0f && e < 12.0f ? 1.0f : 0.0f, o.pick[2] = e >= 12.0f ? 1.0f : 0.0f;
    o.pick[3] = v.vertex_color[0] > 0.5f ? 255.0f / 128.0f : 1.0f;
    return specular;
}

} // namespace gxm_intent

class PassEncoder {
public:
    // (On a recording thread, into its command list: render/gxm/recorder.h.)
    PassEncoder(SDL_GPUCommandBuffer*, SDL_GPURenderPass*)
        : gpu_(gxm::gpu3d()), device_(gpu_.device()),
          ctx_(gxm::Recorder::current_context() ? gxm::Recorder::current_context() : device_.context()), frame_(device_.frame()),
          shared_(gxm::recorder().threads() > 0), sliced_(gpu_.backdrop_last() && !null_encoder()) {}

    // The backdrop drawn last (View3D::encode), on the PS Vita unless GT3R_BACKDROP_LAST=0 (Gpu3D::backdrop_last): every 3D scene
    // is drawn into the depth range's upper part (Gpu3D::begin_scene's viewport), and the runs before the scenery (the
    // sky, the backdrop) each into a slice below it (view3d_internal.h's depth_slice_range): the viewport's depth
    // offset and scale, with the size the scene was begun with.
    static constexpr int kBackdropSlices = view3d_internal::kBackdropSlices;
    bool depth_slices() const { return sliced_; }
    void set_depth_slice(int slice) {
        float lo, hi;
        view3d_internal::depth_slice_range(slice, kBackdropSlices, lo, hi);
        int w = 0, h = 0;
        gxm::Gpu3D::scene_size(w, h);
        const float hw = float(w) * 0.5f, hh = float(h) * 0.5f;
        sceGxmSetViewport(ctx_, hw, hw, hh, -hh, lo, hi - lo);
    }

    // The pipeline's state, each part set only where it differs from what this encoder last set: most of a scene's
    // pipelines differ in their programs alone, which the draw sets (its own choice of them, and only when they change).
    void bind_pipeline(SDL_GPUGraphicsPipeline* p) {
        pipe_ = p;
        if (!p || null_) return;
        if (!known_ || p->cull != cull_) sceGxmSetCullMode(ctx_, p->cull), cull_ = p->cull;
        if (!known_ || p->depth_func != depth_func_) sceGxmSetFrontDepthFunc(ctx_, p->depth_func), depth_func_ = p->depth_func;
        if (!known_ || p->depth_write != depth_write_)
            sceGxmSetFrontDepthWriteEnable(ctx_, p->depth_write), depth_write_ = p->depth_write;
        if (!known_ || p->bias_factor != bias_factor_ || p->bias_units != bias_units_)
            sceGxmSetFrontDepthBias(ctx_, p->bias_factor, p->bias_units), bias_factor_ = p->bias_factor, bias_units_ = p->bias_units;
        if (!known_ || p->stencil_func != stencil_func_ || p->stencil_fail != stencil_fail_ || p->depth_fail != depth_fail_ ||
            p->stencil_pass != stencil_pass_ || p->stencil_compare != stencil_compare_ || p->stencil_write != stencil_write_) {
            sceGxmSetFrontStencilFunc(ctx_, p->stencil_func, p->stencil_fail, p->depth_fail, p->stencil_pass, p->stencil_compare,
                                      p->stencil_write);
            stencil_func_ = p->stencil_func, stencil_fail_ = p->stencil_fail, depth_fail_ = p->depth_fail;
            stencil_pass_ = p->stencil_pass, stencil_compare_ = p->stencil_compare, stencil_write_ = p->stencil_write;
        }
        known_ = true;
    }
    void set_stencil_reference(u8 ref) {
        if (!null_) sceGxmSetFrontStencilRef(ctx_, ref);
    }
    // A unit is set only when its texture or sampler differs from the unit's last (View3D::encode sends all three of a
    // three-sampler draw when any one changes). The descriptor with the sampler's modes is kept on the texture
    // (SDL_GPUTexture::bound): made again only for another sampler or after the texture's own words changed.
    void bind_samplers(const SDL_GPUTextureSamplerBinding* b, u32 n) {
        for (u32 i = 0; i < n; ++i) {
            SDL_GPUTexture* t = b[i].texture;
            if (!t) continue;
            t->last_frame = frame_;
            if (i == 0) tex_w_ = float(t->width), tex_h_ = float(t->height);
            const SDL_GPUSampler* s = b[i].sampler;
            if (i < kUnits) {
                if (unit_texture_[i] == t && unit_sampler_[i] == s) continue;
                unit_texture_[i] = t, unit_sampler_[i] = s;
            }
            if (null_) continue;
            if (!s) {
                sceGxmSetFragmentTexture(ctx_, i, &t->gxm);
                continue;
            }
            const unsigned levels = t->levels > 1 && gpu_.trilinear() ? t->levels : 1; // (one: no blend of levels)
            if (shared_) {
                // (With recording threads the texture's kept descriptor is not written: two threads may bind it at once.)
                SceGxmTexture g = t->gxm;
                sceGxmTextureSetUAddrMode(&g, s->u);
                sceGxmTextureSetVAddrMode(&g, s->v);
                sceGxmTextureSetMinFilter(&g, s->min);
                sceGxmTextureSetMagFilter(&g, s->mag);
                sceGxmTextureSetMipFilter(&g, levels > 1 ? s->mip : SCE_GXM_TEXTURE_MIP_FILTER_DISABLED);
                sceGxmSetFragmentTexture(ctx_, i, &g);
                continue;
            }
            if (t->bound_sampler != s || t->bound_levels != levels || std::memcmp(&t->bound_from, &t->gxm, sizeof t->gxm) != 0) {
                SceGxmTexture g = t->gxm; // (the sampler's modes live in the texture's words)
                sceGxmTextureSetUAddrMode(&g, s->u);
                sceGxmTextureSetVAddrMode(&g, s->v);
                sceGxmTextureSetMinFilter(&g, s->min);
                sceGxmTextureSetMagFilter(&g, s->mag);
                sceGxmTextureSetMipFilter(&g, levels > 1 ? s->mip : SCE_GXM_TEXTURE_MIP_FILTER_DISABLED);
                t->bound = g, t->bound_from = t->gxm, t->bound_sampler = s, t->bound_levels = levels;
            }
            sceGxmSetFragmentTexture(ctx_, i, &t->bound);
        }
    }
    // The wet road's composite over its mask (View3D::encode; Gpu3D::wet_one_pass): while set, the draws of the Fast
    // stages' pipelines that blend by the frame alpha take model_frag_i_wet, its block theirs with the composite's
    // colour `color` and the pixel's way to the picture's coordinates (`uv`, DrawItem::wet_uv, over the scene's size),
    // its picture `picture` on unit 2. The fragment block is pushed anew after every change of it (View3D::encode does).
    bool wet_one_pass() const { return gpu_.wet_one_pass() && !null_; }
    void set_wet(SDL_GPUTexture* picture, const SDL_GPUSampler* sampler, const float* color, const float* uv) {
        wet_ = picture != nullptr;
        if (!wet_) return;
        for (int i = 0; i < 3; ++i) wet_color_[i] = color[i];
        for (int i = 0; i < 4; ++i) wet_uv_[i] = uv[i];
        const SDL_GPUTextureSamplerBinding b[3] = {{nullptr, nullptr}, {nullptr, nullptr}, {picture, const_cast<SDL_GPUSampler*>(sampler)}};
        bind_samplers(b, 3);
    }
    void push_vertex_uniforms(u32 slot, const void* data, u32 size) {
        if (null_) return;
        const void* m = uniforms(data, size);
        if (!m) return;
        sceGxmSetVertexUniformBuffer(ctx_, slot, m);
        // VertexLighting (slot 1): its lighting program, eye_dir.w, the block's fourth float (draw picks the vertex
        // program made for it).
        if (slot == 1 && size >= 16) std::memcpy(&lit_mode_, static_cast<const u8*>(data) + 12, sizeof lit_mode_);
        // The lights, as the intent program reads them (its buffer 3).
        if (slot == 1 && size == sizeof(gxm_intent::VertexLighting) && gpu_.intent() && lit_mode_ > 0.5f && lit_mode_ < 1.5f) {
            gxm_intent::VertexLighting vl;
            std::memcpy(&vl, data, sizeof vl);
            gxm_intent::Lights il;
            flat_ = !gxm_intent::lights(vl, il);
            if (const void* b = uniforms(&il, sizeof il)) sceGxmSetVertexUniformBuffer(ctx_, 3, b);
        }
    }
    void push_fragment_uniforms(u32 slot, const void* data, u32 size) {
        if (null_) return;
        if (slot == 0 && gpu_.intent()) {
            // The Fast stages' block: only the intent programs read it, as their own (buffer 1).
            if (size == 48 || size == 80) {
                gxm_intent::FastFragmentUniforms u{};
                std::memcpy(&u, data, size);
                gxm_intent::Fragment f;
                const u32 bytes = gxm_intent::fragment(u, size, f);
                if (wet_) { // (model_frag_i_wet's rows: model_intent_f.cg)
                    int w = 0, h = 0;
                    gxm::Gpu3D::scene_size(w, h);
                    for (int i = 0; i < 3; ++i) f.fog[i] = wet_color_[i];
                    f.fog[3] = wet_uv_[0] / float(std::max(w, 1)), f.offs[2] = wet_uv_[1] / float(std::max(h, 1));
                    f.test[2] = wet_uv_[2], f.test[3] = wet_uv_[3];
                }
                if (const void* m = uniforms(&f, bytes)) sceGxmSetFragmentUniformBuffer(ctx_, 1, m);
                full_ = false;
                return;
            }
            // FragmentUniforms: as it is for the exact programs (and the reflection's vertex program: its buffer 2), and
            // the intent programs' block of it.
            if (size == sizeof(gxm_intent::FragmentUniforms)) {
                std::memcpy(&fu_, data, size);
                full_ = true;
                if (const void* m = uniforms(data, size)) {
                    sceGxmSetFragmentUniformBuffer(ctx_, 0, m);
                    sceGxmSetVertexUniformBuffer(ctx_, 2, m);
                }
                push_intent();
                return;
            }
        }
        if (const void* m = uniforms(data, size)) sceGxmSetFragmentUniformBuffer(ctx_, slot, m);
    }
    void bind_buffers(SDL_GPUBuffer* vertices, SDL_GPUBuffer* indices, SDL_GPUIndexElementSize index_size) {
        vertices_ = vertices, indices_ = indices;
        index32_ = index_size == SDL_GPU_INDEXELEMENTSIZE_32BIT;
        if (vertices) vertices->last_frame = frame_;
        if (indices) indices->last_frame = frame_;
    }
    void draw(u32 count, u32 instances, u32 first, s32 vertex_offset) {
        if (!pipe_ || !vertices_ || !indices_ || !vertices_->data || !indices_->data || instances != 1 || null_) return;
        SceGxmVertexProgram* vp = index32_ ? pipe_->vertex32 : pipe_->vertex16;
        unsigned vertex_slot = pipe_->vertex_slot, fragment_slot = pipe_->fragment_slot;
        SceGxmFragmentProgram* fp = pipe_->fragment;
        const int w = index32_ ? 1 : 0;
        const int lit = lit_mode_ >= 0.0f && lit_mode_ < 1.5f ? (lit_mode_ < 0.5f ? 0 : flat_ ? 2 : 1) : -1;
        if (const SDL_GPUGraphicsPipeline::Alt& a = pipe_->alt; alt_draw(a.kind)) {
            // The Model and Fx stages' draws that have intent programs: those, with the intent vertex program of the
            // draw's lighting.
            vp = lit >= 0 ? a.lean[lit][w] : a.vertex[w];
            vertex_slot = lit >= 0 ? a.lean_slot[lit] : a.vertex_slot;
            fp = a.fragment, fragment_slot = a.fragment_slot;
            if (a.kind == 2) {
                // (The spin blur's block, once for the uniforms pushed. Its first four rows are the other programs':
                // only a later draw with a texture region needs its own again, which the size of -1 asks for.)
                if (!wheel_pushed_) {
                    gxm_intent::Fragment f;
                    bool region = false;
                    gxm_intent::fragment(fu_, tex_w_, tex_h_, region, f);
                    gxm_intent::FragmentWheel fw;
                    gxm_intent::wheel(fu_, f, fw);
                    if (const void* m = uniforms(&fw, sizeof fw)) sceGxmSetFragmentUniformBuffer(ctx_, 1, m);
                    wheel_pushed_ = true, intent_w_ = intent_h_ = -1.0f;
                }
            } else if (region_) {
                fp = a.fragment_region, fragment_slot = a.region_slot;
                if (tex_w_ != intent_w_ || tex_h_ != intent_h_) push_intent();
            }
        } else {
            // The Fast stage (with the intent programs, every stage they draw) without the lighting programs this draw
            // does not run (model_v.cg: LIT_NONE, LIT_LIGHTS), once the scene's lighting block is known.
            if (lit >= 0)
                if (SceGxmVertexProgram* lean = pipe_->lean[lit][w]) vp = lean, vertex_slot = pipe_->lean_slot[lit];
            // The intent Plain and Opaque stages' program for a texture region, where the draw has one: its bounds are
            // in texels of the texture bound now.
            if (pipe_->fragment_region && full_ && region_) {
                fp = pipe_->fragment_region, fragment_slot = pipe_->region_slot;
                if (tex_w_ != intent_w_ || tex_h_ != intent_h_) push_intent();
            }
        }
        if (wet_ && pipe_->fragment_wet) fp = pipe_->fragment_wet, fragment_slot = pipe_->wet_slot;
        // (The stream again with another program: its streams are the program's.)
        if (vp != vertex_) sceGxmSetVertexProgram(ctx_, vp), vertex_ = vp, stream_ = nullptr;
        if (fp != fragment_) sceGxmSetFragmentProgram(ctx_, fp), fragment_ = fp;
        gpu_.count_draw(vertex_slot, fragment_slot, count / 3);
        if (gpu_.skipped(fragment_slot)) {
            if (gpu_.skip_logging())
                LOG_INFO("skipped draw %u: %u triangles, texture %dx%d", gpu_.skip_index_ - 1, count / 3, int(tex_w_),
                         int(tex_h_));
            return;
        }
        const size_t stride = vertices_->vertices ? sizeof(gxm::CompactVertex) : 0;
        const u8* const stream = static_cast<const u8*>(vertices_->data) + ptrdiff_t(vertex_offset) * ptrdiff_t(stride);
        if (stream != stream_) sceGxmSetVertexStream(ctx_, 0, stream), stream_ = stream;
        sceGxmDraw(ctx_, pipe_->primitive, index32_ ? SCE_GXM_INDEX_FORMAT_U32 : SCE_GXM_INDEX_FORMAT_U16,
                   static_cast<const u8*>(indices_->data) + size_t(first) * (index32_ ? 4u : 2u), count);
    }

private:
    // The slot's block: a copy in the frame's ring (View3D::encode pushes only what changed). None, and the slot left as it
    // was, when the ring is full.
    const void* uniforms(const void* data, u32 size) {
        auto* m = static_cast<u8*>(device_.frame_alloc(size, 16));
        if (!m) return nullptr;
        std::memcpy(m, data, size);
        return m;
    }
    // Whether this draw takes its pipeline's Alt programs of `kind` (SDL_GPUGraphicsPipeline::Alt): the fragment block
    // is FragmentUniforms, and says it is a draw they reproduce.
    bool alt_draw(unsigned kind) const {
        return kind && full_ && (kind == 1 ? gxm_intent::mask_draw(fu_) : gxm_intent::wheel_draw(fu_));
    }
    // The intent programs' block of fu_ (FragmentUniforms as last pushed), for the texture bound.
    void push_intent() {
        gxm_intent::Fragment f;
        const u32 bytes = gxm_intent::fragment(fu_, tex_w_, tex_h_, region_, f);
        intent_w_ = tex_w_, intent_h_ = tex_h_, wheel_pushed_ = false;
        if (const void* m = uniforms(&f, bytes)) sceGxmSetFragmentUniformBuffer(ctx_, 1, m);
    }
    gxm::Gpu3D& gpu_;
    gxm::Device& device_;
    SceGxmContext* ctx_;
    uint64_t frame_;
    const bool shared_; // recording threads run: textures' kept descriptors are left alone (bind_samplers)
    const bool sliced_; // the depth range in slices (depth_slices)
    // GT3R_GXM_NULL=1 (through args.txt's --env): no GXM call is made and no block built or copied, so the `Frames:`
    // line's draw time is View3D::encode's own work; the difference from a run without it is this encoder's and GXM's.
    const bool null_ = null_encoder();
    static bool null_encoder() {
        static const bool on = [] {
            const char* e = std::getenv("GT3R_GXM_NULL");
            return e && *e == '1';
        }();
        return on;
    }
    SDL_GPUGraphicsPipeline* pipe_ = nullptr;
    // What this encoder has set on the context (nothing is known of it before: the 2D renderer and the encoders before
    // this one leave their own). The programs and the stream: none until the first draw sets them.
    bool known_ = false;
    SceGxmCullMode cull_ = SCE_GXM_CULL_NONE;
    SceGxmDepthFunc depth_func_ = SCE_GXM_DEPTH_FUNC_ALWAYS;
    SceGxmDepthWriteMode depth_write_ = SCE_GXM_DEPTH_WRITE_DISABLED;
    int bias_factor_ = 0, bias_units_ = 0;
    SceGxmStencilFunc stencil_func_ = SCE_GXM_STENCIL_FUNC_ALWAYS;
    SceGxmStencilOp stencil_fail_ = SCE_GXM_STENCIL_OP_KEEP, depth_fail_ = SCE_GXM_STENCIL_OP_KEEP, stencil_pass_ = SCE_GXM_STENCIL_OP_KEEP;
    u8 stencil_compare_ = 0, stencil_write_ = 0;
    static constexpr u32 kUnits = 3;
    SDL_GPUTexture* unit_texture_[kUnits] = {};
    const SDL_GPUSampler* unit_sampler_[kUnits] = {};
    SceGxmVertexProgram* vertex_ = nullptr;
    SceGxmFragmentProgram* fragment_ = nullptr;
    const u8* stream_ = nullptr;
    // With the intent programs: FragmentUniforms as last pushed (full_: the fragment block is one), whether it has a
    // texture region and the texture size its intent block was made for; the texture bound; the lights' material has no
    // specular term.
    gxm_intent::FragmentUniforms fu_{};
    bool full_ = false, region_ = false, flat_ = false;
    bool wheel_pushed_ = false; // the intent block is model_frag_i_wheel's (draw), not push_intent's
    bool wet_ = false;          // set_wet
    float wet_color_[3] = {1, 1, 1}, wet_uv_[4] = {1, 1, 0, 0};
    float tex_w_ = 1, tex_h_ = 1, intent_w_ = 0, intent_h_ = 0;
    float lit_mode_ = -1.0f; // VertexLighting::eye_dir.w as last pushed (none yet: the stage's whole program)
    SDL_GPUBuffer* vertices_ = nullptr;
    SDL_GPUBuffer* indices_ = nullptr;
    bool index32_ = false;
};

} // namespace gt3r::render

#endif
