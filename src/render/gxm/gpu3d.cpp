#if defined(__vita__)
#include "render/gxm/gpu3d.h"
#include "render/gxm/recorder.h"
#include "render/guard_band.h"

#include "base/log.h"
#include "render/gpu_context.h"
#include "render/gxm/renderer2d.h"
#include "render/view3d_internal.h"
#include "render/gxm/texture_pack.h"
#include "render/gxm/shaders/generated/alpha_fill_f_gxp.h"
#include "render/gxm/shaders/generated/alpha_zero_f_gxp.h"
#include "render/gxm/shaders/generated/model_frag_env_cube_gxp.h"
#include "render/gxm/shaders/generated/model_frag_env_gxp.h"
#include "render/gxm/shaders/generated/model_frag_fast_gxp.h"
#include "render/gxm/shaders/generated/model_frag_fast_opaque_gxp.h"
#include "render/gxm/shaders/generated/model_frag_fast_uvr_gxp.h"
#include "render/gxm/shaders/generated/model_frag_fast_uvr_opaque_gxp.h"
#include "render/gxm/shaders/generated/model_frag_filter_gxp.h"
#include "render/gxm/shaders/generated/model_frag_fx_gxp.h"
#include "render/gxm/shaders/generated/model_frag_gxp.h"
#include "render/gxm/shaders/generated/model_frag_i_env_cube_gxp.h"
#include "render/gxm/shaders/generated/model_frag_i_env_sphere_gxp.h"
#include "render/gxm/shaders/generated/model_frag_i_fade_gxp.h"
#include "render/gxm/shaders/generated/model_frag_i_fade_uvr_gxp.h"
#include "render/gxm/shaders/generated/model_frag_i_filter_gxp.h"
#include "render/gxm/shaders/generated/model_frag_i_mask_gxp.h"
#include "render/gxm/shaders/generated/model_frag_i_mask_uvr_gxp.h"
#include "render/gxm/shaders/generated/model_frag_i_opaque_gxp.h"
#include "render/gxm/shaders/generated/model_frag_i_opaque_uvr_gxp.h"
#include "render/gxm/shaders/generated/model_frag_i_test_gxp.h"
#include "render/gxm/shaders/generated/model_frag_i_test_uvr_gxp.h"
#include "render/gxm/shaders/generated/model_frag_i_wheel_gxp.h"
#include "render/gxm/shaders/generated/model_frag_i_fade_keep_gxp.h"
#include "render/gxm/shaders/generated/model_frag_i_fade_uvr_keep_gxp.h"
#include "render/gxm/shaders/generated/model_frag_i_test_keep_gxp.h"
#include "render/gxm/shaders/generated/model_frag_i_test_uvr_keep_gxp.h"
#include "render/gxm/shaders/generated/model_frag_i_wet_gxp.h"
#include "render/gxm/shaders/generated/model_frag_opaque_gxp.h"
#include "render/gxm/shaders/generated/model_frag_plain_gxp.h"
#include "render/gxm/shaders/generated/model_vert_clipped_gxp.h"
#include "render/gxm/shaders/generated/model_vert_depth_gxp.h"
#include "render/gxm/shaders/generated/model_vert_fast_gxp.h"
#include "render/gxm/shaders/generated/model_vert_fast_lights_gxp.h"
#include "render/gxm/shaders/generated/model_vert_fast_unlit_gxp.h"
#include "render/gxm/shaders/generated/model_vert_gxp.h"
#include "render/gxm/shaders/generated/model_vert_i_env_gxp.h"
#include "render/gxm/shaders/generated/model_vert_i_gxp.h"
#include "render/gxm/shaders/generated/model_vert_i_lights_flat_gxp.h"
#include "render/gxm/shaders/generated/model_vert_i_lights_gxp.h"
#include "render/gxm/shaders/generated/model_vert_i_unlit_gxp.h"
#include "render/gxm/shaders/generated/no_color_f_gxp.h"
#include "render/gxm/shaders/generated/quad_v_gxp.h"
#include "render/gxm/shaders/generated/resample_f_gxp.h"
#include "scene/model.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace gt3r::render::gxm {

static_assert(sizeof(scene::Vertex) == 36, "compact_size assumes scene::Vertex's 36 bytes");

void compact_vertices(const void* scene_vertices, size_t count, CompactVertex* out) {
    const auto* in = static_cast<const scene::Vertex*>(scene_vertices);
    // lround's result (half away from zero) without its call, which the ARMv7 has no instruction for: every float agrees.
    auto to_s8 = [](float v) {
        const float t = std::clamp(v, -1.0f, 1.0f) * 127.0f;
        int i = int(t);
        const float f = t - float(i); // (exact)
        i += int(f >= 0.5f) - int(f <= -0.5f);
        return s8(i);
    };
    for (size_t i = 0; i < count; ++i) {
        CompactVertex c;
        std::memcpy(c.pos, in[i].pos, sizeof c.pos);
        c.normal[0] = to_s8(in[i].normal[0]), c.normal[1] = to_s8(in[i].normal[1]), c.normal[2] = to_s8(in[i].normal[2]), c.normal[3] = 0;
        std::memcpy(c.uv, in[i].uv, sizeof c.uv);
        c.color = in[i].color;
        std::memcpy(out + i, &c, sizeof c); // (out: uncached memory, written once in order)
    }
}

bool Gpu3D::guard_band_on_cpu() const {
    static const bool wanted = [] {
        const char* e = std::getenv("GT3R_GXM_GUARD");
        return !e || *e != '0';
    }();
    return wanted && !intent_;
}

Gpu3D& gpu3d() {
    static Gpu3D g;
    return g;
}

Device& Gpu3D::device() { return r2d_->device(); }
uint64_t Gpu3D::frame() const { return r2d_->device().frame(); }
bool Gpu3D::in_use(uint64_t last_frame) const { return last_frame != 0 && !r2d_->device().finished(last_frame); }

namespace {

unsigned resource(const SceGxmProgram* program, const char* name) {
    const SceGxmProgramParameter* p = sceGxmProgramFindParameterByName(program, name);
    return p ? sceGxmProgramParameterGetResourceIndex(p) : ~0u;
}

SceGxmBlendFactor gxm_factor(SDL_GPUBlendFactor f) {
    switch (f) {
    case SDL_GPU_BLENDFACTOR_ONE: return SCE_GXM_BLEND_FACTOR_ONE;
    case SDL_GPU_BLENDFACTOR_SRC_COLOR: return SCE_GXM_BLEND_FACTOR_SRC_COLOR;
    case SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_COLOR: return SCE_GXM_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case SDL_GPU_BLENDFACTOR_DST_COLOR: return SCE_GXM_BLEND_FACTOR_DST_COLOR;
    case SDL_GPU_BLENDFACTOR_ONE_MINUS_DST_COLOR: return SCE_GXM_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case SDL_GPU_BLENDFACTOR_SRC_ALPHA: return SCE_GXM_BLEND_FACTOR_SRC_ALPHA;
    case SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA: return SCE_GXM_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case SDL_GPU_BLENDFACTOR_DST_ALPHA: return SCE_GXM_BLEND_FACTOR_DST_ALPHA;
    case SDL_GPU_BLENDFACTOR_ONE_MINUS_DST_ALPHA: return SCE_GXM_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case SDL_GPU_BLENDFACTOR_SRC_ALPHA_SATURATE: return SCE_GXM_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    default: return SCE_GXM_BLEND_FACTOR_ZERO;
    }
}

SceGxmBlendFunc gxm_op(SDL_GPUBlendOp op) {
    switch (op) {
    case SDL_GPU_BLENDOP_SUBTRACT: return SCE_GXM_BLEND_FUNC_SUBTRACT;
    case SDL_GPU_BLENDOP_REVERSE_SUBTRACT: return SCE_GXM_BLEND_FUNC_REVERSE_SUBTRACT;
    case SDL_GPU_BLENDOP_MIN: return SCE_GXM_BLEND_FUNC_MIN;
    case SDL_GPU_BLENDOP_MAX: return SCE_GXM_BLEND_FUNC_MAX;
    default: return SCE_GXM_BLEND_FUNC_ADD;
    }
}

SceGxmDepthFunc gxm_depth(SDL_GPUCompareOp op) {
    switch (op) {
    case SDL_GPU_COMPAREOP_NEVER: return SCE_GXM_DEPTH_FUNC_NEVER;
    case SDL_GPU_COMPAREOP_LESS: return SCE_GXM_DEPTH_FUNC_LESS;
    case SDL_GPU_COMPAREOP_EQUAL: return SCE_GXM_DEPTH_FUNC_EQUAL;
    case SDL_GPU_COMPAREOP_LESS_OR_EQUAL: return SCE_GXM_DEPTH_FUNC_LESS_EQUAL;
    case SDL_GPU_COMPAREOP_GREATER: return SCE_GXM_DEPTH_FUNC_GREATER;
    case SDL_GPU_COMPAREOP_NOT_EQUAL: return SCE_GXM_DEPTH_FUNC_NOT_EQUAL;
    case SDL_GPU_COMPAREOP_GREATER_OR_EQUAL: return SCE_GXM_DEPTH_FUNC_GREATER_EQUAL;
    default: return SCE_GXM_DEPTH_FUNC_ALWAYS;
    }
}

SceGxmStencilFunc gxm_stencil(SDL_GPUCompareOp op) {
    switch (op) {
    case SDL_GPU_COMPAREOP_NEVER: return SCE_GXM_STENCIL_FUNC_NEVER;
    case SDL_GPU_COMPAREOP_LESS: return SCE_GXM_STENCIL_FUNC_LESS;
    case SDL_GPU_COMPAREOP_EQUAL: return SCE_GXM_STENCIL_FUNC_EQUAL;
    case SDL_GPU_COMPAREOP_LESS_OR_EQUAL: return SCE_GXM_STENCIL_FUNC_LESS_EQUAL;
    case SDL_GPU_COMPAREOP_GREATER: return SCE_GXM_STENCIL_FUNC_GREATER;
    case SDL_GPU_COMPAREOP_NOT_EQUAL: return SCE_GXM_STENCIL_FUNC_NOT_EQUAL;
    case SDL_GPU_COMPAREOP_GREATER_OR_EQUAL: return SCE_GXM_STENCIL_FUNC_GREATER_EQUAL;
    default: return SCE_GXM_STENCIL_FUNC_ALWAYS;
    }
}

SceGxmStencilOp gxm_stencil_op(SDL_GPUStencilOp op) {
    switch (op) {
    case SDL_GPU_STENCILOP_ZERO: return SCE_GXM_STENCIL_OP_ZERO;
    case SDL_GPU_STENCILOP_REPLACE: return SCE_GXM_STENCIL_OP_REPLACE;
    case SDL_GPU_STENCILOP_INCREMENT_AND_CLAMP: return SCE_GXM_STENCIL_OP_INCR;
    case SDL_GPU_STENCILOP_DECREMENT_AND_CLAMP: return SCE_GXM_STENCIL_OP_DECR;
    case SDL_GPU_STENCILOP_INVERT: return SCE_GXM_STENCIL_OP_INVERT;
    case SDL_GPU_STENCILOP_INCREMENT_AND_WRAP: return SCE_GXM_STENCIL_OP_INCR_WRAP;
    case SDL_GPU_STENCILOP_DECREMENT_AND_WRAP: return SCE_GXM_STENCIL_OP_DECR_WRAP;
    default: return SCE_GXM_STENCIL_OP_KEEP;
    }
}

} // namespace

namespace {
const char* const kFragmentNames[] = {
        "model", "plain", "opaque", "fast", "fast_opaque", "fast_uvr", "fast_uvr_opaque", "post", "env", "copy", "resample", "half", "fx",
        "filter", "no_color", "alpha_fill", "alpha_zero", "env_cube", "i_opaque", "i_opaque_uvr", "i_test", "i_test_uvr", "i_fade",
        "i_fade_uvr", "i_filter", "i_env_cube", "i_env_sphere", "i_mask", "i_mask_uvr", "i_wheel",
        "i_test_keep", "i_test_uvr_keep", "i_fade_keep", "i_fade_uvr_keep", "i_wet"};
} // namespace

bool Gpu3D::create(Renderer2D* r2d) {
    if (r2d_) return true;
    r2d_ = r2d;
    Device& d = device();
    vertex_ids_[int(VertexStage::Model)] = d.register_program(shaders::model_vert_gxp);
    vertex_ids_[int(VertexStage::Fast)] = d.register_program(shaders::model_vert_fast_gxp);
    vertex_ids_[int(VertexStage::Depth)] = d.register_program(shaders::model_vert_depth_gxp);
    vertex_ids_[int(VertexStage::Clipped)] = d.register_program(shaders::model_vert_clipped_gxp);
    vertex_ids_[kLeanUnlit] = d.register_program(shaders::model_vert_fast_unlit_gxp);
    vertex_ids_[kLeanLights] = d.register_program(shaders::model_vert_fast_lights_gxp);
    env_cube_id_ = d.register_program(shaders::model_frag_env_cube_gxp);
    const std::pair<FragmentStage, const unsigned char*> fragments[] = {
        {FragmentStage::Model, shaders::model_frag_gxp},
        {FragmentStage::Plain, shaders::model_frag_plain_gxp},
        {FragmentStage::Opaque, shaders::model_frag_opaque_gxp},
        {FragmentStage::FastPlain, shaders::model_frag_fast_gxp},
        {FragmentStage::FastOpaque, shaders::model_frag_fast_opaque_gxp},
        {FragmentStage::FastUvr, shaders::model_frag_fast_uvr_gxp},
        {FragmentStage::FastUvrOpaque, shaders::model_frag_fast_uvr_opaque_gxp},
        {FragmentStage::EnvRefl, shaders::model_frag_env_gxp},
        {FragmentStage::Fx, shaders::model_frag_fx_gxp},
        {FragmentStage::Filter, shaders::model_frag_filter_gxp},
        {FragmentStage::NoColor, shaders::no_color_f_gxp},
        {FragmentStage::AlphaFill, shaders::alpha_fill_f_gxp},
        {FragmentStage::AlphaZero, shaders::alpha_zero_f_gxp},
    };
    for (const auto& [stage, gxp] : fragments) fragment_ids_[int(stage)] = d.register_program(gxp);
    // The intent programs (intent()): all of them, or none.
    auto env_is = [](const char* name, char value) {
        const char* e = std::getenv(name);
        return e && *e == value;
    };
    intent_ = !env_is("GT3R_GXM_EXACT", '1');
    if (const char* e = std::getenv("GT3R_GXM_SKIP"); e && *e) {
        const std::string list = std::string(",") + e + ",";
        for (unsigned k = 0; k < std::size(kFragmentNames); ++k)
            if (list.find(std::string(",") + kFragmentNames[k] + ",") != std::string::npos) skip_ |= uint64_t(1) << k;
        LOG_INFO("gxm 3D: GT3R_GXM_SKIP=%s leaves out those programs' draws (a measurement)", e);
        if (const char* r = std::getenv("GT3R_GXM_SKIP_RANGE"); r && *r) {
            unsigned a = 0, b = 0;
            if (std::sscanf(r, "%u-%u", &a, &b) == 2 && b > a) skip_from_ = a, skip_to_ = b;
            LOG_INFO("gxm 3D: only their draws %u to %u of each main-view scene", skip_from_, skip_to_);
            if (const char* l = std::getenv("GT3R_GXM_SKIP_LOG")) skip_log_ = u32(std::strtoul(l, nullptr, 10));
        }
    }
    trilinear_ = !env_is("GT3R_GXM_TRILINEAR", '0');
    backdrop_last_ = !env_is("GT3R_BACKDROP_LAST", '0');
    wet_one_pass_ = !env_is("GT3R_WET_ONE_PASS", '0');
    if (!wet_one_pass_) LOG_INFO("gxm 3D: GT3R_WET_ONE_PASS=0: the wet road's reflection by a quad over the screen");
    if (!backdrop_last_) LOG_INFO("gxm 3D: GT3R_BACKDROP_LAST=0: the sky and the backdrop before the scenery");
    if (intent_) {
        vertex_ids_[kIntentVertex] = d.register_program(shaders::model_vert_i_gxp);
        vertex_ids_[kIntentUnlit] = d.register_program(shaders::model_vert_i_unlit_gxp);
        vertex_ids_[kIntentLights] = d.register_program(shaders::model_vert_i_lights_gxp);
        vertex_ids_[kIntentLightsFlat] = d.register_program(shaders::model_vert_i_lights_flat_gxp);
        vertex_ids_[kIntentEnv] = d.register_program(shaders::model_vert_i_env_gxp);
        intent_fragment_ids_[kIntentOpaque] = d.register_program(shaders::model_frag_i_opaque_gxp);
        intent_fragment_ids_[kIntentOpaqueUvr] = d.register_program(shaders::model_frag_i_opaque_uvr_gxp);
        intent_fragment_ids_[kIntentTest] = d.register_program(shaders::model_frag_i_test_gxp);
        intent_fragment_ids_[kIntentTestUvr] = d.register_program(shaders::model_frag_i_test_uvr_gxp);
        intent_fragment_ids_[kIntentFade] = d.register_program(shaders::model_frag_i_fade_gxp);
        intent_fragment_ids_[kIntentFadeUvr] = d.register_program(shaders::model_frag_i_fade_uvr_gxp);
        intent_fragment_ids_[kIntentFilter] = d.register_program(shaders::model_frag_i_filter_gxp);
        intent_fragment_ids_[kIntentEnvCube] = d.register_program(shaders::model_frag_i_env_cube_gxp);
        intent_fragment_ids_[kIntentEnvSphere] = d.register_program(shaders::model_frag_i_env_sphere_gxp);
        intent_fragment_ids_[kIntentMask] = d.register_program(shaders::model_frag_i_mask_gxp);
        intent_fragment_ids_[kIntentMaskUvr] = d.register_program(shaders::model_frag_i_mask_uvr_gxp);
        intent_fragment_ids_[kIntentWheel] = d.register_program(shaders::model_frag_i_wheel_gxp);
        intent_fragment_ids_[kIntentTestKeep] = d.register_program(shaders::model_frag_i_test_keep_gxp);
        intent_fragment_ids_[kIntentTestUvrKeep] = d.register_program(shaders::model_frag_i_test_uvr_keep_gxp);
        intent_fragment_ids_[kIntentFadeKeep] = d.register_program(shaders::model_frag_i_fade_keep_gxp);
        intent_fragment_ids_[kIntentFadeUvrKeep] = d.register_program(shaders::model_frag_i_fade_uvr_keep_gxp);
        intent_fragment_ids_[kIntentWet] = d.register_program(shaders::model_frag_i_wet_gxp);
        for (int s = kIntentVertex; s < kVertexPrograms; ++s) intent_ = intent_ && vertex_ids_[s];
        for (int s = kIntentOpaque; s < kFragmentPrograms; ++s) intent_ = intent_ && intent_fragment_ids_[s];
        if (!intent_) LOG_WARN("gxm 3D: the intent shaders did not register: the exact ones draw");
    }
    LOG_INFO("gxm 3D: %s shaders%s", intent_ ? "intent" : "exact (GS arithmetic)", trilinear_ ? "" : ", nearest mip level");
    d.set_timing_hook([](uint64_t frames) { gpu3d().log_counts(frames); });
    if (!vertex_ids_[int(VertexStage::Model)] || !fragment_ids_[int(FragmentStage::Model)]) {
        LOG_WARN("gxm 3D: the model shaders did not register");
        r2d_ = nullptr;
        return false;
    }
    // The vertex programs, a pair a stage: for 16-bit and 32-bit indices (a GXM stream names its index width).
    for (int s = 0; s < kVertexPrograms; ++s) {
        const SceGxmShaderPatcherId id = vertex_ids_[s];
        if (!id) continue;
        const SceGxmProgram* program = sceGxmShaderPatcherGetProgramFromId(id);
        SceGxmVertexAttribute attrs[13];
        unsigned n = 0;
        auto add = [&](const char* name, unsigned offset, SceGxmAttributeFormat format, unsigned components) {
            const unsigned reg = resource(program, name);
            if (reg != ~0u) attrs[n++] = {0, uint16_t(offset), uint8_t(format), uint8_t(components), uint16_t(reg)};
        };
        // The clipped corners are View3D's ClipVertex as the CPU made them (render/guard_band.h): three scene::Vertex
        // and the weights; the rest, CompactVertex.
        const bool clipped = s == int(VertexStage::Clipped);
        if (clipped) {
            static const char* const names[3][4] = {{"a_pos0", "a_normal0", "a_uv0", "a_color0"},
                                                    {"a_pos1", "a_normal1", "a_uv1", "a_color1"},
                                                    {"a_pos2", "a_normal2", "a_uv2", "a_color2"}};
            for (unsigned k = 0; k < 3; ++k) {
                const unsigned at = unsigned(offsetof(ClipVertex, v)) + k * unsigned(sizeof(scene::Vertex));
                add(names[k][0], at + offsetof(scene::Vertex, pos), SCE_GXM_ATTRIBUTE_FORMAT_F32, 3);
                add(names[k][1], at + offsetof(scene::Vertex, normal), SCE_GXM_ATTRIBUTE_FORMAT_F32, 3);
                add(names[k][2], at + offsetof(scene::Vertex, uv), SCE_GXM_ATTRIBUTE_FORMAT_F32, 2);
                add(names[k][3], at + offsetof(scene::Vertex, color), SCE_GXM_ATTRIBUTE_FORMAT_U8N, 4);
            }
            add("a_weights", offsetof(ClipVertex, b), SCE_GXM_ATTRIBUTE_FORMAT_F32, 3);
        } else {
            add("a_pos", offsetof(CompactVertex, pos), SCE_GXM_ATTRIBUTE_FORMAT_F32, 3);
            add("a_normal", offsetof(CompactVertex, normal), SCE_GXM_ATTRIBUTE_FORMAT_S8N, 3);
            add("a_uv", offsetof(CompactVertex, uv), SCE_GXM_ATTRIBUTE_FORMAT_F32, 2);
            add("a_color", offsetof(CompactVertex, color), SCE_GXM_ATTRIBUTE_FORMAT_U8N, 4);
        }
        for (int w = 0; w < 2; ++w) {
            const SceGxmVertexStream stream{uint16_t(clipped ? sizeof(ClipVertex) : sizeof(CompactVertex)),
                                            uint16_t(w ? SCE_GXM_INDEX_SOURCE_INDEX_32BIT : SCE_GXM_INDEX_SOURCE_INDEX_16BIT)};
            vertex_programs_[s][w] = d.vertex_program(id, attrs, n, &stream, 1);
            if (!vertex_programs_[s][w]) LOG_WARN("gxm 3D: vertex stage %d's program (%u attributes) was not made", s, n);
            if (!vertex_programs_[s][w] && s >= kIntentVertex) intent_ = false;
        }
    }
    // The blur's pair.
    if (const SceGxmShaderPatcherId qv = d.register_program(shaders::quad_v_gxp), rf = d.register_program(shaders::resample_f_gxp); qv && rf) {
        const SceGxmProgram* program = sceGxmShaderPatcherGetProgramFromId(qv);
        const SceGxmVertexAttribute attrs[2] = {
            {0, uint16_t(offsetof(CompactVertex, pos)), uint8_t(SCE_GXM_ATTRIBUTE_FORMAT_F32), 3, uint16_t(resource(program, "a_pos"))},
            {0, uint16_t(offsetof(CompactVertex, uv)), uint8_t(SCE_GXM_ATTRIBUTE_FORMAT_F32), 2, uint16_t(resource(program, "a_uv"))}};
        const SceGxmVertexStream stream{sizeof(CompactVertex), uint16_t(SCE_GXM_INDEX_SOURCE_INDEX_32BIT)};
        quad_vertex_ = d.vertex_program(qv, attrs, 2, &stream, 1);
        SceGxmBlendInfo opaque{};
        opaque.colorMask = SCE_GXM_COLOR_MASK_ALL;
        opaque.colorFunc = opaque.alphaFunc = SCE_GXM_BLEND_FUNC_NONE;
        opaque.colorSrc = opaque.alphaSrc = SCE_GXM_BLEND_FACTOR_ONE;
        opaque.colorDst = opaque.alphaDst = SCE_GXM_BLEND_FACTOR_ZERO;
        resample_fragment_ = d.fragment_program(rf, qv, &opaque);
    }
    recorder().start(d);
    return true;
}

bool Gpu3D::resample(SDL_GPUTexture* src, SDL_GPUTexture* dst, int w, int h, const float (&u)[20], SDL_GPUBuffer* quad_vb,
                     SDL_GPUBuffer* quad_ib) {
    if (!quad_vertex_ || !resample_fragment_ || !src || !dst || !dst->surface.target || !quad_vb || !quad_ib) return false;
    Device& d = device();
    begin_frame(); // (the uniforms are taken before the scene begins: not from a frame not yet begun)
    void* uniforms = d.frame_alloc(sizeof u, 16);
    if (!uniforms) return false;
    std::memcpy(uniforms, u, sizeof u);
    scene_kind_ = kOtherTarget;
    begin_scene(dst, w, h);
    SceGxmContext* ctx = d.context();
    sceGxmSetVertexProgram(ctx, quad_vertex_);
    sceGxmSetFragmentProgram(ctx, resample_fragment_);
    sceGxmSetCullMode(ctx, SCE_GXM_CULL_NONE);
    sceGxmSetFrontDepthFunc(ctx, SCE_GXM_DEPTH_FUNC_ALWAYS);
    sceGxmSetFrontDepthWriteEnable(ctx, SCE_GXM_DEPTH_WRITE_DISABLED);
    sceGxmSetFrontDepthBias(ctx, 0, 0);
    sceGxmSetFrontStencilFunc(ctx, SCE_GXM_STENCIL_FUNC_ALWAYS, SCE_GXM_STENCIL_OP_KEEP, SCE_GXM_STENCIL_OP_KEEP, SCE_GXM_STENCIL_OP_KEEP, 0, 0);
    SceGxmTexture t = src->gxm;
    sceGxmTextureSetUAddrMode(&t, SCE_GXM_TEXTURE_ADDR_CLAMP);
    sceGxmTextureSetVAddrMode(&t, SCE_GXM_TEXTURE_ADDR_CLAMP);
    sceGxmTextureSetMinFilter(&t, SCE_GXM_TEXTURE_FILTER_LINEAR);
    sceGxmTextureSetMagFilter(&t, SCE_GXM_TEXTURE_FILTER_LINEAR);
    sceGxmSetFragmentTexture(ctx, 0, &t);
    sceGxmSetFragmentUniformBuffer(ctx, 0, uniforms);
    sceGxmSetVertexStream(ctx, 0, quad_vb->data);
    sceGxmDraw(ctx, SCE_GXM_PRIMITIVE_TRIANGLES, SCE_GXM_INDEX_FORMAT_U32, quad_ib->data, 6);
    end_scene();
    src->last_frame = quad_vb->last_frame = quad_ib->last_frame = d.frame();
    return true;
}

void Gpu3D::destroy() {
    recorder().stop();
    for (auto& [t, when] : released_) {
        delete[] t->faces;
        delete t;
    }
    released_.clear();
    for (auto& [k, p] : pipelines_) delete p; // (the patcher's programs go with the device)
    pipelines_.clear();
    r2d_ = nullptr;
}

SDL_GPUGraphicsPipeline* Gpu3D::pipeline(const PipelineKey& key) {
    // (Bit 63: the reflection pass's cube-only program, set_env_cube; bit 62: the intent one for a sphere map,
    // set_env_sphere. PipelineKey::pack's own bits end at 42.)
    const bool sphere = key.env_refl && env_sphere_ && intent_;
    const bool cube = key.env_refl && !sphere && env_cube_ && env_cube_id_;
    const u64 packed = key.pack() | (cube ? 1ull << 63 : 0ull) | (sphere ? 1ull << 62 : 0ull);
    const std::lock_guard<std::mutex> lock(pipelines_m_); // (the recording threads' views ask too)
    auto it = pipelines_.find(packed);
    if (it != pipelines_.end()) return it->second;
    SDL_GPUGraphicsPipeline* p = make_pipeline(key);
    pipelines_.emplace(packed, p); // (failures too: not tried again every draw)
    return p;
}

SDL_GPUGraphicsPipeline* Gpu3D::make_pipeline(const PipelineKey& key) {
    const PipelineState st = pipeline_state(key, SDL_GPU_TEXTUREFORMAT_D24_UNORM_S8_UINT, true);
    const bool sphere = st.fragment == FragmentStage::EnvRefl && env_sphere_ && intent_;
    const bool cube = st.fragment == FragmentStage::EnvRefl && !sphere && env_cube_ && env_cube_id_;
    // The intent programs (intent()) for the stages that have them: the fragment program, the one for a draw with a texture
    // region (the Plain and Opaque stages: the pass encoder picks), the vertex program whose varyings they read, and
    // whether the draws take the lean vertex programs by their lighting. The other stages (the full model_frag, the wheel
    // blurs' FX, the depth and alpha programs, a reflection read from the gradient or a sphere map, the guard band's
    // pieces) keep the exact pair; of those, the Model stage's pipelines that write no colour and the Fx stage's have
    // intent programs for the draws that can take them (SDL_GPUGraphicsPipeline::Alt, below).
    int ivs = -1, ifs = -1, ifs_region = -1;
    bool lean = st.vertex == VertexStage::Fast;
    if (intent_ && (st.vertex == VertexStage::Fast || st.vertex == VertexStage::Model)) {
        ivs = kIntentVertex, lean = true;
        switch (st.fragment) {
        case FragmentStage::FastOpaque: ifs = kIntentOpaque; break;
        case FragmentStage::FastPlain: ifs = kIntentTest; break;
        case FragmentStage::FastUvrOpaque: ifs = kIntentOpaqueUvr; break;
        case FragmentStage::FastUvr: ifs = kIntentTestUvr; break;
        case FragmentStage::Opaque: ifs = kIntentOpaque, ifs_region = kIntentOpaqueUvr; break;
        case FragmentStage::Plain: ifs = kIntentFade, ifs_region = kIntentFadeUvr; break;
        // (The wet road's picture is unlit whatever the lighting block says: model_f.cg's GS_FILTER.)
        case FragmentStage::Filter: ifs = kIntentFilter, ivs = kIntentUnlit, lean = false; break;
        case FragmentStage::EnvRefl:
            if (sphere) ifs = kIntentEnvSphere, ivs = kIntentEnv;
            else if (cube) ifs = kIntentEnvCube, ivs = kIntentEnv;
            lean = false;
            break;
        default: break;
        }
        if (ifs < 0) ivs = -1, lean = st.vertex == VertexStage::Fast;
        // A pass that discards (the alpha test, the far plane, DrawItem::fade) whose pipeline leaves a pixel as it was
        // when the source is nothing: its blend adds the source to the destination kept whole (with a source of 0,
        // one minus its alpha or colour is the whole too), and no depth or stencil is written. Its programs blend the
        // failing pixels at no weight in place of the discard, the same picture: a discard takes the pixel out of the
        // GPU's deferred shading, a blend does not. A course's tyre marks and lines over its road are such passes
        // (scene::kAlphaBlend | kAlphaTest | kNoDepthWrite), and GS AFAIL RGB_ONLY's failing half.
        // GT3R_GXM_KEEP=0 (through args.txt's --env): the discard, to compare.
        auto whole = [](SDL_GPUBlendFactor f) {
            return f == SDL_GPU_BLENDFACTOR_ONE || f == SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA || f == SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_COLOR;
        };
        const SDL_GPUColorTargetBlendState& sb = st.blend;
        const bool alpha_written = !sb.enable_color_write_mask || (sb.color_write_mask & SDL_GPU_COLORCOMPONENT_A);
        const SDL_GPUStencilOpState& so = st.depth_stencil.front_stencil_state;
        const bool stencil_kept = !st.depth_stencil.enable_stencil_test ||
                                  (so.fail_op == SDL_GPU_STENCILOP_KEEP && so.depth_fail_op == SDL_GPU_STENCILOP_KEEP && so.pass_op == SDL_GPU_STENCILOP_KEEP);
        static const bool keep_on = [] {
            const char* e = std::getenv("GT3R_GXM_KEEP");
            return !(e && *e == '0');
        }();
        if (keep_on && sb.enable_blend && sb.color_blend_op == SDL_GPU_BLENDOP_ADD && whole(sb.dst_color_blendfactor) &&
            (!alpha_written || (sb.alpha_blend_op == SDL_GPU_BLENDOP_ADD && whole(sb.dst_alpha_blendfactor))) &&
            !st.depth_stencil.enable_depth_write && stencil_kept) {
            auto kept = [](int f) {
                return f == kIntentTest ? int(kIntentTestKeep) : f == kIntentTestUvr ? int(kIntentTestUvrKeep)
                       : f == kIntentFade ? int(kIntentFadeKeep) : f == kIntentFadeUvr ? int(kIntentFadeUvrKeep) : f;
            };
            ifs = kept(ifs), ifs_region = kept(ifs_region);
        }
    }
    const int vslot = ivs >= 0 ? ivs : int(st.vertex);
    const SceGxmShaderPatcherId vid = vertex_ids_[vslot];
    const SceGxmShaderPatcherId fid = ifs >= 0 ? intent_fragment_ids_[ifs] : cube ? env_cube_id_ : fragment_ids_[int(st.fragment)];
    if (!vid || !fid) {
        LOG_INFO("gxm 3D: no shaders for vertex stage %d, fragment stage %d (key %011llx): not drawn", int(st.vertex), int(st.fragment),
                 static_cast<unsigned long long>(key.pack()));
        return nullptr;
    }
    SceGxmBlendInfo blend{};
    const SDL_GPUColorTargetBlendState& b = st.blend;
    const SDL_GPUColorComponentFlags mask =
        b.enable_color_write_mask ? b.color_write_mask
                                  : SDL_GPU_COLORCOMPONENT_R | SDL_GPU_COLORCOMPONENT_G | SDL_GPU_COLORCOMPONENT_B | SDL_GPU_COLORCOMPONENT_A;
    blend.colorMask = uint8_t(((mask & SDL_GPU_COLORCOMPONENT_R) ? SCE_GXM_COLOR_MASK_R : 0) | ((mask & SDL_GPU_COLORCOMPONENT_G) ? SCE_GXM_COLOR_MASK_G : 0) |
                              ((mask & SDL_GPU_COLORCOMPONENT_B) ? SCE_GXM_COLOR_MASK_B : 0) | ((mask & SDL_GPU_COLORCOMPONENT_A) ? SCE_GXM_COLOR_MASK_A : 0));
    if (b.enable_blend) {
        blend.colorFunc = gxm_op(b.color_blend_op), blend.alphaFunc = gxm_op(b.alpha_blend_op);
        blend.colorSrc = gxm_factor(b.src_color_blendfactor), blend.colorDst = gxm_factor(b.dst_color_blendfactor);
        blend.alphaSrc = gxm_factor(b.src_alpha_blendfactor), blend.alphaDst = gxm_factor(b.dst_alpha_blendfactor);
    } else {
        blend.colorFunc = blend.alphaFunc = SCE_GXM_BLEND_FUNC_NONE;
        blend.colorSrc = blend.alphaSrc = SCE_GXM_BLEND_FACTOR_ONE;
        blend.colorDst = blend.alphaDst = SCE_GXM_BLEND_FACTOR_ZERO;
    }
    auto* p = new SDL_GPUGraphicsPipeline;
    p->fragment = device().fragment_program(fid, vid, &blend);
    if (ifs_region >= 0) p->fragment_region = device().fragment_program(intent_fragment_ids_[ifs_region], vid, &blend);
    // The wet road's composite over its mask's triangles (PassEncoder::set_wet) goes through a Fast stage's pipeline
    // that blends by the frame alpha: the same blend of the colour, and the alpha left at nothing, so that a second
    // triangle of the mask on a pixel adds nothing there.
    if (wet_one_pass_ && ifs >= 0 && b.enable_blend && b.src_color_blendfactor == SDL_GPU_BLENDFACTOR_DST_ALPHA &&
        (st.fragment == FragmentStage::FastPlain || st.fragment == FragmentStage::FastUvr || st.fragment == FragmentStage::FastOpaque ||
         st.fragment == FragmentStage::FastUvrOpaque)) {
        SceGxmBlendInfo wet = blend;
        wet.colorMask = SCE_GXM_COLOR_MASK_ALL;
        wet.alphaFunc = SCE_GXM_BLEND_FUNC_ADD, wet.alphaSrc = wet.alphaDst = SCE_GXM_BLEND_FACTOR_ZERO;
        p->fragment_wet = device().fragment_program(intent_fragment_ids_[kIntentWet], vid, &wet), p->wet_slot = u8(kIntentWet);
    }
    p->vertex16 = vertex_programs_[vslot][0];
    p->vertex32 = vertex_programs_[vslot][1];
    p->vertex_slot = u8(vslot);
    p->fragment_slot = u8(ifs >= 0 ? ifs : cube ? int(kFragEnvCube) : int(st.fragment));
    p->region_slot = u8(ifs_region >= 0 ? ifs_region : p->fragment_slot);
    // (The lean programs write their stage's outputs, every one: the fragment program linked to it reads them alike. The
    // exact ones have no program of their own for a material without a specular term.)
    if (lean) {
        const int slots[3] = {ivs >= 0 ? kIntentUnlit : kLeanUnlit, ivs >= 0 ? kIntentLights : kLeanLights,
                              ivs >= 0 ? kIntentLightsFlat : kLeanLights};
        for (int k = 0; k < 3; ++k) {
            p->lean_slot[k] = u8(slots[k]);
            for (int w = 0; w < 2; ++w) p->lean[k][w] = vertex_programs_[slots[k]][w];
        }
    }
    if (!p->fragment || !p->vertex16 || !p->vertex32 || (ifs_region >= 0 && !p->fragment_region)) {
        LOG_WARN("gxm 3D: no pipeline for vertex stage %d, fragment stage %d (key %011llx): not drawn", int(st.vertex), int(st.fragment),
                 static_cast<unsigned long long>(key.pack()));
        delete p;
        return nullptr;
    }
    // The intent programs for the draws of this stage that can take them (the pass encoder's alt_draw): the tests alone
    // where the Model stage writes no colour, the spin blur in the Fx stage. Without them the exact pair draws all.
    const int alt_kind = !intent_ || ifs >= 0 || st.vertex != VertexStage::Model ? 0
                         : st.fragment == FragmentStage::Model && blend.colorMask == 0 ? 1
                         : st.fragment == FragmentStage::Fx ? 2
                                                            : 0;
    if (alt_kind) {
        SDL_GPUGraphicsPipeline::Alt& a = p->alt;
        const SceGxmShaderPatcherId ivid = vertex_ids_[kIntentVertex];
        const int afs = alt_kind == 1 ? int(kIntentMask) : int(kIntentWheel);
        a.fragment = device().fragment_program(intent_fragment_ids_[afs], ivid, &blend);
        if (alt_kind == 1) a.fragment_region = device().fragment_program(intent_fragment_ids_[kIntentMaskUvr], ivid, &blend);
        a.fragment_slot = u8(afs), a.region_slot = u8(alt_kind == 1 ? int(kIntentMaskUvr) : afs);
        a.vertex_slot = u8(kIntentVertex);
        const int slots[3] = {kIntentUnlit, kIntentLights, kIntentLightsFlat};
        for (int w = 0; w < 2; ++w) a.vertex[w] = vertex_programs_[kIntentVertex][w];
        for (int k = 0; k < 3; ++k) {
            a.lean_slot[k] = u8(slots[k]);
            for (int w = 0; w < 2; ++w) a.lean[k][w] = vertex_programs_[slots[k]][w];
        }
        if (a.fragment && (alt_kind != 1 || a.fragment_region)) a.kind = u8(alt_kind);
    }
    p->primitive = st.lines ? SCE_GXM_PRIMITIVE_LINES : SCE_GXM_PRIMITIVE_TRIANGLES;
    // SDL_GPU's front faces are counter-clockwise with y up; the viewport turns y down (begin_scene).
    p->cull = st.raster.cull_mode == SDL_GPU_CULLMODE_BACK    ? SCE_GXM_CULL_CW
              : st.raster.cull_mode == SDL_GPU_CULLMODE_FRONT ? SCE_GXM_CULL_CCW
                                                              : SCE_GXM_CULL_NONE;
    const SDL_GPUDepthStencilState& ds = st.depth_stencil;
    p->depth_func = ds.enable_depth_test ? gxm_depth(ds.compare_op) : SCE_GXM_DEPTH_FUNC_ALWAYS;
    p->depth_write = ds.enable_depth_write ? SCE_GXM_DEPTH_WRITE_ENABLED : SCE_GXM_DEPTH_WRITE_DISABLED;
    if (st.raster.enable_depth_bias) {
        p->bias_units = int(std::lround(st.raster.depth_bias_constant_factor));
        p->bias_factor = int(std::lround(st.raster.depth_bias_slope_factor * 16.0f));
    }
    if (ds.enable_stencil_test) {
        const SDL_GPUStencilOpState& s = ds.front_stencil_state;
        p->stencil_func = gxm_stencil(s.compare_op);
        p->stencil_fail = gxm_stencil_op(s.fail_op), p->depth_fail = gxm_stencil_op(s.depth_fail_op);
        p->stencil_pass = gxm_stencil_op(s.pass_op);
        p->stencil_compare = ds.compare_mask, p->stencil_write = ds.write_mask;
    }
    return p;
}

void* Gpu3D::alloc(size_t bytes, size_t align, Pool*& pool, bool video_first) {
    Device& d = device();
    Pool* order[2] = {&d.cdram(), &d.main_memory()};
    if (!video_first) std::swap(order[0], order[1]);
    for (Pool* p : order)
        if (void* m = p->allocate(bytes, align)) {
            pool = p;
            return m;
        }
    pool = nullptr;
    return nullptr;
}

SDL_GPUTexture* Gpu3D::create_texture(unsigned w, unsigned h, unsigned levels, bool target, bool cube) {
    if (w == 0 || h == 0 || w > 4096 || h > 4096) return nullptr;
    auto* t = new SDL_GPUTexture;
    t->width = w, t->height = h, t->levels = std::max(levels, 1u), t->cube = cube;
    t->stride = level_stride(w);
    size_t bytes = 0;
    for (unsigned k = 0, lw = w, lh = h; k < t->levels; ++k, lw = std::max(lw / 2, 1u), lh = std::max(lh / 2, 1u))
        bytes += size_t(level_stride(lw)) * lh;
    if (cube) bytes *= 6;
    t->bytes = bytes;
    t->data = alloc(bytes, 256, t->pool, true);
    if (!t->data || (target && t->pool != &device().cdram())) {
        if (t->data) t->pool->release(t->data);
        delete t;
        LOG_WARN("gxm 3D: no memory for a %ux%u texture (%zu KB)", w, h, bytes / 1024);
        return nullptr;
    }
    std::memset(t->data, 0, bytes);
    const int r = cube ? sceGxmTextureInitCube(&t->gxm, t->data, t->format, w, h, t->levels - 1)
                       : sceGxmTextureInitLinear(&t->gxm, t->data, t->format, w, h, t->levels - 1);
    if (r < 0) {
        t->pool->release(t->data);
        delete t;
        LOG_WARN("gxm 3D: sceGxmTextureInit %ux%u: %#x", w, h, unsigned(r));
        return nullptr;
    }
    if (target) {
        t->surface.width = w, t->surface.height = h;
        t->surface.target = device().render_target(w, h);
        const unsigned samples = (w + 31u) / 32u * 32u; // (a tiled depth surface's stride: a multiple of 32 samples)
        Pool* dpool = nullptr;
        void* depth = alloc(size_t(samples) * ((h + 31u) / 32u * 32u) * 4u, 256, dpool, true);
        if (!t->surface.target || !depth ||
            sceGxmColorSurfaceInit(&t->surface.color, SCE_GXM_COLOR_FORMAT_A8B8G8R8, SCE_GXM_COLOR_SURFACE_LINEAR, SCE_GXM_COLOR_SURFACE_SCALE_NONE,
                                   SCE_GXM_OUTPUT_REGISTER_SIZE_32BIT, w, h, t->stride / 4, t->data) < 0 ||
            sceGxmDepthStencilSurfaceInit(&t->depth, SCE_GXM_DEPTH_STENCIL_FORMAT_S8D24, SCE_GXM_DEPTH_STENCIL_SURFACE_TILED, samples, depth,
                                          nullptr) < 0) {
            if (depth) dpool->release(depth);
            t->pool->release(t->data);
            delete t;
            LOG_WARN("gxm 3D: no render target for %ux%u", w, h);
            return nullptr;
        }
        t->depth_pool = dpool, t->depth_data = depth;
        sceGxmDepthStencilSurfaceSetBackgroundDepth(&t->depth, 0.0f); // (the far plane: View3D's depth is reversed)
        sceGxmDepthStencilSurfaceSetBackgroundStencil(&t->depth, 0);
        t->surface.depth = &t->depth;
    }
    return t;
}

void Gpu3D::release_texture(SDL_GPUTexture* t) {
    if (!t) return;
    Device& d = device();
    if (t->pool && t->data) d.release_later(*t->pool, t->data);
    if (t->depth_pool && t->depth_data) d.release_later(*t->depth_pool, t->depth_data);
    // The struct goes a frame later: the memory waits for the GPU (release_later), the descriptor for this frame's draws
    // on the CPU. (A descriptor freed while still bound gave the GPU a base in the pool with a garbage size and format:
    // texture reads past the pool's end, and a GPU crash that took the whole system down.)
    const uint64_t now = d.frame();
    size_t kept = 0;
    for (auto& [old, when] : released_) {
        if (when < now) {
            delete[] old->faces;
            delete old;
        } else {
            released_[kept++] = {old, when};
        }
    }
    released_.resize(kept);
    t->pool = t->depth_pool = nullptr, t->data = t->depth_data = nullptr;
    released_.emplace_back(t, now);
}

bool Gpu3D::prepare_write(SDL_GPUTexture* t, bool cycle) {
    if (!in_use(t->last_frame)) return true;
    if (!cycle || !t->pool || t->surface.target) {
        device().finish(); // (rare: a texture rewritten in place while a frame in flight draws with it)
        return true;
    }
    Pool* pool = nullptr;
    void* data = alloc(t->bytes, 256, pool, true);
    if (!data) {
        device().finish();
        return true;
    }
    device().release_later(*t->pool, t->data);
    t->pool = pool, t->data = data;
    sceGxmTextureSetData(&t->gxm, data);
    t->last_frame = 0;
    return true;
}

void Gpu3D::write_level(SDL_GPUTexture* t, unsigned level, unsigned face, const u32* rgba) {
    if (level >= t->levels) return;
    size_t at = 0, face_bytes = 0;
    unsigned lw = t->width, lh = t->height;
    for (unsigned k = 0, w = t->width, h = t->height; k < t->levels; ++k, w = std::max(w / 2, 1u), h = std::max(h / 2, 1u)) {
        if (k < level) at += size_t(level_stride(w)) * h;
        if (k == level) lw = w, lh = h;
        face_bytes += size_t(level_stride(w)) * h;
    }
    at += face_bytes * face;
    auto* dst = static_cast<u8*>(t->data) + at;
    const unsigned stride = level_stride(lw);
    for (unsigned y = 0; y < lh; ++y) std::memcpy(dst + size_t(y) * stride, rgba + size_t(y) * lw, size_t(lw) * 4);
}

SDL_GPUTexture* Gpu3D::create_sampled(unsigned w, unsigned h) {
    if (w == 0 || h == 0 || w > 4096 || h > 4096) return nullptr;
    auto* t = new SDL_GPUTexture;
    t->width = w, t->height = h;
    return t;
}

bool Gpu3D::upload(SDL_GPUTexture* t, const u32* rgba, const std::vector<std::vector<u32>>* levels, bool mipmaps, bool cycle,
                   u8 coverage_ref) {
    if (!t || !rgba || t->surface.target || t->cube) return false;
    const u32 w = t->width, h = t->height;
    // The levels: the prepared ones when they are the whole chain, else made as the desktop makes them.
    const bool mips = mipmaps && power_of_two(w) && power_of_two(h) && (w > 1 || h > 1);
    std::vector<std::vector<u32>> made;
    if (mips && (!levels || levels->size() + 1 != mip_levels(w, h))) {
        made = prepare_texture(BlockFormat::None, w, h, rgba, {}, false, coverage_ref).texels;
        levels = &made;
    }
    const unsigned count = mips ? unsigned(levels->size()) + 1 : 1;
    static Palette palette; // (the render thread's)
    const size_t n = size_t(w) * h;
    const unsigned bits = !palette.build(rgba, n, 256) ? 32 : palette.size() <= 16 ? 4 : 8; // (one pass: the palette 16 allowed gives)
    const TextureLayout layout = texture_layout(w, h, bits, count);
    const size_t palette_at = (layout.bytes + 63) & ~size_t(63);
    const size_t bytes = bits == 32 ? layout.bytes : palette_at + (bits == 4 ? 16u : 256u) * 4u;

    static std::vector<u8> scratch; // (packed in cached memory, then copied once: GPU memory is uncached)
    scratch.assign(bytes, 0);
    for (unsigned k = 0; k < layout.levels; ++k) {
        const u32 lw = std::max(w >> k, 1u), lh = std::max(h >> k, 1u);
        pack_level(layout, k == 0 ? rgba : (*levels)[k - 1].data(), lw, lh, bits == 32 ? nullptr : &palette, scratch.data() + layout.offsets[k]);
    }
    if (bits != 32) std::memcpy(scratch.data() + palette_at, palette.colors(), size_t(palette.size()) * 4);

    // The memory: this texture's own again when it is the size and no frame in flight reads it (or it waits for them).
    if (t->data && (t->bytes != bytes || (in_use(t->last_frame) && cycle))) {
        device().release_later(*t->pool, t->data);
        t->data = nullptr, t->pool = nullptr;
    } else if (t->data && in_use(t->last_frame)) {
        device().finish();
    }
    if (!t->data) {
        t->data = alloc(bytes, 256, t->pool, true);
        if (!t->data) {
            LOG_WARN("gxm 3D: no memory for a %ux%u texture (%zu KB)", w, h, bytes / 1024);
            return false;
        }
        t->bytes = bytes;
    }
    std::memcpy(t->data, scratch.data(), bytes);
    t->last_frame = 0;
    t->format = bits == 4 ? SCE_GXM_TEXTURE_FORMAT_P4_ABGR : bits == 8 ? SCE_GXM_TEXTURE_FORMAT_P8_ABGR : SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR;
    t->levels = layout.levels;
    t->stride = layout.stride * bits / 8;
    const int r = layout.swizzled ? sceGxmTextureInitSwizzled(&t->gxm, t->data, t->format, w, h, layout.levels - 1)
                                  : sceGxmTextureInitLinear(&t->gxm, t->data, t->format, w, h, 0);
    if (r < 0) {
        LOG_WARN("gxm 3D: sceGxmTextureInit %ux%u (%u bits): %#x", w, h, bits, unsigned(r));
        return false;
    }
    if (bits != 32) sceGxmTextureSetPalette(&t->gxm, static_cast<u8*>(t->data) + palette_at);
    return true;
}

SDL_GPUBuffer* Gpu3D::create_buffer(u32 bytes, bool vertices) {
    auto* b = new SDL_GPUBuffer;
    b->vertices = vertices;
    b->size = vertices ? compact_size(bytes) : bytes;
    b->data = alloc(std::max<u32>(b->size, 16), 16, b->pool, true);
    if (!b->data) {
        LOG_WARN("gxm 3D: no memory for a buffer of %u KB", b->size / 1024);
        delete b;
        return nullptr;
    }
    return b;
}

void Gpu3D::release_buffer(SDL_GPUBuffer* b) {
    if (!b) return;
    if (b->pool && b->data) device().release_later(*b->pool, b->data);
    delete b;
}

bool Gpu3D::write_buffer(SDL_GPUBuffer* b, const void* data, u32 bytes, u32 offset, bool cycle) {
    if (!b || !b->data) return false;
    const u32 size = b->vertices ? compact_size(bytes) : bytes, at = b->vertices ? compact_size(offset) : offset;
    if (at + size > b->size) return false;
    if (in_use(b->last_frame)) {
        Pool* pool = nullptr;
        void* fresh = cycle ? alloc(b->size, 16, pool, true) : nullptr;
        if (fresh) { // (what the write leaves out is left undefined, as SDL_GPU's cycling leaves it)
            device().release_later(*b->pool, b->data);
            b->pool = pool, b->data = fresh;
        } else {
            device().finish();
        }
        b->last_frame = 0;
    }
    if (b->vertices) compact_vertices(data, bytes / 36u, reinterpret_cast<CompactVertex*>(static_cast<u8*>(b->data) + at));
    else std::memcpy(static_cast<u8*>(b->data) + at, data, size);
    return true;
}

SDL_GPUTexture* Gpu3D::create_cube_target(unsigned size) {
    if (!power_of_two(size) || size < 16 || size > 1024) return nullptr;
    auto* t = new SDL_GPUTexture;
    t->width = t->height = size, t->cube = true;
    const size_t face = (size_t(size) * size * 4 + 2047) & ~size_t(2047); // (a large cube face: padded to 2 KiB)
    t->bytes = face * 6;
    t->data = alloc(t->bytes, 2048, t->pool, true);
    const unsigned samples = (size + 31u) / 32u * 32u;
    void* depth = alloc(size_t(samples) * samples * 4u, 256, t->depth_pool, true);
    Device& d = device();
    SceGxmRenderTarget* target = d.render_target(size, size);
    bool ok = t->data && depth && target && t->pool == &d.cdram() &&
              sceGxmTextureInitCube(&t->gxm, t->data, t->format, size, size, 0) >= 0 &&
              sceGxmDepthStencilSurfaceInit(&t->depth, SCE_GXM_DEPTH_STENCIL_FORMAT_S8D24, SCE_GXM_DEPTH_STENCIL_SURFACE_TILED, samples, depth, nullptr) >= 0;
    if (ok) {
        t->faces = new gt3r::render::gxm::Surface[6];
        for (int f = 0; f < 6 && ok; ++f) {
            Surface& s = t->faces[f];
            s.target = target, s.width = s.height = size, s.depth = &t->depth;
            ok = sceGxmColorSurfaceInit(&s.color, SCE_GXM_COLOR_FORMAT_A8B8G8R8, SCE_GXM_COLOR_SURFACE_SWIZZLED, SCE_GXM_COLOR_SURFACE_SCALE_NONE,
                                        SCE_GXM_OUTPUT_REGISTER_SIZE_32BIT, size, size, size, static_cast<u8*>(t->data) + face * f) >= 0;
        }
    }
    t->depth_data = depth;
    if (!ok) {
        LOG_WARN("gxm 3D: no %u-texel cube target", size);
        release_texture(t);
        return nullptr;
    }
    sceGxmDepthStencilSurfaceSetBackgroundDepth(&t->depth, 0.0f);
    sceGxmDepthStencilSurfaceSetBackgroundStencil(&t->depth, 0);
    std::memset(t->data, 0, t->bytes);
    return t;
}

SDL_GPUTexture* Gpu3D::create_cube_copy(const SDL_GPUTexture& cube) {
    auto* t = new SDL_GPUTexture;
    t->width = cube.width, t->height = cube.height, t->cube = true, t->bytes = cube.bytes;
    t->data = alloc(t->bytes, 2048, t->pool, true);
    if (!t->data || sceGxmTextureInitCube(&t->gxm, t->data, t->format, t->width, t->height, 0) < 0) {
        release_texture(t);
        return nullptr;
    }
    return t;
}

void Gpu3D::begin_frame() { r2d_->begin_frame(); }

namespace {
thread_local int t_scene_w = 0, t_scene_h = 0; // (Gpu3D::set_scene_size)
}
void Gpu3D::set_scene_size(int w, int h) { t_scene_w = w, t_scene_h = h; }
void Gpu3D::scene_size(int& w, int& h) { w = t_scene_w, h = t_scene_h; }

void Gpu3D::set_viewport(SceGxmContext* ctx, int w, int h) const {
    const float hw = float(w) * 0.5f, hh = float(h) * 0.5f;
    float lo = 0.0f, hi = 1.0f; // (clip z in [0, 1], as SDL_GPU's)
    if (backdrop_last_) view3d_internal::depth_slice_range(view3d_internal::kBackdropSlices, view3d_internal::kBackdropSlices, lo, hi);
    sceGxmSetViewport(ctx, hw, hw, hh, -hh, lo, hi - lo);
    set_scene_size(w, h);
}

void Gpu3D::begin_scene(SDL_GPUTexture* target, int w, int h, int face) {
    device().run_recorded(); // (the scenes recorded before this one first)
    r2d_->end_scene();
    Device& d = device();
    d.begin_scene(face >= 0 && target->faces ? &target->faces[face] : &target->surface);
    SceGxmContext* ctx = d.context();
    set_viewport(ctx, w, h);
    sceGxmSetRegionClip(ctx, SCE_GXM_REGION_CLIP_OUTSIDE, 0, 0, unsigned(w - 1), unsigned(h - 1));
    target->last_frame = d.frame();
    ++counts_[scene_kind_].scenes;
}

void Gpu3D::end_scene() { device().end_scene(); }

// The 3D's draws inside the display buffer's scene (the 2D renderer's): no scene begun or ended when one is open there.
// The display's depth and stencil start from the 3D's background values (gxm_device.cpp), which the 2D never writes.
bool Gpu3D::begin_display_scene(int w, int h) {
    device().run_recorded();
    if (!r2d_->begin_3d()) return false;
    SceGxmContext* ctx = device().context();
    set_viewport(ctx, w, h);
    sceGxmSetRegionClip(ctx, SCE_GXM_REGION_CLIP_OUTSIDE, 0, 0, unsigned(w - 1), unsigned(h - 1));
    ++counts_[scene_kind_].scenes;
    return true;
}


// The period's counts, a line a kind of scene: "GPU 3D: main view, 1.0 scenes a frame (intent); fragment: i_opaque 412
// draws 38.1k triangles, ...; vertex: ...", a frame's means, the programs in the order of their triangles.
void Gpu3D::log_counts(uint64_t frames) {
    static const char* const kVertexNames[kVertexPrograms] = {"model", "clipped", "copy", "depth", "fast", "fast_unlit", "fast_lights",
                                                              "i", "i_unlit", "i_lights", "i_lights_flat", "i_env"};

    static const char* const kKinds[kSceneKinds] = {"main view", "env cube", "other targets"};
    const double n = double(frames ? frames : 1);
    auto list = [&](const u32* draws, const u32* triangles, const char* const* names, int count) {
        std::string out;
        bool done[kFragmentPrograms] = {};
        for (;;) {
            int best = -1;
            for (int i = 0; i < count; ++i)
                if (!done[i] && draws[i] && (best < 0 || triangles[i] > triangles[best])) best = i;
            if (best < 0) break;
            done[best] = true;
            char text[96];
            std::snprintf(text, sizeof text, "%s%s %.0f draws %.1fk triangles", out.empty() ? "" : ", ", names[best], double(draws[best]) / n,
                          double(triangles[best]) / n / 1000.0);
            out += text;
        }
        return out;
    };
    for (int k = 0; k < kSceneKinds; ++k) {
        const Counts& c = counts_[k];
        if (!c.scenes) continue;
        LOG_INFO("GPU 3D: %s, %.1f scenes a frame (%s%s); fragment: %s; vertex: %s", kKinds[k], double(c.scenes) / n,
                 intent_ ? "intent" : "exact", trilinear_ ? "" : ", nearest mip", list(c.fragment_draws, c.fragment_triangles, kFragmentNames, kFragmentPrograms).c_str(),
                 list(c.vertex_draws, c.vertex_triangles, kVertexNames, kVertexPrograms).c_str());
    }
    for (Counts& c : counts_) c = {};
    if (recorder().threads()) {
        // The recording threads (render/gxm/recorder.h): their lists a frame, their time in them, and how long the main
        // thread waited for lists it came to run.
        uint64_t work = 0, wait = 0;
        uint32_t jobs = 0;
        recorder().take_times(work, wait, jobs);
        LOG_INFO("GPU threads: %u recording; a frame: %.1f lists, %.2f ms recording (all threads), the main thread waited %.2f ms",
                 recorder().threads(), double(jobs) / n, double(work) / 1e3 / n, double(wait) / 1e3 / n);
        // What running the recorded scenes took of the main thread (View3D::run_recorded, finish): the parts of the
        // race's "its finish" (the Frames line), the scenes into targets and the view on the display apart.
        Recorder::MainTimes& m = recorder().main_times;
        const auto ms = [&](uint64_t us) { return double(us) / 1e3 / n; };
        const Recorder::RunTimes& o = m.run[0];
        const Recorder::RunTimes& v = m.run[1];
        LOG_INFO("GPU threads: the main thread's ms a frame running the lists: %.1f scenes into targets: begin %.2f, clear %.2f, waiting "
                 "%.2f, run %.2f, end %.2f; the view on the display, %.1f lists: begin %.2f, clear %.2f, waiting %.2f, run %.2f, end %.2f; "
                 "the overlay's 2D made ready before them %.2f, drawn %.2f; the view's finish %.2f in all (%.1f a frame)%s",
                 double(o.scenes) / n, ms(o.begin_us), ms(o.clear_us), ms(o.wait_us), ms(o.execute_us), ms(o.end_us), double(v.lists) / n,
                 ms(v.begin_us), ms(v.clear_us), ms(v.wait_us), ms(v.execute_us), ms(v.end_us), ms(m.overlay_ready_us), ms(m.overlay_us), ms(m.finish_us),
                 double(m.finishes) / n, device().serial() ? " (GT3R_GXM_SERIAL: a scene's end waits for the GPU)" : "");
        if (const Recorder::SplitTimes& sp = m.split; sp.frames) {
            // The view's scene in several lists (GT3R_GXM_SPLIT): each part's draw units, its recording time and how
            // long after the scene was given it began, means over the pictures split.
            std::string parts;
            const double f = double(sp.frames);
            for (unsigned k = 0; k < sp.parts; ++k) {
                char text[96];
                std::snprintf(text, sizeof text, "%s%.0f units in %.2f ms from %.2f", k ? ", " : "", double(sp.units[k]) / f,
                              double(sp.work_us[k]) / 1e3 / f, double(sp.start_us[k]) / 1e3 / f);
                parts += text;
            }
            LOG_INFO("GPU threads: the view's scene in %u lists in %.1f pictures a frame: %s", sp.parts, f / n, parts.c_str());
        }
        m = {};
    }
}

void Gpu3D::end_display_scene() { r2d_->end_3d(); }

} // namespace gt3r::render::gxm

#endif
