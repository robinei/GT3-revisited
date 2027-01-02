#pragma once
// The Vita's 3D on its GXM device (docs/VITA.md in GT4 Revisited, "The native 3D"): the objects behind SDL_GPU's handle types,
// which the renderer's classes (GpuContext, GpuModel, View3D) hold through the same pointers as on the desktop, and Gpu3D,
// what those classes' Vita halves share: memory, programs, pipelines and scenes on the 2D renderer's device.
//
// SDL declares the handle types and defines none but SDL_GPUDevice (its Vita build has no GPU backend), so they are defined
// here. GpuContext::device() is an opaque pointer that never reaches SDL.
#if defined(__vita__)
#include "base/bytes.h"
#include "render/gxm/gxm_device.h"
#include "render/pipeline_state.h"

#include <SDL3/SDL_gpu.h>
#include <psp2/gxm.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

struct SDL_GPUTexture {
    SceGxmTexture gxm{};
    gt3r::render::gxm::Pool* pool = nullptr; // data's (null: memory not this texture's own)
    void* data = nullptr;
    size_t bytes = 0;
    unsigned width = 0, height = 0, levels = 1;
    unsigned stride = 0; // bytes a row of level 0
    SceGxmTextureFormat format = SCE_GXM_TEXTURE_FORMAT_U8U8U8U8_ABGR;
    bool cube = false;
    // A render target (GpuContext::create_target, View3D's): the colour surface over `data`, and the depth and stencil
    // surface its 3D scenes draw with (none stored: its contents stay on the chip).
    gt3r::render::gxm::Surface surface{};
    SceGxmDepthStencilSurface depth{};
    gt3r::render::gxm::Surface* faces = nullptr; // a cube target's six (Gpu3D::create_cube_target)
    gt3r::render::gxm::Pool* depth_pool = nullptr;
    void* depth_data = nullptr;
    uint64_t last_frame = 0; // the last frame whose draws used it (0: none)
    // `gxm` with a sampler's modes, as a draw last bound it (render/gxm/pass_encoder_gxm.h): kept while the sampler, the
    // texture's own words (bound_from) and the levels it blends (bound_levels) stay the same.
    SceGxmTexture bound{}, bound_from{};
    const SDL_GPUSampler* bound_sampler = nullptr;
    unsigned bound_levels = 0;
};

struct SDL_GPUBuffer {
    gt3r::render::gxm::Pool* pool = nullptr;
    void* data = nullptr;
    gt3r::u32 size = 0;      // bytes, as the GPU holds them
    bool vertices = false;   // scene::Vertex written as gxm::CompactVertex (GpuContext::write_buffers)
    uint64_t last_frame = 0; // (as SDL_GPUTexture's)
};

struct SDL_GPUSampler {
    SceGxmTextureAddrMode u = SCE_GXM_TEXTURE_ADDR_REPEAT, v = SCE_GXM_TEXTURE_ADDR_REPEAT;
    SceGxmTextureFilter min = SCE_GXM_TEXTURE_FILTER_LINEAR, mag = SCE_GXM_TEXTURE_FILTER_LINEAR;
    SceGxmTextureMipFilter mip = SCE_GXM_TEXTURE_MIP_FILTER_ENABLED;
};

struct SDL_GPUGraphicsPipeline {
    SceGxmVertexProgram* vertex16 = nullptr; // for 16-bit indices (a GXM stream names its index width)
    SceGxmVertexProgram* vertex32 = nullptr;
    // The Fast stage's programs for one lighting program (model_v.cg's LIT_NONE, LIT_LIGHTS: VertexLighting::eye_dir.w 0
    // and 1), for 16-bit and 32-bit indices; null in the other stages (render/gxm/pass_encoder_gxm.h picks).
    // With the intent programs (gxm::Gpu3D::intent): model_vert_i_unlit, _lights and _lights_flat (a material with no
    // specular term), for the draws of the pipelines whose fragment program reads their varyings.
    SceGxmVertexProgram* lean[3][2] = {};
    SceGxmFragmentProgram* fragment = nullptr;
    // The intent Plain and Opaque stages' program for a draw with a texture region (FragmentUniforms::uv_region), which
    // the pass encoder picks by the draw's uniforms; null in the other pipelines.
    SceGxmFragmentProgram* fragment_region = nullptr;
    // model_frag_i_wet (the wet road's composite over its mask: PassEncoder::set_wet), in the Fast stages' pipelines
    // that blend by the frame alpha, with Gpu3D::wet_one_pass; null in the others.
    SceGxmFragmentProgram* fragment_wet = nullptr;
    gt3r::u8 wet_slot = 0;
    // The programs' numbers in Gpu3D's counts (Gpu3D::kVertexNames, kFragmentNames): the stage's vertex program and the
    // lean three, `fragment` and `fragment_region`.
    gt3r::u8 vertex_slot = 0, lean_slot[3] = {}, fragment_slot = 0, region_slot = 0;
    // The intent programs of a stage whose draws only some of them can take (gxm::Gpu3D::make_pipeline): the pass encoder
    // picks them where the draw's uniforms allow (its alt_draw), the stage's exact pair above otherwise.
    //   kind 1 (the Model stage with no colour written: a depth-only pass with an alpha test, the stencil's full bit of
    //   a frame alpha pass): model_frag_i_mask, and _mask_uvr for a draw with a texture region;
    //   kind 2 (the Fx stage): model_frag_i_wheel, a wheel face's spin blur.
    // Their vertex programs: model_vert_i and the lean three, as the other intent pipelines'.
    struct Alt {
        gt3r::u8 kind = 0;
        SceGxmFragmentProgram* fragment = nullptr;
        SceGxmFragmentProgram* fragment_region = nullptr;
        SceGxmVertexProgram* vertex[2] = {};
        SceGxmVertexProgram* lean[3][2] = {};
        gt3r::u8 vertex_slot = 0, lean_slot[3] = {}, fragment_slot = 0, region_slot = 0;
    } alt;
    SceGxmPrimitiveType primitive = SCE_GXM_PRIMITIVE_TRIANGLES;
    SceGxmCullMode cull = SCE_GXM_CULL_NONE;
    SceGxmDepthFunc depth_func = SCE_GXM_DEPTH_FUNC_ALWAYS;
    SceGxmDepthWriteMode depth_write = SCE_GXM_DEPTH_WRITE_DISABLED;
    int bias_factor = 0, bias_units = 0;
    SceGxmStencilFunc stencil_func = SCE_GXM_STENCIL_FUNC_ALWAYS;
    SceGxmStencilOp stencil_fail = SCE_GXM_STENCIL_OP_KEEP, depth_fail = SCE_GXM_STENCIL_OP_KEEP, stencil_pass = SCE_GXM_STENCIL_OP_KEEP;
    gt3r::u8 stencil_compare = 0, stencil_write = 0;
};

namespace gt3r::render::gxm {

class Renderer2D;

// The vertices as the Vita's GPU holds them: 28 bytes, not scene::Vertex's 36 (the normal as signed bytes).
struct CompactVertex {
    float pos[3];
    s8 normal[4];
    float uv[2];
    u32 color;
};
static_assert(sizeof(CompactVertex) == 28);
void compact_vertices(const void* scene_vertices, size_t count, CompactVertex* out);
// A buffer of `bytes` of scene::Vertex: its size as CompactVertex.
inline u32 compact_size(u32 bytes) { return bytes / 36u * u32(sizeof(CompactVertex)); }

class Gpu3D {
public:
    bool create(Renderer2D* r2d);
    void destroy();
    bool ready() const { return r2d_ != nullptr; }
    Device& device();
    Renderer2D& renderer2d() { return *r2d_; }

    // Textures: RGBA8 (memory order R, G, B, A), `levels` of them (level k half level k - 1's size, rows a multiple of
    // 8 texels), in video memory where there is room. A target has a colour surface and a depth and stencil surface.
    SDL_GPUTexture* create_texture(unsigned w, unsigned h, unsigned levels, bool target = false, bool cube = false);
    void release_texture(SDL_GPUTexture* t);
    // Before rewriting `t`: moved to new memory when a frame the GPU has not finished draws with it (`cycle`), or that
    // frame waited for (not `cycle`, or a target).
    bool prepare_write(SDL_GPUTexture* t, bool cycle);
    // Level `level` (of cube face `face`) from `rgba`: its width x height texels, tightly packed.
    void write_level(SDL_GPUTexture* t, unsigned level, unsigned face, const u32* rgba);
    // A sampled texture: its memory and format chosen by upload.
    SDL_GPUTexture* create_sampled(unsigned w, unsigned h);
    // A sampled cube of `cube`'s size and layout, its memory its own (View3D's copy for Vita3K).
    SDL_GPUTexture* create_cube_copy(const SDL_GPUTexture& cube);
    // One scene over dst's w x h: View3D's quad (`quad_vb`, `quad_ib`: 32-bit) drawn with resample_f.cg from `src`
    // (linear, clamped), its uniforms `u` (ResampleUniforms: 5 float4), replacing what was there.
    bool resample(SDL_GPUTexture* src, SDL_GPUTexture* dst, int w, int h, const float (&u)[20], SDL_GPUBuffer* quad_vb,
                  SDL_GPUBuffer* quad_ib);
    // `t`'s texels (width x height RGBA8) in the format they fit (P4, P8, else RGBA8; render/gxm/texture_pack.h), with
    // mip levels when `mipmaps` and its sides are powers of two: `levels` (1 .. n, the desktop's prepared ones) or made
    // here. The texture moves to new memory when its size changes, or when a frame in flight draws with it and `cycle`.
    bool upload(SDL_GPUTexture* t, const u32* rgba, const std::vector<std::vector<u32>>* levels, bool mipmaps, bool cycle,
                u8 coverage_ref);
    static unsigned level_stride(unsigned w) { return (w + 7u) / 8u * 8u * 4u; }

    SDL_GPUBuffer* create_buffer(u32 bytes, bool vertices);
    void release_buffer(SDL_GPUBuffer* b);
    // `bytes` of `data` at `offset` (both in scene::Vertex's units for a vertex buffer), as write_buffers asks.
    bool write_buffer(SDL_GPUBuffer* b, const void* data, u32 bytes, u32 offset, bool cycle);

    SDL_GPUGraphicsPipeline* pipeline(const PipelineKey& key);
    size_t pipeline_count() const { return pipelines_.size(); }
    // Whether the scene's car reflections read the environment cube (FragmentUniforms::env_ground.w 1 or 2), not the
    // gradient or a sphere map: their pipelines (PipelineKey::env_refl) then take model_frag_env_cube, which has the cube's
    // code alone. View3D sets it before a scene's draws.
    void set_env_cube(bool on) { env_cube_ = on; }
    // Whether they read the sphere map (env_ground.w 3: DrawOptions::env_sphere): the intent programs have one for it.
    void set_env_sphere(bool on) { env_sphere_ = on; }

    // The programs that draw what the GS's settings mean (shaders/model_intent_f.cg, model_v.cg's INTENT mains) in place of
    // those that reproduce its arithmetic: on unless GT3R_GXM_EXACT=1 (through args.txt's --env), for the stages that have
    // them (make_pipeline). With them View3D leaves the guard band's clipping to the GPU (render/gxm/view3d_gxm.cpp).
    bool intent() const { return intent_; }
    // Whether View3D clips a view's guard-band items on the CPU (find_clipped, from the models' kept vertices): with the
    // exact programs, unless GT3R_GXM_GUARD=0 (through args.txt's --env: to measure what the pieces cost).
    bool guard_band_on_cpu() const;
    // Mip levels blended (trilinear) unless GT3R_GXM_TRILINEAR=0: the nearest level then, to measure what the blend costs.
    bool trilinear() const { return trilinear_; }
    // View3D::encode draws the sky and the backdrop after the scenery's solid draws, in depth slices of their own
    // (PassEncoder::depth_slices), so that the scenery hides them rather than covering them: on the device paris's view
    // took about 3 ms less. GT3R_BACKDROP_LAST=0 (through args.txt's --env) draws them first, as the original.
    // (Vita3K loses coplanar passes over the road with it, tsukuba's reflection layer and grandvalley's lines: the
    // device draws them as before.)
    bool backdrop_last() const { return backdrop_last_; }
    // With the intent programs the wet road's reflection is blended with its mask's own triangles (model_frag_i_wet), not
    // by a quad over the screen, and the frame alpha is not cleared over the screen before the mask (View3D::encode).
    // GT3R_WET_ONE_PASS=0 (through args.txt's --env): the quads, as the original.
    bool wet_one_pass() const { return wet_one_pass_ && intent_; }
    // The size of the scene the calling thread draws into (begin_scene, begin_display_scene; a recording thread: its
    // job's), for a viewport set again inside it.
    static void set_scene_size(int w, int h);
    // A 3D scene's viewport (z: the whole depth range, or with backdrop_last its upper part).
    void set_viewport(SceGxmContext* ctx, int w, int h) const;
    static void scene_size(int& w, int& h);

    // The draws and triangles of each program, by the kind of scene, summed over the period of the device's "GPU:" line
    // and logged after it ("GPU 3D:" lines, a frame's means). set_scene_kind: what the scenes begun from now on are.
    enum SceneKind { kMainView, kEnvCube, kOtherTarget, kSceneKinds };
    // (The scene kind and set_env_cube's, set_env_sphere's flags are each thread's own: a recording thread's scenes are
    // not the main thread's, render/gxm/recorder.h. The counts add atomically.)
    void set_scene_kind(SceneKind k) {
        scene_kind_ = k, skip_index_ = 0;
        if (k == kMainView) ++main_scenes_;
    }
    SceneKind scene_kind() const { return scene_kind_; }
    // GT3R_GXM_SKIP_LOG=<n>: the draws left out by GT3R_GXM_SKIP_RANGE in the n-th main-view scene are logged.
    bool skip_logging() const { return skip_log_ && main_scenes_ == skip_log_ && scene_kind_ == kMainView; }
    u32 skip_log_ = 0, skip_from_ = 0, skip_to_ = 0;
    static inline thread_local u32 main_scenes_ = 0, skip_index_ = 0; // (each thread's own, as the scene kind)
    void count_draw(unsigned vertex_slot, unsigned fragment_slot, u32 triangles) {
        Counts& c = counts_[scene_kind_];
        __atomic_fetch_add(&c.vertex_draws[vertex_slot], 1u, __ATOMIC_RELAXED);
        __atomic_fetch_add(&c.vertex_triangles[vertex_slot], triangles, __ATOMIC_RELAXED);
        __atomic_fetch_add(&c.fragment_draws[fragment_slot], 1u, __ATOMIC_RELAXED);
        __atomic_fetch_add(&c.fragment_triangles[fragment_slot], triangles, __ATOMIC_RELAXED);
    }
    uint64_t skip_ = 0;
    void log_counts(uint64_t frames);
    // GT3R_GXM_SKIP=<names> (a measurement, through args.txt's --env): draws of the fragment programs named (the names in
    // the GPU 3D lines, comma-separated) are left out.
    // GT3R_GXM_SKIP_RANGE=<a>-<b>: only those programs' draws a to b-1 of each main-view scene are left out (counted
    // over the named programs' draws alone), to find which draws cost.
    bool skipped(unsigned fragment_slot) const {
        if (!(skip_ >> fragment_slot & 1)) return false;
        if (skip_to_ == 0) return true;
        if (scene_kind_ != kMainView) return false;
        const u32 n = skip_index_++;
        return n >= skip_from_ && n < skip_to_;
    }

    // The frame begun if it is not (Renderer2D::begin_frame): before frame memory is taken for a scene not yet begun.
    void begin_frame();
    // A 3D scene on `target` (the 2D renderer's scene ended first), its viewport w x h at the target's corner.
    // `face` >= 0: that face of a cube target.
    void begin_scene(SDL_GPUTexture* target, int w, int h, int face = -1);
    // A size x size cube whose faces 3D scenes draw into (swizzled surfaces over the cube's own memory).
    SDL_GPUTexture* create_cube_target(unsigned size);
    void end_scene();
    // The 3D's draws in the display buffer's scene, its viewport the whole w x h: false when the 2D renderer is drawing
    // into a texture. end_display_scene hands the scene back to the 2D renderer, still open.
    bool begin_display_scene(int w, int h);
    void end_display_scene();

    // The frame a draw now belongs to (what last_frame records).
    uint64_t frame() const;
    bool in_use(uint64_t last_frame) const;

private:
    Renderer2D* r2d_ = nullptr;
    static constexpr int kLeanUnlit = 5, kLeanLights = 6; // after VertexStage's five: model_vert_fast_unlit, _lights
    // The intent programs, after those: model_vert_i, _i_unlit, _i_lights, _i_lights_flat, _i_env.
    static constexpr int kIntentVertex = 7, kIntentUnlit = 8, kIntentLights = 9, kIntentLightsFlat = 10, kIntentEnv = 11;
    static constexpr int kVertexPrograms = 12;
    // The fragment programs' numbers in the counts: FragmentStage's, then model_frag_env_cube and the intent ones.
    enum : int { kFragEnvCube = 17, kIntentOpaque, kIntentOpaqueUvr, kIntentTest, kIntentTestUvr, kIntentFade, kIntentFadeUvr,
                 kIntentFilter, kIntentEnvCube, kIntentEnvSphere, kIntentMask, kIntentMaskUvr, kIntentWheel,
                 kIntentTestKeep, kIntentTestUvrKeep, kIntentFadeKeep, kIntentFadeUvrKeep, kIntentWet, kFragmentPrograms };
    SceGxmShaderPatcherId intent_fragment_ids_[kFragmentPrograms] = {}; // (kIntentOpaque and after)
    bool intent_ = false, trilinear_ = true, backdrop_last_ = false, wet_one_pass_ = false;
    static inline thread_local SceneKind scene_kind_ = kOtherTarget;
    struct Counts {
        u32 scenes = 0;
        u32 vertex_draws[kVertexPrograms] = {}, vertex_triangles[kVertexPrograms] = {};
        u32 fragment_draws[kFragmentPrograms] = {}, fragment_triangles[kFragmentPrograms] = {};
    } counts_[kSceneKinds];
    SceGxmShaderPatcherId vertex_ids_[kVertexPrograms] = {}; // by VertexStage, then the lean two, then the intent five
    SceGxmShaderPatcherId env_cube_id_ = nullptr; // model_frag_env_cube
    static inline thread_local bool env_cube_ = false;
    static inline thread_local bool env_sphere_ = false;
    SceGxmShaderPatcherId fragment_ids_[17] = {}; // by FragmentStage
    std::unordered_map<u64, SDL_GPUGraphicsPipeline*> pipelines_;
    std::mutex pipelines_m_;
    SceGxmVertexProgram* vertex_programs_[kVertexPrograms][2] = {}; // as vertex_ids_, for 16-bit and 32-bit indices
    SceGxmVertexProgram* quad_vertex_ = nullptr;
    SceGxmFragmentProgram* resample_fragment_ = nullptr;
    // Released textures' structs, with the device frame they were released in: kept until a later frame, so a draw of
    // this frame that still holds one (an item's texture, copied into the draw in bind_samplers) reads a real descriptor.
    std::vector<std::pair<SDL_GPUTexture*, uint64_t>> released_;
    void* alloc(size_t bytes, size_t align, Pool*& pool, bool video_first);
    SDL_GPUGraphicsPipeline* make_pipeline(const PipelineKey& key);
};

Gpu3D& gpu3d();

} // namespace gt3r::render::gxm

#endif
