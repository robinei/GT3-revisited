#if defined(__vita__)
// GpuContext and Uploader on the Vita's GXM device (docs/VITA.md in GT4 Revisited, "The native 3D"), in place of
// render/gpu_context.cpp's SDL_GPU device. What needs no device is shared (render/gpu_context_prepare.cpp). The Vita's
// tier: one sample, a stencil, no anisotropy, HDR, Cinema, ray tracing or mod shaders; no pipelines built ahead (GXM's
// patcher makes a program in well under a millisecond).
#include "render/gpu_context.h"

#include "base/log.h"
#include "render/cinema_pass.h"
#include "render/gxm/gpu3d.h"
#include "render/gxm/renderer2d.h"
#include "render/mod_shaders.h"
#include "render/rt_bvh.h"

#include <algorithm>
#include <cstring>

namespace gt3r::render {

using gxm::gpu3d;

bool gpu_renderer_supported() { return true; }

std::unique_ptr<GpuContext> GpuContext::create(SDL_Window* window, const GpuOptions& options) {
    std::unique_ptr<GpuContext> ctx(new GpuContext());
    if (!ctx->init(window, options)) return nullptr;
    return ctx;
}

bool GpuContext::init(SDL_Window* window, const GpuOptions& options) {
    renderer_ = SDL_CreateRenderer(window, "vita gxm");
    gxm::Renderer2D* r2d = renderer_ ? gxm::renderer2d_of(renderer_) : nullptr;
    if (!r2d || !gpu3d().create(r2d)) {
        LOG_WARN("gxm 3D: %s", r2d ? "the 3D renderer could not start" : SDL_GetError());
        if (renderer_) SDL_DestroyRenderer(renderer_);
        renderer_ = nullptr;
        return false;
    }
    device_ = reinterpret_cast<SDL_GPUDevice*>(&gpu3d()); // (opaque: never given to SDL)
    samples_ = SDL_GPU_SAMPLECOUNT_1;
    depth_format_ = SDL_GPU_TEXTUREFORMAT_D24_UNORM_S8_UINT;
    stencil_ = stencil_supported_ = true;
    anisotropy_ = false;
    aniso_level_ = aniso_max_ = 1;
    scenery_sort_ = options.scenery_sort.value_or(true);
    render_scale_ = 1.0f; // (the display's 960 x 544, no scaling: docs/VITA.md)
    device_text_ = "PlayStation Vita (GXM)";
    static SDL_GPUSampler samplers[8];
    for (int i = 0; i < 8; ++i) {
        SDL_GPUSampler& s = samplers[i];
        s.u = (i & 1) ? SCE_GXM_TEXTURE_ADDR_CLAMP : SCE_GXM_TEXTURE_ADDR_REPEAT;
        s.v = (i & 2) ? SCE_GXM_TEXTURE_ADDR_CLAMP : SCE_GXM_TEXTURE_ADDR_REPEAT;
        s.min = s.mag = SCE_GXM_TEXTURE_FILTER_LINEAR;
        s.mip = (i & 4) ? SCE_GXM_TEXTURE_MIP_FILTER_DISABLED : SCE_GXM_TEXTURE_MIP_FILTER_ENABLED;
        samplers_[i] = &s;
    }
    white_ = gpu3d().create_texture(1, 1, 1);
    if (white_) {
        const u32 white = 0xFFFFFFFFu;
        gpu3d().write_level(white_, 0, 0, &white);
    }
    LOG_INFO("3D: %s", device_text_.c_str());
    return true;
}

GpuContext::~GpuContext() {
    gpu3d().release_texture(white_);
    gpu3d().destroy();
    // (renderer_ is the app's to destroy, as on the desktop)
}

const char* GpuContext::driver_name() const { return "gxm"; }

bool GpuContext::hdr_supported() const { return false; }
bool GpuContext::cinema_supported() const { return false; }
void GpuContext::prepare_cinema(bool) {}
const CinemaRtPipelines* GpuContext::cinema_rt_pipelines() { return nullptr; }
std::vector<int> GpuContext::msaa_levels() const { return {1}; }
void GpuContext::set_msaa(int) {}
void GpuContext::set_anisotropy(int) {}
void GpuContext::set_texture_compression(bool on) { texture_compression_ = on; }
void GpuContext::set_mod_shaders(std::vector<ModShaderPass>) {}
void GpuContext::warm_pipelines() {}
WarmProgress GpuContext::warm_progress() const { return {}; }
int GpuContext::warm_test_delay_ms() { return 0; }
void GpuContext::time_frames(bool on) { timing_ = false, (void)on; }
std::vector<GpuContext::GpuFrameTime> GpuContext::gpu_frame_times() { return {}; }

SDL_GPUGraphicsPipeline* GpuContext::pipeline(const PipelineKey& key) { return gpu3d().pipeline(key); }
size_t GpuContext::pipeline_count() { return gpu3d().pipeline_count(); }

void GpuContext::release_texture(SDL_GPUTexture* t) {
    if (!t) return;
    auto it = shared_textures_.find(t);
    if (it != shared_textures_.end()) {
        if (--it->second.holders > 0) return;
        textures_by_key_.erase(it->second.key);
        shared_textures_.erase(it);
    }
    forget_target(t);
    gpu3d().release_texture(t);
}

SDL_GPUTexture* GpuContext::create_target(int w, int h) {
    if (w <= 0 || h <= 0) return nullptr;
    return gpu3d().create_texture(unsigned(w), unsigned(h), 1, true);
}

// No command buffers: GXM's calls write the context's ring buffers as they are made, and the GPU runs the scenes later, in
// the order they were begun (a scene's fragments after it ends, each scene's after the one before). A batch's draws are
// that frame's scenes; what the CPU rewrites waits on the frames' fences (Gpu3D: release_later, cycling).
SDL_GPUCommandBuffer* GpuContext::begin_batch() { return reinterpret_cast<SDL_GPUCommandBuffer*>(this); }
void GpuContext::submit_batch(SDL_GPUCommandBuffer*) {}
void GpuContext::wait_idle() { gpu3d().device().finish(); }
void GpuContext::free_unpresented_memory() const {}
void GpuContext::release_unpresented_memory() {}

void GpuContext::frame_presented(bool) {
    ++frame_serial_;
    shown_again_ = showing_again_, showing_again_ = false;
    still_asked_before_ = still_asked_, still_asked_ = false;
}

void GpuContext::set_scene_still(u64 now_ns) {
    still_asked_ = true;
    scene_still_ = false, (void)now_ns; // (every frame drawn: the Vita keeps no picture to show again)
}

SDL_GPUBuffer* GpuContext::create_buffer(SDL_GPUBufferUsageFlags usage, u32 size) {
    return gpu3d().create_buffer(size, (usage & SDL_GPU_BUFFERUSAGE_VERTEX) != 0);
}

void GpuContext::release_buffer(SDL_GPUBuffer* buffer) { gpu3d().release_buffer(buffer); }

bool GpuContext::write_buffers(const BufferWrite* writes, int count, BufferStaging&) {
    bool ok = true;
    for (int i = 0; i < count; ++i)
        if (writes[i].size) ok = gpu3d().write_buffer(writes[i].buffer, writes[i].data, writes[i].size, writes[i].offset, writes[i].cycle) && ok;
    return ok;
}

void GpuContext::release_staging(BufferStaging& staging) { staging = {}; }

void note_gpu_submits(SDL_GPUDevice*, u32, u64) {}

// Uploader: no staging on the Vita. The GPU reads the memory the CPU writes, so each texture and buffer is written where
// it is made, and submit() has nothing left to send.
Uploader::Uploader(SDL_GPUDevice* device, BlockFormat compressed) : device_(device), compressed_(compressed) {}

bool Uploader::submit() { return true; }

SDL_GPUBuffer* Uploader::buffer(SDL_GPUBufferUsageFlags usage, const void* data, u32 size) {
    SDL_GPUBuffer* b = gpu3d().create_buffer(size, (usage & SDL_GPU_BUFFERUSAGE_VERTEX) != 0);
    if (b && !gpu3d().write_buffer(b, data, size, 0, false)) gpu3d().release_buffer(b), b = nullptr;
    return b;
}

SDL_GPUTexture* Uploader::texture_rgba(u32 width, u32 height, const u32* rgba, bool mipmaps, bool compress, bool* compressed,
                                       u8 coverage_ref) {
    (void)compress;
    if (compressed) *compressed = false;
    SDL_GPUTexture* t = gpu3d().create_sampled(width, height);
    if (t && !gpu3d().upload(t, rgba, nullptr, mipmaps, false, coverage_ref)) gpu3d().release_texture(t), t = nullptr;
    return t;
}

SDL_GPUTexture* Uploader::texture_prepared(const PreparedTexture& p, const u32* rgba, bool* compressed) {
    if (compressed) *compressed = false;
    SDL_GPUTexture* t = gpu3d().create_sampled(p.width, p.height);
    const bool levels = !p.compressed && !p.texels.empty();
    if (t && !gpu3d().upload(t, rgba, levels ? &p.texels : nullptr, true, false, p.coverage_ref)) gpu3d().release_texture(t), t = nullptr;
    return t;
}

void Uploader::update_rgba(SDL_GPUTexture* texture, u32 width, u32 height, const u32* rgba, bool mipmaps, bool cycle,
                           u8 coverage_ref) {
    if (!texture || texture->width != width || texture->height != height) return;
    if (texture->surface.target || texture->cube) {
        gpu3d().prepare_write(texture, cycle);
        gpu3d().write_level(texture, 0, 0, rgba);
    } else {
        gpu3d().upload(texture, rgba, nullptr, mipmaps, cycle, coverage_ref);
    }
}

SDL_Texture* wrap_texture(SDL_Renderer* renderer, SDL_GPUTexture* texture, int w, int h, SDL_TextureAccess) {
    gxm::Renderer2D* r2d = gxm::renderer2d_of(renderer);
    if (!r2d || !texture) return nullptr;
    gxm::Texture2D* t = r2d->wrap(texture->gxm, w, h);
    if (!t) LOG_WARN("gxm 3D: wrap_texture %dx%d: %s", w, h, SDL_GetError());
    return t ? &t->pub : nullptr;
}

// (never made on the Vita: GpuContext's unique_ptrs only need them destroyable)
std::vector<ModShaders::Error> ModShaders::errors() const { return {}; }
ModShaders::~ModShaders() = default;
CinemaPass::~CinemaPass() = default;

} // namespace gt3r::render

#endif
