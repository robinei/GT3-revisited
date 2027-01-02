#pragma once
// The calls View3D::encode makes on a render pass, so that a device without SDL_GPU can take them as its own: each is
// SDL_GPU's call of the same name, inline.
#if defined(__vita__)
#include "render/gxm/pass_encoder_gxm.h" // (the Vita's, on GXM)
#else
#include "base/bytes.h"
#include "render/view3d_internal.h"

#include <SDL3/SDL_gpu.h>

#include <cstdlib>

namespace gt3r::render {

class PassEncoder {
public:
    PassEncoder(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass) : cmd_(cmd), pass_(pass) {
        if (const SDL_GPUViewport* v = slice_viewport(); v && backdrop_last()) sliced_ = true, viewport_ = *v;
    }

    // The backdrop drawn last (View3D::encode), a trial with GT3R_BACKDROP_LAST=1: the pass whose viewport View3D named
    // (slice_viewport: the view's own picture, its depth range the upper part: View3D::draw) takes the runs before the
    // scenery each in a slice below that part (view3d_internal.h's depth_slice_range).
    static constexpr int kBackdropSlices = view3d_internal::kBackdropSlices;
    static bool backdrop_last() {
        static const bool on = [] {
            const char* e = std::getenv("GT3R_BACKDROP_LAST");
            return e && *e == '1';
        }();
        return on;
    }
    // The viewport of the pass the next encoders draw into (null: not known, no slices).
    static const SDL_GPUViewport*& slice_viewport() {
        static const SDL_GPUViewport* v = nullptr;
        return v;
    }
    // The wet road's composite drawn with its mask's triangles: the PS Vita's alone (render/gxm/pass_encoder_gxm.h).
    static constexpr bool wet_one_pass() { return false; }
    void set_wet(SDL_GPUTexture*, const SDL_GPUSampler*, const float*, const float*) {}
    bool depth_slices() const { return sliced_; }
    void set_depth_slice(int slice) {
        SDL_GPUViewport v = viewport_;
        view3d_internal::depth_slice_range(slice, kBackdropSlices, v.min_depth, v.max_depth);
        SDL_SetGPUViewport(pass_, &v);
    }

    void bind_pipeline(SDL_GPUGraphicsPipeline* p) { SDL_BindGPUGraphicsPipeline(pass_, p); }
    void set_stencil_reference(u8 ref) { SDL_SetGPUStencilReference(pass_, ref); }
    void bind_samplers(const SDL_GPUTextureSamplerBinding* b, u32 n) { SDL_BindGPUFragmentSamplers(pass_, 0, b, n); }
    void push_vertex_uniforms(u32 slot, const void* data, u32 size) { SDL_PushGPUVertexUniformData(cmd_, slot, data, size); }
    void push_fragment_uniforms(u32 slot, const void* data, u32 size) { SDL_PushGPUFragmentUniformData(cmd_, slot, data, size); }
    void bind_buffers(SDL_GPUBuffer* vertices, SDL_GPUBuffer* indices, SDL_GPUIndexElementSize index_size) {
        const SDL_GPUBufferBinding vb{vertices, 0}, ib{indices, 0};
        SDL_BindGPUVertexBuffers(pass_, 0, &vb, 1);
        SDL_BindGPUIndexBuffer(pass_, &ib, index_size);
    }
    void draw(u32 count, u32 instances, u32 first, s32 vertex_offset) {
        SDL_DrawGPUIndexedPrimitives(pass_, count, instances, first, vertex_offset, 0);
    }

private:
    SDL_GPUCommandBuffer* cmd_;
    SDL_GPURenderPass* pass_;
    bool sliced_ = false;
    SDL_GPUViewport viewport_{};
};

} // namespace gt3r::render
#endif
