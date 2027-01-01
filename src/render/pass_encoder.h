#pragma once
// The calls View3D::encode makes on a render pass, so that a device without SDL_GPU can take them as its own: each is
// SDL_GPU's call of the same name, inline.
#if defined(__vita__)
#include "render/gxm/pass_encoder_gxm.h" // (the Vita's, on GXM)
#else
#include "base/bytes.h"

#include <SDL3/SDL_gpu.h>

namespace gt3r::render {

class PassEncoder {
public:
    PassEncoder(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass) : cmd_(cmd), pass_(pass) {}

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
};

} // namespace gt3r::render
#endif
