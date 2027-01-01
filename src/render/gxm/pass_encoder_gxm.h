#pragma once
// View3D::encode's calls on the Vita's GXM device (render/pass_encoder.h has the desktop's, on SDL_GPU): the same state,
// set on the 2D renderer's context inside a 3D scene (gxm::Gpu3D::begin_scene).
#if defined(__vita__)
#include "render/gxm/gpu3d.h"

#include <cstring>

namespace gt3r::render {

class PassEncoder {
public:
    PassEncoder(SDL_GPUCommandBuffer*, SDL_GPURenderPass*)
        : gpu_(gxm::gpu3d()), device_(gpu_.device()), ctx_(device_.context()), frame_(device_.frame()) {}

    void bind_pipeline(SDL_GPUGraphicsPipeline* p) {
        pipe_ = p;
        if (!p) return;
        sceGxmSetFragmentProgram(ctx_, p->fragment);
        vertex_ = nullptr; // (set at the next draw, for the bound indices' width)
        sceGxmSetCullMode(ctx_, p->cull);
        sceGxmSetFrontDepthFunc(ctx_, p->depth_func);
        sceGxmSetFrontDepthWriteEnable(ctx_, p->depth_write);
        sceGxmSetFrontDepthBias(ctx_, p->bias_factor, p->bias_units);
        sceGxmSetFrontStencilFunc(ctx_, p->stencil_func, p->stencil_fail, p->depth_fail, p->stencil_pass, p->stencil_compare,
                                  p->stencil_write);
    }
    void set_stencil_reference(u8 ref) { sceGxmSetFrontStencilRef(ctx_, ref); }
    void bind_samplers(const SDL_GPUTextureSamplerBinding* b, u32 n) {
        for (u32 i = 0; i < n; ++i) {
            SDL_GPUTexture* t = b[i].texture;
            if (!t) continue;
            SceGxmTexture g = t->gxm; // (the sampler's modes live in the texture's words)
            if (const SDL_GPUSampler* s = b[i].sampler) {
                sceGxmTextureSetUAddrMode(&g, s->u);
                sceGxmTextureSetVAddrMode(&g, s->v);
                sceGxmTextureSetMinFilter(&g, s->min);
                sceGxmTextureSetMagFilter(&g, s->mag);
                sceGxmTextureSetMipFilter(&g, t->levels > 1 ? s->mip : SCE_GXM_TEXTURE_MIP_FILTER_DISABLED);
            }
            sceGxmSetFragmentTexture(ctx_, i, &g);
            t->last_frame = frame_;
        }
    }
    void push_vertex_uniforms(u32 slot, const void* data, u32 size) {
        if (const void* m = uniforms(vertex_uniforms_[slot & 1], data, size)) sceGxmSetVertexUniformBuffer(ctx_, slot, m);
    }
    void push_fragment_uniforms(u32 slot, const void* data, u32 size) {
        if (const void* m = uniforms(fragment_uniforms_[slot & 1], data, size)) sceGxmSetFragmentUniformBuffer(ctx_, slot, m);
    }
    void bind_buffers(SDL_GPUBuffer* vertices, SDL_GPUBuffer* indices, SDL_GPUIndexElementSize index_size) {
        vertices_ = vertices, indices_ = indices;
        index32_ = index_size == SDL_GPU_INDEXELEMENTSIZE_32BIT;
        if (vertices) vertices->last_frame = frame_;
        if (indices) indices->last_frame = frame_;
    }
    void draw(u32 count, u32 instances, u32 first, s32 vertex_offset) {
        if (!pipe_ || !vertices_ || !indices_ || !vertices_->data || !indices_->data || instances != 1) return;
        SceGxmVertexProgram* vp = index32_ ? pipe_->vertex32 : pipe_->vertex16;
        if (vp != vertex_) sceGxmSetVertexProgram(ctx_, vp), vertex_ = vp;
        const size_t stride = vertices_->vertices ? sizeof(gxm::CompactVertex) : 0;
        sceGxmSetVertexStream(ctx_, 0, static_cast<const u8*>(vertices_->data) + ptrdiff_t(vertex_offset) * ptrdiff_t(stride));
        sceGxmDraw(ctx_, pipe_->primitive, index32_ ? SCE_GXM_INDEX_FORMAT_U32 : SCE_GXM_INDEX_FORMAT_U16,
                   static_cast<const u8*>(indices_->data) + size_t(first) * (index32_ ? 4u : 2u), count);
    }

private:
    struct Pushed {
        u8 bytes[640]; // a cached copy (the ring is uncached: slow to read back)
        u32 size = 0;  // 0: nothing pushed
    };
    // The slot's block: none (the one pushed before kept) when the bytes are the same (most draws of an item share them),
    // else a copy in the frame's ring. None, and the slot left as it was, when the ring is full.
    const void* uniforms(Pushed& last, const void* data, u32 size) {
        if (last.size == size && std::memcmp(last.bytes, data, size) == 0) return nullptr;
        auto* m = static_cast<u8*>(device_.frame_alloc(size, 16));
        if (!m) return nullptr;
        std::memcpy(m, data, size);
        if (size <= sizeof last.bytes) std::memcpy(last.bytes, data, size), last.size = size;
        else last.size = 0;
        return m;
    }
    Pushed vertex_uniforms_[2], fragment_uniforms_[2];
    gxm::Gpu3D& gpu_;
    gxm::Device& device_;
    SceGxmContext* ctx_;
    uint64_t frame_;
    SDL_GPUGraphicsPipeline* pipe_ = nullptr;
    SceGxmVertexProgram* vertex_ = nullptr;
    SDL_GPUBuffer* vertices_ = nullptr;
    SDL_GPUBuffer* indices_ = nullptr;
    bool index32_ = false;
};

} // namespace gt3r::render

#endif
