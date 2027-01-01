#pragma once

// PlayStation Vita: libgxm and the display, owned by the engine (docs: GT4's docs/VITA.md, stage 3).
//
// Everything is allocated at start-up: the GPU's memory comes from a few large pools (render/gxm/range_allocator.h), and
// what a frame writes for the GPU (vertices, indices, uniforms) goes into that frame's slice of a ring, reused once the
// GPU has finished the frame three frames back. Three display buffers, at most two waiting for vsync. Compiles to nothing
// elsewhere.

#if defined(__vita__)

#include "render/gxm/range_allocator.h"

#include <psp2/gxm.h>
#include <psp2/kernel/sysmem.h>

#include <cstddef>
#include <cstdint>

namespace gt3r::render::gxm {

// A block of the Vita's memory mapped for the GPU, with its own allocator.
class Pool {
public:
    enum class Kind {
        Cdram,      // video memory: render targets, textures (written rarely by the CPU)
        MainUncached, // main memory the CPU writes and the GPU reads: dynamic buffers, the shader patcher's buffer
    };
    bool create(const char* name, Kind kind, size_t bytes, SceGxmMemoryAttribFlags gpu_access);
    void destroy();
    void* allocate(size_t bytes, size_t align = 16);
    void release(void* p);
    size_t size() const { return ranges_.size(); }
    size_t in_use() const { return ranges_.in_use(); }

private:
    SceUID uid_ = -1;
    uint8_t* base_ = nullptr;
    RangeAllocator ranges_;
};

struct DeviceOptions {
    unsigned width = 960, height = 544;
    bool msaa4x = false;         // 4x multisampling, resolved as the scene ends (Vita3K resolves it wrongly)
    size_t cdram_pool = 64u << 20;  // textures and targets beyond the display buffers
    size_t main_pool = 16u << 20;   // GPU-readable main memory (static vertex and index buffers)
    size_t frame_ring = 4u << 20;   // per frame in flight, for what a frame writes
};

class Device {
public:
    static constexpr unsigned kDisplayBuffers = 3;
    static constexpr unsigned kMaxPendingSwaps = 2;

    bool create(const DeviceOptions& options = {});
    void destroy();
    bool ready() const { return context_ != nullptr; }

    // One scene to the back buffer. begin_frame waits until the frame that last used this frame's ring slice is done.
    void begin_frame();
    void end_frame(); // ends the scene and queues the buffer for the next vsync

    // What the frame writes for the GPU: valid until the GPU has finished this frame. Null when the slice is full.
    void* frame_alloc(size_t bytes, size_t align = 16);

    // Programs from compiled .gxp data (render/gxm/shaders/generated). The data must outlive the device.
    SceGxmShaderPatcherId register_program(const void* gxp);
    SceGxmVertexProgram* vertex_program(SceGxmShaderPatcherId id, const SceGxmVertexAttribute* attributes, unsigned attribute_count,
                                        const SceGxmVertexStream* streams, unsigned stream_count);
    SceGxmFragmentProgram* fragment_program(SceGxmShaderPatcherId id, SceGxmShaderPatcherId vertex_id, const SceGxmBlendInfo* blend = nullptr);

    SceGxmContext* context() const { return context_; }
    Pool& cdram() { return cdram_; }
    Pool& main_memory() { return main_; }
    const DeviceOptions& options() const { return options_; }
    SceGxmMultisampleMode multisample() const { return options_.msaa4x ? SCE_GXM_MULTISAMPLE_4X : SCE_GXM_MULTISAMPLE_NONE; }
    uint64_t frame() const { return frame_; }

private:
    DeviceOptions options_;
    SceGxmContext* context_ = nullptr;
    SceGxmRenderTarget* render_target_ = nullptr;
    SceGxmShaderPatcher* patcher_ = nullptr;

    struct Block {
        SceUID uid = -1;
        void* base = nullptr;
        enum Map : uint8_t { None, Gpu, VertexUsse, FragmentUsse } map = None;
    };
    Block context_host_, vdm_ring_, vertex_ring_, fragment_ring_, fragment_usse_ring_;
    Block patcher_buffer_, patcher_vertex_usse_, patcher_fragment_usse_;
    Block display_[kDisplayBuffers], depth_;
    Block ring_;
    void* context_host_mem_ = nullptr;

    SceGxmColorSurface surfaces_[kDisplayBuffers] = {};
    SceGxmSyncObject* syncs_[kDisplayBuffers] = {};
    SceGxmDepthStencilSurface depth_surface_ = {};
    unsigned back_ = 0, front_ = kDisplayBuffers - 1;

    Pool cdram_, main_;
    // The ring: kDisplayBuffers slices; a notification per slice says the GPU finished the frame that used it.
    uint8_t* ring_base_ = nullptr;
    size_t ring_used_ = 0;
    volatile uint32_t* fence_ = nullptr; // the notification region's words, one per slice
    uint32_t fence_value_[kDisplayBuffers] = {};
    uint64_t frame_ = 0;
    bool in_frame_ = false;

    bool alloc_block(Block& b, const char* name, SceKernelMemBlockType type, size_t bytes, Block::Map map,
                     SceGxmMemoryAttribFlags attribs = SCE_GXM_MEMORY_ATTRIB_RW, unsigned* usse_offset = nullptr);
    void free_block(Block& b);
};

} // namespace gt3r::render::gxm

#endif
