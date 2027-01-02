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

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace gt3r::render::gxm {

// A block of the Vita's memory mapped for the GPU, with its own allocator.
class Pool {
public:
    enum class Kind {
        Cdram,      // video memory: render targets, textures (written rarely by the CPU)
        MainUncached, // main memory the CPU writes and the GPU reads: dynamic buffers, the shader patcher's buffer
    };
    bool create(const char* name, Kind kind, size_t bytes, SceGxmMemoryAttribFlags gpu_access);
    // The largest of `bytes`, `bytes` - 8 MiB .. `least` the system grants (its limits differ between the Vita, the PS TV
    // and Vita3K), less `leave` (what the system needs later: threads' stacks) when that is still `least` or more.
    bool create_up_to(const char* name, Kind kind, size_t bytes, size_t least, size_t leave, SceGxmMemoryAttribFlags gpu_access);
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

// A surface scenes draw to other than the display: a colour surface over a texture's memory, with the render target (the
// tiling state) of its size. No depth: what draws to it is 2D.
struct Surface {
    SceGxmRenderTarget* target = nullptr;
    SceGxmColorSurface color{};
    const SceGxmDepthStencilSurface* depth = nullptr; // (3D targets')
    unsigned width = 0, height = 0;
};

struct DeviceOptions {
    unsigned width = 960, height = 544;
    bool msaa4x = false;         // 4x multisampling, resolved as the scene ends (Vita3K resolves it wrongly)
    // (Sized for the 3D's uncompressed textures, a course's several hundred: to shrink as they are compressed.)
    size_t cdram_pool = 96u << 20;  // textures and targets beyond the display buffers (the Vita's CDRAM: 128 MiB)
    size_t main_pool = 48u << 20;   // GPU-readable main memory (vertex and index buffers, the textures CDRAM lacks room for)
    size_t frame_ring = 8u << 20;   // per frame in flight, for what a frame writes (the 3D's uniforms)
};

class Device {
public:
    static constexpr unsigned kDisplayBuffers = 3;
    static constexpr unsigned kMaxPendingSwaps = 2;

    bool create(const DeviceOptions& options = {});
    void destroy();
    bool ready() const { return context_ != nullptr; }

    // A frame: scenes, the last of them to the back buffer. begin_frame waits until the frame that last used this frame's
    // ring slice is done, then begins a scene on the back buffer (unless `begin_back` is false: the first scene is then
    // begin_scene's).
    void begin_frame(bool begin_back = true);
    void end_frame(); // ends the frame's last scene (on the back buffer) and queues the buffer for the next vsync
    bool in_frame() const { return in_frame_.load(std::memory_order_acquire); }

    // Within a frame, a scene on another surface (null: the back buffer); the one open is ended first. A scene begun
    // on a surface drawn earlier in the frame starts from what is there.
    void begin_scene(const Surface* surface);
    void end_scene();
    const Surface* scene_surface() const { return scene_surface_; }
    bool in_scene() const { return in_scene_; }
    unsigned scenes_this_frame() const { return scenes_; }

    // The back buffer as a surface to read: its memory and stride in pixels.
    void* back_buffer() const { return display_[back_].base; }
    unsigned back_buffer_stride() const;

    // A render target of this size for Surfaces (made once per size, kept).
    SceGxmRenderTarget* render_target(unsigned width, unsigned height);

    // Scenes recorded on other threads and not yet run (render/gxm/view3d_gxm.cpp): `run` runs them in their order. It is
    // called once, before the next scene begins (Gpu3D's), the 2D renderer draws, the frame ends or the CPU waits for the
    // GPU.
    void set_recorded(void (*run)()) { recorded_ = run; }
    void run_recorded() {
        if (void (*run)() = recorded_) recorded_ = nullptr, run();
    }

    // Whether the GPU has finished frame `f` (frame() is the one being recorded).
    bool finished(uint64_t f) const;
    // Waits for all work submitted so far (ending an open scene): for reading back.
    void finish();
    // Frees `p` to its pool once the GPU has finished the frame being recorded.
    void release_later(Pool& pool, void* p);

    // What the frame writes for the GPU: valid until the GPU has finished this frame. Null when the slice is full, and
    // outside a frame: before begin_frame the slice may still be read by the GPU (its last frame is not waited for yet)
    // and begin_frame starts it again from its first byte, under whatever was taken before.
    // (Any thread may take from it within the frame: the recording threads' lists do, render/gxm/recorder.h.)
    void* frame_alloc(size_t bytes, size_t align = 16);
    // Whether [p, p + bytes) lies in the slice of the frame being recorded (a command list's memory is checked so).
    bool in_frame_ring(const void* p, size_t bytes = 1) const;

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
    bool serial() const { return serial_; } // GT3R_GXM_SERIAL

    // Where the CPU waited on the GPU or the display, summed over a period; end_frame logs a "GPU:" line every ten seconds.
    struct Timing {
        uint64_t frames = 0, fence_us = 0, begin_us = 0, queue_us = 0, finish_us = 0;
        uint32_t finishes = 0, queue_blocked = 0; // frames whose queueing waited over a millisecond
        uint64_t scenes = 0;
        uint32_t scenes_max = 0;
        size_t ring_peak = 0;
        uint32_t ring_full = 0;
        uint64_t start_us = 0;
        // The 2D renderer's (Renderer2D): its draws and vertices, textures made and the bytes written into textures.
        uint64_t draws_2d = 0, vertices_2d = 0, textures_made = 0, texture_bytes = 0;
        // GT3R_GXM_SERIAL=1 (a measurement: the CPU waits for each scene): each scene's GPU time by its place in the frame.
        uint64_t scene_gpu_us[12] = {};
    };
    Timing& timing() { return timing_; }
    // Called after each "GPU:" line with the period's frames: the 3D's own counts (Gpu3D::log_counts).
    void set_timing_hook(void (*hook)(uint64_t frames)) { timing_hook_ = hook; }

private:
    void log_timing(uint64_t now_us);
    void serial_wait(uint64_t ended_us);
    Timing timing_;
    bool serial_ = false; // GT3R_GXM_SERIAL
    void (*timing_hook_)(uint64_t frames) = nullptr;
    void (*recorded_)() = nullptr;
    DeviceOptions options_;
    SceGxmContext* context_ = nullptr;
    SceGxmRenderTarget* render_target_ = nullptr;
    SceGxmShaderPatcher* patcher_ = nullptr;
    std::mutex patcher_m_; // (the recording threads' views link programs too: render/gxm/recorder.h)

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
    std::atomic<size_t> ring_used_{0};
    volatile uint32_t* fence_ = nullptr; // the notification region's words, one per slice
    uint32_t fence_value_[kDisplayBuffers] = {};
    uint64_t frame_ = 0;
    std::atomic<bool> in_frame_{false}; // (the recording threads ask: frame_alloc)
    bool in_scene_ = false;
    const Surface* scene_surface_ = nullptr;
    unsigned scenes_ = 0;

    struct Release {
        Pool* pool;
        void* p;
    };
    std::vector<Release> releases_[kDisplayBuffers]; // by the slice of the frame that released them
    struct Target {
        unsigned width, height;
        SceGxmRenderTarget* target;
    };
    std::vector<Target> targets_;

    bool alloc_block(Block& b, const char* name, SceKernelMemBlockType type, size_t bytes, Block::Map map,
                     SceGxmMemoryAttribFlags attribs = SCE_GXM_MEMORY_ATTRIB_RW, unsigned* usse_offset = nullptr);
    void free_block(Block& b);
};

// The pools' use of the device made last (for the memory report, platform/memory_usage.cpp); empty when there is none.
std::string pools_usage();

} // namespace gt3r::render::gxm

#endif
