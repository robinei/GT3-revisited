#include "render/gxm/gxm_device.h"

#if defined(__vita__)

#include "base/log.h"

#include <psp2/display.h>
#include <psp2/kernel/processmgr.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <string>

namespace gt3r::render::gxm {

namespace {

constexpr size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

bool ok(int result, const char* what) {
    if (result >= 0) return true;
    LOG_ERROR("gxm: %s failed: 0x%08x", what, unsigned(result));
    return false;
}

// What the display queue passes to its callback: the buffer to show.
struct SwapData {
    void* address;
    unsigned width, height, stride;
    uint64_t submitted_us; // (end_frame's time: the display thread's figures below)
};

uint64_t now_us() { return sceKernelGetProcessTimeWide(); }

// The display thread's figures for Device::log_timing: each frame's submission to its flip (the GPU's time, and the wait
// for the flip before it), and the flips by the vblanks since the one before (1, 2, 3, 4 or more).
struct FlipStats {
    std::atomic<uint64_t> flips{0}, submit_to_flip_us{0}, max_us{0};
    std::atomic<uint32_t> vblanks[4] = {};
    int last_vcount = -1; // (the display thread's own)
};
FlipStats flip_stats;

void display_callback(const void* data) {
    const auto* swap = static_cast<const SwapData*>(data);
    SceDisplayFrameBuf fb{};
    fb.size = sizeof fb;
    fb.base = swap->address;
    fb.pitch = swap->stride;
    fb.pixelformat = SCE_DISPLAY_PIXELFORMAT_A8B8G8R8;
    fb.width = swap->width;
    fb.height = swap->height;
    const uint64_t waited = now_us() - swap->submitted_us;
    flip_stats.flips.fetch_add(1, std::memory_order_relaxed);
    flip_stats.submit_to_flip_us.fetch_add(waited, std::memory_order_relaxed);
    if (waited > flip_stats.max_us.load(std::memory_order_relaxed)) flip_stats.max_us.store(waited, std::memory_order_relaxed);
    sceDisplaySetFrameBuf(&fb, SCE_DISPLAY_SETBUF_NEXTFRAME);
    sceDisplayWaitVblankStart(); // one swap a vsync: the queue holds the rest
    const int vcount = sceDisplayGetVcount();
    if (flip_stats.last_vcount >= 0) {
        const int n = std::clamp(vcount - flip_stats.last_vcount, 1, 4);
        flip_stats.vblanks[n - 1].fetch_add(1, std::memory_order_relaxed);
    }
    flip_stats.last_vcount = vcount;
}

void* patcher_host_alloc(void*, SceSize size) { return std::malloc(size); }
void patcher_host_free(void*, void* p) { std::free(p); }

// The notification region's words this device uses, one per ring slice (SDL's renderer, which uses others, is not
// started alongside it).
constexpr unsigned kFenceBase = 0;

// The scenes a frame may begin on one render target (the display's, or one size of target texture): switching targets
// mid-frame ends a scene and begins another.
constexpr unsigned kScenesPerFrame = 8;

SceKernelMemBlockType type_of(Pool::Kind kind) {
    return kind == Pool::Kind::Cdram ? SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW : SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE;
}

size_t granule(SceKernelMemBlockType type) { return type == SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW ? 256 * 1024 : 4 * 1024; }

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Pool

bool Pool::create(const char* name, Kind kind, size_t bytes, SceGxmMemoryAttribFlags gpu_access) {
    const SceKernelMemBlockType type = type_of(kind);
    bytes = align_up(bytes, granule(type));
    uid_ = sceKernelAllocMemBlock(name, type, bytes, nullptr);
    if (!ok(uid_, name)) return uid_ = -1, false;
    void* base = nullptr;
    if (!ok(sceKernelGetMemBlockBase(uid_, &base), name) || !ok(sceGxmMapMemory(base, bytes, gpu_access), name)) {
        sceKernelFreeMemBlock(uid_);
        return uid_ = -1, false;
    }
    base_ = static_cast<uint8_t*>(base);
    ranges_.reset(bytes);
    return true;
}

bool Pool::create_up_to(const char* name, Kind kind, size_t bytes, size_t least, size_t leave, SceGxmMemoryAttribFlags gpu_access) {
    const SceKernelMemBlockType type = type_of(kind);
    for (size_t b = align_up(bytes, granule(type)); b > least; b -= std::min(b - least, size_t(8) << 20)) {
        const SceUID probe = sceKernelAllocMemBlock(name, type, b, nullptr); // (quietly: a refusal is expected)
        if (probe < 0) continue;
        sceKernelFreeMemBlock(probe);
        return create(name, kind, b - leave >= least && b > leave ? b - leave : b, gpu_access);
    }
    return create(name, kind, least, gpu_access);
}

void Pool::destroy() {
    if (uid_ < 0) return;
    sceGxmUnmapMemory(base_);
    sceKernelFreeMemBlock(uid_);
    uid_ = -1, base_ = nullptr;
    ranges_.reset(0);
}

void* Pool::allocate(size_t bytes, size_t align) {
    const auto at = ranges_.allocate(bytes, align);
    return at ? base_ + *at : nullptr;
}

void Pool::release(void* p) {
    if (p) ranges_.release(size_t(static_cast<uint8_t*>(p) - base_));
}

// ---------------------------------------------------------------------------------------------------------------------
// Device

bool Device::alloc_block(Block& b, const char* name, SceKernelMemBlockType type, size_t bytes, Block::Map map,
                         SceGxmMemoryAttribFlags attribs, unsigned* usse_offset) {
    bytes = align_up(bytes, granule(type));
    b.uid = sceKernelAllocMemBlock(name, type, bytes, nullptr);
    if (!ok(b.uid, name)) return b.uid = -1, false;
    if (!ok(sceKernelGetMemBlockBase(b.uid, &b.base), name)) return free_block(b), false;
    int r = 0;
    switch (map) {
    case Block::None: break;
    case Block::Gpu: r = sceGxmMapMemory(b.base, bytes, attribs); break;
    case Block::VertexUsse: r = sceGxmMapVertexUsseMemory(b.base, bytes, usse_offset); break;
    case Block::FragmentUsse: r = sceGxmMapFragmentUsseMemory(b.base, bytes, usse_offset); break;
    }
    if (!ok(r, name)) return free_block(b), false;
    b.map = map;
    return true;
}

void Device::free_block(Block& b) {
    if (b.uid < 0) return;
    switch (b.map) {
    case Block::None: break;
    case Block::Gpu: sceGxmUnmapMemory(b.base); break;
    case Block::VertexUsse: sceGxmUnmapVertexUsseMemory(b.base); break;
    case Block::FragmentUsse: sceGxmUnmapFragmentUsseMemory(b.base); break;
    }
    sceKernelFreeMemBlock(b.uid);
    b = Block{};
}

namespace {
const Device* g_live = nullptr;
} // namespace

std::string pools_usage() {
    if (!g_live) return {};
    const Pool& c = const_cast<Device*>(g_live)->cdram();
    const Pool& m = const_cast<Device*>(g_live)->main_memory();
    return std::to_string(c.in_use() >> 20) + " of " + std::to_string(c.size() >> 20) + " MiB video, " + std::to_string(m.in_use() >> 20) + " of " +
           std::to_string(m.size() >> 20) + " MiB main";
}

bool Device::create(const DeviceOptions& options) {
    options_ = options;
    if (const char* e = std::getenv("GT3R_GXM_SERIAL"); e && *e == '1') {
        serial_ = true;
        LOG_INFO("gxm: GT3R_GXM_SERIAL, the CPU waits for each scene (a measurement of the GPU's time)");
    }
    const unsigned w = options.width, h = options.height;

    SceGxmInitializeParams init{};
    init.flags = 0;
    init.displayQueueMaxPendingCount = kMaxPendingSwaps;
    init.displayQueueCallback = display_callback;
    init.displayQueueCallbackDataSize = sizeof(SwapData);
    init.parameterBufferSize = SCE_GXM_DEFAULT_PARAMETER_BUFFER_SIZE;
    if (!ok(sceGxmInitialize(&init), "sceGxmInitialize")) return false;

    // The context and its rings.
    const auto uncached = SCE_KERNEL_MEMBLOCK_TYPE_USER_RW_UNCACHE;
    unsigned fragment_usse_offset = 0;
    context_host_mem_ = std::malloc(SCE_GXM_MINIMUM_CONTEXT_HOST_MEM_SIZE);
    if (!context_host_mem_ || !alloc_block(vdm_ring_, "gxm vdm ring", uncached, SCE_GXM_DEFAULT_VDM_RING_BUFFER_SIZE, Block::Gpu, SCE_GXM_MEMORY_ATTRIB_READ) ||
        !alloc_block(vertex_ring_, "gxm vertex ring", uncached, SCE_GXM_DEFAULT_VERTEX_RING_BUFFER_SIZE, Block::Gpu, SCE_GXM_MEMORY_ATTRIB_READ) ||
        !alloc_block(fragment_ring_, "gxm fragment ring", uncached, SCE_GXM_DEFAULT_FRAGMENT_RING_BUFFER_SIZE, Block::Gpu, SCE_GXM_MEMORY_ATTRIB_READ) ||
        !alloc_block(fragment_usse_ring_, "gxm fragment usse ring", uncached, SCE_GXM_DEFAULT_FRAGMENT_USSE_RING_BUFFER_SIZE, Block::FragmentUsse,
                     SCE_GXM_MEMORY_ATTRIB_READ, &fragment_usse_offset))
        return destroy(), false;
    SceGxmContextParams cp{};
    cp.hostMem = context_host_mem_;
    cp.hostMemSize = SCE_GXM_MINIMUM_CONTEXT_HOST_MEM_SIZE;
    cp.vdmRingBufferMem = vdm_ring_.base;
    cp.vdmRingBufferMemSize = SCE_GXM_DEFAULT_VDM_RING_BUFFER_SIZE;
    cp.vertexRingBufferMem = vertex_ring_.base;
    cp.vertexRingBufferMemSize = SCE_GXM_DEFAULT_VERTEX_RING_BUFFER_SIZE;
    cp.fragmentRingBufferMem = fragment_ring_.base;
    cp.fragmentRingBufferMemSize = SCE_GXM_DEFAULT_FRAGMENT_RING_BUFFER_SIZE;
    cp.fragmentUsseRingBufferMem = fragment_usse_ring_.base;
    cp.fragmentUsseRingBufferMemSize = SCE_GXM_DEFAULT_FRAGMENT_USSE_RING_BUFFER_SIZE;
    cp.fragmentUsseRingBufferOffset = fragment_usse_offset;
    if (!ok(sceGxmCreateContext(&cp, &context_), "sceGxmCreateContext")) return context_ = nullptr, destroy(), false;

    // The render target: the tiling state for scenes of this size.
    SceGxmRenderTargetParams rt{};
    rt.width = uint16_t(w);
    rt.height = uint16_t(h);
    rt.scenesPerFrame = kScenesPerFrame;
    rt.multisampleMode = uint16_t(multisample());
    rt.driverMemBlock = -1;
    if (!ok(sceGxmCreateRenderTarget(&rt, &render_target_), "sceGxmCreateRenderTarget")) return render_target_ = nullptr, destroy(), false;

    // The display buffers, in video memory, each with a sync object for the display queue.
    const unsigned stride = align_up(w, 64);
    for (unsigned i = 0; i < kDisplayBuffers; ++i) {
        if (!alloc_block(display_[i], "gxm display", SCE_KERNEL_MEMBLOCK_TYPE_USER_CDRAM_RW, size_t(stride) * h * 4, Block::Gpu))
            return destroy(), false;
        std::memset(display_[i].base, 0, size_t(stride) * h * 4);
        if (!ok(sceGxmColorSurfaceInit(&surfaces_[i], SCE_GXM_COLOR_FORMAT_A8B8G8R8, SCE_GXM_COLOR_SURFACE_LINEAR,
                                       options.msaa4x ? SCE_GXM_COLOR_SURFACE_SCALE_MSAA_DOWNSCALE : SCE_GXM_COLOR_SURFACE_SCALE_NONE,
                                       SCE_GXM_OUTPUT_REGISTER_SIZE_32BIT, w, h, stride, display_[i].base),
                "sceGxmColorSurfaceInit") ||
            !ok(sceGxmSyncObjectCreate(&syncs_[i]), "sceGxmSyncObjectCreate"))
            return destroy(), false;
    }

    // Depth and stencil: tiled, in samples, never stored (the tile memory holds them for the scene).
    const unsigned dw = align_up(w, SCE_GXM_TILE_SIZEX), dh = align_up(h, SCE_GXM_TILE_SIZEY);
    const unsigned samples_x = options.msaa4x ? dw * 2 : dw, samples = options.msaa4x ? dw * dh * 4 : dw * dh;
    if (!alloc_block(depth_, "gxm depth", uncached, size_t(samples) * 4, Block::Gpu) ||
        !ok(sceGxmDepthStencilSurfaceInit(&depth_surface_, SCE_GXM_DEPTH_STENCIL_FORMAT_S8D24, SCE_GXM_DEPTH_STENCIL_SURFACE_TILED,
                                          samples_x, depth_.base, nullptr),
            "sceGxmDepthStencilSurfaceInit"))
        return destroy(), false;
    // As the 3D's targets (gpu3d.cpp): the far plane of View3D's reversed depth and stencil 0, for a picture drawn straight
    // into the display's scene (Gpu3D::begin_display_scene). The 2D neither tests nor writes them.
    sceGxmDepthStencilSurfaceSetBackgroundDepth(&depth_surface_, 0.0f);
    sceGxmDepthStencilSurfaceSetBackgroundStencil(&depth_surface_, 0);

    // The shader patcher, which links programs to vertex layouts and blend states.
    constexpr size_t kPatcherBuffer = 64 * 1024, kPatcherUsse = 64 * 1024;
    unsigned vertex_usse_offset = 0, patcher_fragment_usse_offset = 0;
    if (!alloc_block(patcher_buffer_, "gxm patcher", uncached, kPatcherBuffer, Block::Gpu, SCE_GXM_MEMORY_ATTRIB_READ) ||
        !alloc_block(patcher_vertex_usse_, "gxm patcher vertex usse", uncached, kPatcherUsse, Block::VertexUsse, SCE_GXM_MEMORY_ATTRIB_READ,
                     &vertex_usse_offset) ||
        !alloc_block(patcher_fragment_usse_, "gxm patcher fragment usse", uncached, kPatcherUsse, Block::FragmentUsse,
                     SCE_GXM_MEMORY_ATTRIB_READ, &patcher_fragment_usse_offset))
        return destroy(), false;
    SceGxmShaderPatcherParams pp{};
    pp.hostAllocCallback = patcher_host_alloc;
    pp.hostFreeCallback = patcher_host_free;
    pp.bufferMem = patcher_buffer_.base;
    pp.bufferMemSize = kPatcherBuffer;
    pp.vertexUsseMem = patcher_vertex_usse_.base;
    pp.vertexUsseMemSize = kPatcherUsse;
    pp.vertexUsseOffset = vertex_usse_offset;
    pp.fragmentUsseMem = patcher_fragment_usse_.base;
    pp.fragmentUsseMemSize = kPatcherUsse;
    pp.fragmentUsseOffset = patcher_fragment_usse_offset;
    if (!ok(sceGxmShaderPatcherCreate(&pp, &patcher_), "sceGxmShaderPatcherCreate")) return patcher_ = nullptr, destroy(), false;

    // The pools, and the ring for what frames write.
    // (The ring first: the pools take what memory is left, up to their sizes.)
    if (!alloc_block(ring_, "gxm frame ring", uncached, options.frame_ring * kDisplayBuffers, Block::Gpu, SCE_GXM_MEMORY_ATTRIB_READ) ||
        !cdram_.create_up_to("gxm cdram pool", Pool::Kind::Cdram, options.cdram_pool, 16u << 20, 0, SCE_GXM_MEMORY_ATTRIB_RW) ||
        !main_.create_up_to("gxm main pool", Pool::Kind::MainUncached, options.main_pool, 8u << 20, 16u << 20, SCE_GXM_MEMORY_ATTRIB_READ))
        return destroy(), false;
    ring_base_ = static_cast<uint8_t*>(ring_.base);
    fence_ = sceGxmGetNotificationRegion() + kFenceBase;
    for (unsigned i = 0; i < kDisplayBuffers; ++i) fence_[i] = 0, fence_value_[i] = 0;

    LOG_INFO("gxm: %ux%u%s, %u display buffers, pools %zu MiB video + %zu MiB main, %zu KiB a frame", w, h, options.msaa4x ? " 4x MSAA" : "",
             kDisplayBuffers, cdram_.size() >> 20, main_.size() >> 20, options.frame_ring >> 10);
    g_live = this;
    return true;
}

void Device::destroy() {
    if (g_live == this) g_live = nullptr;
    if (context_) {
        sceGxmDisplayQueueFinish();
        sceGxmFinish(context_);
    }
    for (auto& list : releases_) {
        for (const Release& r : list) r.pool->release(r.p);
        list.clear();
    }
    for (const Target& t : targets_) sceGxmDestroyRenderTarget(t.target);
    targets_.clear();
    cdram_.destroy(), main_.destroy();
    free_block(ring_);
    if (patcher_) sceGxmShaderPatcherDestroy(patcher_), patcher_ = nullptr;
    free_block(patcher_buffer_), free_block(patcher_vertex_usse_), free_block(patcher_fragment_usse_);
    free_block(depth_);
    for (unsigned i = 0; i < kDisplayBuffers; ++i) {
        if (syncs_[i]) sceGxmSyncObjectDestroy(syncs_[i]), syncs_[i] = nullptr;
        free_block(display_[i]);
    }
    if (render_target_) sceGxmDestroyRenderTarget(render_target_), render_target_ = nullptr;
    if (context_) sceGxmDestroyContext(context_), context_ = nullptr;
    free_block(vdm_ring_), free_block(vertex_ring_), free_block(fragment_ring_), free_block(fragment_usse_ring_);
    std::free(context_host_mem_), context_host_mem_ = nullptr;
    sceGxmTerminate();
}

void Device::begin_frame(bool begin_back) {
    // This slice's previous frame must be done before its memory is written again.
    const unsigned slice = unsigned(frame_ % kDisplayBuffers);
    if (fence_value_[slice]) {
        SceGxmNotification wait{&fence_[slice], fence_value_[slice]};
        const uint64_t t = now_us();
        sceGxmNotificationWait(&wait);
        timing_.fence_us += now_us() - t;
    }
    for (const Release& r : releases_[slice]) r.pool->release(r.p);
    releases_[slice].clear();
    ring_used_.store(0, std::memory_order_relaxed);
    in_frame_ = true;
    scenes_ = 0;
    if (begin_back) begin_scene(nullptr);
}

void Device::begin_scene(const Surface* surface) {
    if (!in_frame_) return;
    if (in_scene_) end_scene();
    const uint64_t t = now_us(); // (it waits when the target's scenes in flight are all taken, or on the display's sync)
    if (surface) {
        sceGxmBeginScene(context_, 0, surface->target, nullptr, nullptr, nullptr, &surface->color, surface->depth);
    } else {
        // The display's sync object on every scene on the back buffer, as SDL's Vita renderer does.
        sceGxmBeginScene(context_, 0, render_target_, nullptr, nullptr, syncs_[back_], &surfaces_[back_], &depth_surface_);
    }
    timing_.begin_us += now_us() - t;
    scene_surface_ = surface;
    in_scene_ = true;
    ++scenes_;
}

void Device::end_scene() {
    if (!in_scene_) return;
    const uint64_t t = serial_ ? now_us() : 0;
    sceGxmEndScene(context_, nullptr, nullptr);
    in_scene_ = false;
    if (serial_) serial_wait(t);
}

// GT3R_GXM_SERIAL: the scene just ended waited for, the GPU idle before it, so the wait is its GPU time.
void Device::serial_wait(uint64_t t) {
    sceGxmFinish(context_);
    const unsigned k = std::min<unsigned>(scenes_ - 1, std::size(timing_.scene_gpu_us) - 1);
    timing_.scene_gpu_us[k] += now_us() - t;
}

unsigned Device::back_buffer_stride() const { return unsigned(align_up(options_.width, 64)); }

SceGxmRenderTarget* Device::render_target(unsigned width, unsigned height) {
    for (const Target& t : targets_)
        if (t.width == width && t.height == height) return t.target;
    SceGxmRenderTargetParams rt{};
    rt.width = uint16_t(width);
    rt.height = uint16_t(height);
    rt.scenesPerFrame = kScenesPerFrame;
    rt.multisampleMode = SCE_GXM_MULTISAMPLE_NONE;
    rt.driverMemBlock = -1;
    SceGxmRenderTarget* target = nullptr;
    if (!ok(sceGxmCreateRenderTarget(&rt, &target), "sceGxmCreateRenderTarget")) return nullptr;
    targets_.push_back({width, height, target});
    return target;
}

bool Device::finished(uint64_t f) const {
    if (f >= frame_) return false;
    if (frame_ - f > kDisplayBuffers) return true; // its slice has been waited for since
    return fence_[f % kDisplayBuffers] >= uint32_t(f + 1);
}

// One line for the period: the CPU's waits a frame (for the slice's last frame, for a scene, to queue the flip, in finish),
// the submissions' way to the flip, the flips' spacing in vblanks, the scenes and the frame ring's peak.
void Device::log_timing(uint64_t now) {
    const Timing& t = timing_;
    const double n = double(std::max<uint64_t>(t.frames, 1));
    const uint64_t flips = flip_stats.flips.exchange(0, std::memory_order_relaxed);
    const uint64_t flip_us = flip_stats.submit_to_flip_us.exchange(0, std::memory_order_relaxed);
    const uint64_t flip_max = flip_stats.max_us.exchange(0, std::memory_order_relaxed);
    uint32_t v[4];
    for (int i = 0; i < 4; ++i) v[i] = flip_stats.vblanks[i].exchange(0, std::memory_order_relaxed);
    LOG_INFO("GPU: %llu frames in %.1f s; waits ms a frame: fence %.2f, begin scene %.2f, queue %.2f (over 1 ms in %u), finish %.2f (%u "
             "calls); submit to flip %.1f ms mean, %.1f max; flips at 1/2/3/4+ vblanks %u/%u/%u/%u; scenes %.1f a frame, %u at most; "
             "frame ring peak %zu of %zu KiB%s; 2D a frame: %.0f draws, %.0f vertices, %.2f textures made, %.0f KiB written",
             static_cast<unsigned long long>(t.frames), double(now - t.start_us) / 1e6, double(t.fence_us) / 1e3 / n,
             double(t.begin_us) / 1e3 / n, double(t.queue_us) / 1e3 / n, t.queue_blocked, double(t.finish_us) / 1e3 / n, t.finishes,
             flips ? double(flip_us) / 1e3 / double(flips) : 0.0, double(flip_max) / 1e3, v[0], v[1], v[2], v[3], double(t.scenes) / n,
             t.scenes_max, t.ring_peak / 1024, options_.frame_ring / 1024,
             t.ring_full ? (", " + std::to_string(t.ring_full) + " allocations refused").c_str() : "", double(t.draws_2d) / n,
             double(t.vertices_2d) / n, double(t.textures_made) / n, double(t.texture_bytes) / 1024.0 / n);
    if (serial_) {
        std::string line;
        double sum = 0;
        char b[32];
        for (unsigned k = 0; k < std::size(t.scene_gpu_us); ++k) {
            const double ms = double(t.scene_gpu_us[k]) / 1e3 / n;
            if (ms <= 0) continue;
            sum += ms;
            std::snprintf(b, sizeof b, " %u: %.2f", k + 1, ms);
            line += b;
        }
        LOG_INFO("GPU time (GT3R_GXM_SERIAL) ms a frame: %.2f in all; by scene%s", sum, line.c_str());
    }
    if (timing_hook_) timing_hook_(t.frames);
    timing_ = {};
    timing_.start_us = now;
}

void Device::finish() {
    run_recorded();
    if (in_scene_) end_scene();
    const uint64_t t = now_us();
    sceGxmFinish(context_);
    timing_.finish_us += now_us() - t;
    ++timing_.finishes;
}

void Device::release_later(Pool& pool, void* p) {
    if (!p) return;
    if (in_frame_) return releases_[frame_ % kDisplayBuffers].push_back({&pool, p});
    // Between frames: once the last frame submitted is done (its slice is waited for before it is reused).
    if (frame_ == 0 || finished(frame_ - 1)) return pool.release(p);
    releases_[(frame_ - 1) % kDisplayBuffers].push_back({&pool, p});
}

void* Device::frame_alloc(size_t bytes, size_t align) {
    // Not before the frame has begun: the slice's last frame is not waited for until then, and begin_frame starts the
    // slice again from its first byte, so what is taken now would lie under what the frame takes later (a command list
    // recorded there froze the Vita: the GPU followed VDM words other data had been written over).
    if (!in_frame_.load(std::memory_order_acquire)) {
        static std::atomic<int> warned{0};
        if (warned++ < 4) LOG_WARN("gxm: frame memory asked for outside a frame (%zu bytes): refused", bytes);
        return nullptr;
    }
    size_t used = ring_used_.load(std::memory_order_relaxed), at;
    do {
        at = align_up(used, align);
        if (at + bytes > options_.frame_ring) return ++timing_.ring_full, nullptr; // (a count: a lost increment is harmless)
    } while (!ring_used_.compare_exchange_weak(used, at + bytes, std::memory_order_relaxed));
    if (at + bytes > timing_.ring_peak) timing_.ring_peak = at + bytes; // (as ring_full)
    return ring_base_ + size_t(frame_ % kDisplayBuffers) * options_.frame_ring + at;
}

bool Device::in_frame_ring(const void* p, size_t bytes) const {
    const uint8_t* const first = ring_base_ + size_t(frame_ % kDisplayBuffers) * options_.frame_ring;
    const auto* const at = static_cast<const uint8_t*>(p);
    return in_frame() && at >= first && bytes <= options_.frame_ring && size_t(at - first) <= options_.frame_ring - bytes;
}

void Device::end_frame() {
    if (!in_frame_) return;
    run_recorded();
    if (!in_scene_ || scene_surface_) begin_scene(nullptr); // the frame ends on the back buffer
    const unsigned slice = unsigned(frame_ % kDisplayBuffers);
    SceGxmNotification done{&fence_[slice], uint32_t(frame_ + 1)};
    fence_value_[slice] = done.value;
    const uint64_t ended = serial_ ? now_us() : 0;
    sceGxmEndScene(context_, nullptr, &done);
    in_scene_ = false;
    if (serial_) serial_wait(ended);
    sceGxmPadHeartbeat(&surfaces_[back_], syncs_[back_]);
    const uint64_t t = now_us();
    const SwapData swap{display_[back_].base, options_.width, options_.height, align_up(options_.width, 64), t};
    sceGxmDisplayQueueAddEntry(syncs_[front_], syncs_[back_], &swap);
    const uint64_t queued = now_us();
    timing_.queue_us += queued - t;
    if (queued - t > 1000) ++timing_.queue_blocked;
    ++timing_.frames;
    timing_.scenes += scenes_;
    timing_.scenes_max = std::max(timing_.scenes_max, scenes_);
    if (!timing_.start_us) timing_.start_us = queued;
    if (queued - timing_.start_us >= 10'000'000) log_timing(queued);
    front_ = back_;
    back_ = (back_ + 1) % kDisplayBuffers;
    ++frame_;
    in_frame_ = false;
}

SceGxmShaderPatcherId Device::register_program(const void* gxp) {
    const auto* program = static_cast<const SceGxmProgram*>(gxp);
    SceGxmShaderPatcherId id = nullptr;
    const std::lock_guard<std::mutex> lock(patcher_m_);
    if (!ok(sceGxmProgramCheck(program), "sceGxmProgramCheck") ||
        !ok(sceGxmShaderPatcherRegisterProgram(patcher_, program, &id), "sceGxmShaderPatcherRegisterProgram"))
        return nullptr;
    return id;
}

SceGxmVertexProgram* Device::vertex_program(SceGxmShaderPatcherId id, const SceGxmVertexAttribute* attributes, unsigned attribute_count,
                                            const SceGxmVertexStream* streams, unsigned stream_count) {
    SceGxmVertexProgram* p = nullptr;
    const std::lock_guard<std::mutex> lock(patcher_m_);
    if (!ok(sceGxmShaderPatcherCreateVertexProgram(patcher_, id, attributes, attribute_count, streams, stream_count, &p),
            "sceGxmShaderPatcherCreateVertexProgram"))
        return nullptr;
    return p;
}

SceGxmFragmentProgram* Device::fragment_program(SceGxmShaderPatcherId id, SceGxmShaderPatcherId vertex_id, const SceGxmBlendInfo* blend) {
    SceGxmFragmentProgram* p = nullptr;
    const std::lock_guard<std::mutex> lock(patcher_m_);
    if (!ok(sceGxmShaderPatcherCreateFragmentProgram(patcher_, id, SCE_GXM_OUTPUT_REGISTER_FORMAT_UCHAR4, multisample(), blend,
                                                     sceGxmShaderPatcherGetProgramFromId(vertex_id), &p),
            "sceGxmShaderPatcherCreateFragmentProgram"))
        return nullptr;
    return p;
}

} // namespace gt3r::render::gxm

#endif
