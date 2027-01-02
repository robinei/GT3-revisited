#include "render/gxm/recorder.h"

#if defined(__vita__)

#include "base/log.h"
#include "render/gxm/gpu3d.h"
#include "render/gxm/gxm_device.h"

#include <psp2/kernel/processmgr.h>
#include <psp2/kernel/threadmgr.h>

#include <algorithm>
#include <cstdlib>

// In libSceGxm, not in vitasdk's header: a deferred context's current chunk of each kind, set between lists, and where
// it writes next in each (asked between lists too).
extern "C" {
int sceGxmSetDeferredContextVdmBuffer(SceGxmContext* context, void* mem, SceSize size);
int sceGxmSetDeferredContextVertexBuffer(SceGxmContext* context, void* mem, SceSize size);
int sceGxmSetDeferredContextFragmentBuffer(SceGxmContext* context, void* mem, SceSize size);
int sceGxmGetDeferredContextVdmBuffer(const SceGxmContext* context, void** mem);
int sceGxmGetDeferredContextVertexBuffer(const SceGxmContext* context, void** mem);
int sceGxmGetDeferredContextFragmentBuffer(const SceGxmContext* context, void** mem);
}

namespace gt3r::render::gxm {

namespace {

thread_local SceGxmContext* t_context = nullptr;
thread_local uint32_t t_chunks = 0, t_chunk_bytes = 0; // (the list being recorded: Recorder::record)

uint64_t now_us() { return sceKernelGetProcessTimeWide(); }

// A list's chunks: from the frame's ring, at least this much at a time (GXM asks for more when a chunk runs out); a
// list's first of each kind smaller (most lists are a cube face's or a blur pass's: a few draws).
constexpr SceSize kChunk = 32 * 1024, kFirstChunk = 16 * 1024;

void* chunk(void* data, SceSize wanted, SceSize* size) {
    const SceSize bytes = std::max<SceSize>(wanted, kChunk);
    void* p = static_cast<Device*>(data)->frame_alloc(bytes, 256);
    *size = p ? bytes : 0;
    if (p) ++t_chunks, t_chunk_bytes += bytes;
    return p;
}

unsigned wanted_threads() {
    const char* e = std::getenv("GT3R_GXM_THREADS");
    if (!e || !*e) return Recorder::kMaxThreads;
    return unsigned(std::clamp(std::atoi(e), 0, int(Recorder::kMaxThreads)));
}

} // namespace

Recorder& recorder() {
    static Recorder r;
    return r;
}

SceGxmContext* Recorder::current_context() { return t_context; }

void Recorder::start(Device& device) {
    device_ = &device;
    const unsigned n = wanted_threads();
    for (unsigned i = 0; i < n; ++i) {
        auto* w = new Worker;
        w->host = std::malloc(SCE_GXM_MINIMUM_CONTEXT_HOST_MEM_SIZE * 2);
        SceGxmDeferredContextParams p{};
        p.hostMem = w->host;
        p.hostMemSize = SCE_GXM_MINIMUM_CONTEXT_HOST_MEM_SIZE * 2;
        p.vdmCallback = chunk;
        p.vertexCallback = chunk;
        p.fragmentCallback = chunk;
        p.callbackData = &device;
        // (No buffers of its own: each list starts in chunks of its frame's ring, record.)
        const int r = w->host ? sceGxmCreateDeferredContext(&p, &w->context) : -1;
        if (r < 0) {
            LOG_WARN("gxm: no deferred context (0x%08x): %u recording threads", unsigned(r), i);
            std::free(w->host);
            delete w;
            break;
        }
        try {
            w->thread = std::thread([this, i] { run(i); });
        } catch (...) {
            sceGxmDestroyDeferredContext(w->context);
            std::free(w->host);
            delete w;
            break;
        }
        workers_.push_back(w);
    }
    if (workers_.empty()) return;
    if (const char* e = std::getenv("GT3R_GXM_THREADS_LOG"); e && *e) log_lists_ = uint32_t(std::strtoul(e, nullptr, 10));
    // The main thread on the first core, theirs to themselves (the system would otherwise move it onto theirs).
    sceKernelChangeThreadCpuAffinityMask(0, SCE_KERNEL_CPU_MASK_USER_0);
    LOG_INFO("gxm: %zu recording threads (GT3R_GXM_THREADS)", workers_.size());
}

void Recorder::stop() {
    {
        const std::lock_guard<std::mutex> lock(m_);
        quit_ = true;
    }
    wake_.notify_all();
    for (Worker* w : workers_) {
        if (w->thread.joinable()) w->thread.join();
        sceGxmDestroyDeferredContext(w->context);
        std::free(w->host);
        delete w;
    }
    workers_.clear();
    quit_ = false;
}

int Recorder::submit(Fn fn, void* arg, unsigned w, unsigned h) {
    if (workers_.empty()) return -1;
    // (Only within a frame: the list's memory is the frame's, which is not there to take before it begins.)
    if (!device_->in_frame()) {
        static int warned = 0;
        if (warned++ < 4) LOG_WARN("gxm: a scene to record outside a frame: drawn directly");
        return -1;
    }
    const int index = int(submitted_ % kMaxJobs);
    Job& job = jobs_[index];
    if (job.state.load(std::memory_order_acquire) != 0) return -1;
    job.fn = fn, job.arg = arg, job.w = w, job.h = h, job.ok = false;
    job.frame = device_->frame(), job.serial = submitted_, job.chunks = job.chunk_bytes = 0;
    job.state.store(1, std::memory_order_relaxed);
    ++submitted_;
    {
        const std::lock_guard<std::mutex> lock(m_);
        ++queued_;
    }
    wake_.notify_one();
    return index;
}

uint64_t Recorder::wait(int index) {
    if (index < 0) return 0;
    Job& job = jobs_[index];
    if (job.state.load(std::memory_order_acquire) == 3) return 0;
    const uint64_t t = now_us();
    // (A short spin first: the list is usually nearly done when the main thread comes for it.)
    for (int spin = 0; spin < 2000 && job.state.load(std::memory_order_acquire) != 3; ++spin) {}
    if (job.state.load(std::memory_order_acquire) != 3) {
        std::unique_lock<std::mutex> lock(m_);
        done_.wait(lock, [&] { return job.state.load(std::memory_order_acquire) == 3; });
    }
    const uint64_t waited = now_us() - t;
    wait_us_ += waited;
    return waited;
}

void Recorder::execute(int index, bool run, uint64_t* waited, uint64_t* ran) {
    if (index < 0) return;
    const uint64_t w = wait(index);
    if (waited) *waited += w;
    Job& job = jobs_[index];
    if (!run) job.ok = false;
    // (Its memory is its frame's: never run in another, where the slice may have been started again.)
    if (job.ok && job.frame != device_->frame()) {
        job.ok = false;
        static int warned = 0;
        if (warned++ < 4)
            LOG_WARN("gxm: list %u of frame %llu not run in frame %llu", unsigned(job.serial), static_cast<unsigned long long>(job.frame),
                     static_cast<unsigned long long>(device_->frame()));
    }
    if (job.serial < log_lists_)
        LOG_INFO("gxm list %u: %s (frame %llu, %ux%u; words %08x %08x, %u more chunks, %u KiB)", unsigned(job.serial),
                 job.ok ? "running" : "not run", static_cast<unsigned long long>(job.frame), job.w, job.h, unsigned(job.list.words[0]),
                 unsigned(job.list.words[1]), unsigned(job.chunks), unsigned(job.chunk_bytes / 1024));
    if (job.ok) {
        const uint64_t t = ran ? now_us() : 0;
        const int r = sceGxmExecuteCommandList(device_->context(), &job.list);
        if (ran) *ran += now_us() - t;
        if (r < 0) {
            static int warned = 0;
            if (warned++ < 4) LOG_WARN("gxm: sceGxmExecuteCommandList failed: 0x%08x", unsigned(r));
        }
    }
    job.state.store(0, std::memory_order_release);
    ++executed_, ++jobs_done_;
}

void Recorder::ended(int index) {
    if (index < 0) return;
    const Job& job = jobs_[index]; // (free since execute, not yet given again: the main thread gives them)
    if (job.serial < log_lists_) LOG_INFO("gxm list %u: its scene ended", unsigned(job.serial));
}

void Recorder::take_times(uint64_t& work_us, uint64_t& wait_us, uint32_t& jobs) {
    work_us = work_us_.exchange(0, std::memory_order_relaxed), wait_us = wait_us_, jobs = jobs_done_;
    wait_us_ = 0, jobs_done_ = 0;
}

void Recorder::run(unsigned index) {
    // The application's second and third cores (the first is the main thread's; the fourth is the system's).
    sceKernelChangeThreadCpuAffinityMask(0, SCE_KERNEL_CPU_MASK_USER_1 << index);
    Worker& w = *workers_[index];
    t_context = w.context;
    for (;;) {
        Job* job = nullptr;
        {
            std::unique_lock<std::mutex> lock(m_);
            wake_.wait(lock, [&] { return quit_ || taken_ != queued_; });
            if (quit_) return;
            job = &jobs_[taken_++ % kMaxJobs];
        }
        record(w, *job);
        {
            const std::lock_guard<std::mutex> lock(m_); // (so the main thread's wait cannot miss the notification)
            job->state.store(3, std::memory_order_release);
        }
        done_.notify_all();
    }
}

void Recorder::record(Worker& w, Job& job) {
    const uint64_t t = now_us();
    job.state.store(2, std::memory_order_relaxed);
    SceGxmContext* ctx = w.context;
    t_chunks = 0, t_chunk_bytes = 0;
    // Fresh chunks for the list, from this frame's ring: what the context kept from a list of an earlier frame lives
    // only as long as that frame. (Within the frame the job was given in: submit. frame_alloc refuses outside one.)
    const bool framed = device_->in_frame() && device_->frame() == job.frame;
    void* vdm = framed ? device_->frame_alloc(kFirstChunk, 256) : nullptr;
    void* vertex = vdm ? device_->frame_alloc(kFirstChunk, 256) : nullptr;
    void* fragment = vertex ? device_->frame_alloc(kFirstChunk, 256) : nullptr;
    const SceSize vdm_size = kFirstChunk, vertex_size = kFirstChunk, fragment_size = kFirstChunk;
    job.ok = vdm && vertex && fragment && sceGxmSetDeferredContextVdmBuffer(ctx, vdm, vdm_size) >= 0 &&
             sceGxmSetDeferredContextVertexBuffer(ctx, vertex, vertex_size) >= 0 &&
             sceGxmSetDeferredContextFragmentBuffer(ctx, fragment, fragment_size) >= 0 && sceGxmBeginCommandList(ctx) >= 0;
    if (job.ok) {
        gpu3d().set_viewport(ctx, int(job.w), int(job.h)); // (as Gpu3D::begin_scene's)
        sceGxmSetRegionClip(ctx, SCE_GXM_REGION_CLIP_OUTSIDE, 0, 0, job.w - 1, job.h - 1);
        sceGxmSetFrontStencilRef(ctx, 1);
        job.fn(job.arg);
        job.ok = sceGxmEndCommandList(ctx, &job.list) >= 0;
        // Where the context now stands in its three chunks (the list's end in each) is in this frame's slice, or the
        // list is not run: the GPU reads them when the scene is drawn, long after this. (Where GXM gives no answer,
        // nothing is known against the list.)
        void* end[3] = {};
        if (job.ok && sceGxmGetDeferredContextVdmBuffer(ctx, &end[0]) >= 0 && sceGxmGetDeferredContextVertexBuffer(ctx, &end[1]) >= 0 &&
            sceGxmGetDeferredContextFragmentBuffer(ctx, &end[2]) >= 0 &&
            !(device_->in_frame_ring(end[0], 0) && device_->in_frame_ring(end[1], 0) && device_->in_frame_ring(end[2], 0))) {
            job.ok = false;
            static std::atomic<int> warned{0};
            if (warned++ < 4)
                LOG_WARN("gxm: list %u's memory (VDM %p, vertex %p, fragment %p) is not this frame's: not run", unsigned(job.serial),
                         end[0], end[1], end[2]);
        }
    }
    job.chunks = t_chunks, job.chunk_bytes = t_chunk_bytes;
    if (!job.ok) {
        static std::atomic<int> warned{0};
        if (warned++ < 4) LOG_WARN("gxm: a command list could not be recorded (frame ring full?)");
    }
    work_us_.fetch_add(now_us() - t, std::memory_order_relaxed);
}

} // namespace gt3r::render::gxm

#endif
