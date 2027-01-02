#pragma once
// PlayStation Vita: GXM command lists recorded on helper threads (render/gxm/view3d_gxm.cpp records View3D's scenes so),
// the main thread's share of a frame's draws only running them. Each thread has a deferred context; a job records into a
// list of it, and the main thread runs the finished list in the scene it belongs to (sceGxmExecuteCommandList), in the order it
// chooses: the GPU sees the draws as if the main thread had made them there.
//
// A list's memory (its VDM, vertex and fragment chunks) comes from the frame's ring (Device::frame_alloc), so it lives as
// long as the frame's other GPU data. Every job's list is run within the frame it was recorded in, and the frame has
// begun before the job is given (the submitter begins it: until then its slice of the ring may still be read by the GPU
// and is started again under whatever was taken; the GPU following a list's VDM words written over so froze the Vita).
// A list whose memory is not all of this frame's slice is not run.
//
// GT3R_GXM_THREADS=<n> (through args.txt's --env): n recording threads, 0 for none (every draw on the main thread, as
// before); 0 by default until the device runs it (2 use the application's second and third cores). Compiles to
// nothing elsewhere.
#if defined(__vita__)
#include <psp2/gxm.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace gt3r::render::gxm {

class Device;

class Recorder {
public:
    static constexpr unsigned kMaxThreads = 2, kMaxJobs = 16;
    using Fn = void (*)(void* arg);

    // The threads and their contexts (none when GT3R_GXM_THREADS=0 or nothing could be made).
    void start(Device& device);
    void stop();
    unsigned threads() const { return unsigned(workers_.size()); }

    // (The frame must have begun: Gpu3D::begin_frame. -1 otherwise too.)
    // A job: `fn(arg)` on a recording thread between its list's begin and end, the list's viewport and region clip set to
    // w x h first (as Gpu3D::begin_scene sets the immediate context's) and the stencil reference to 1 (View3D's scenes).
    // What it draws goes to the context current_context() gives there (render/gxm/pass_encoder_gxm.h takes it). -1 when
    // the jobs are all taken (the caller then draws itself).
    int submit(Fn fn, void* arg, unsigned w, unsigned h);
    // Waits for the job and runs its list in the immediate context's open scene. Each job is run once, in its frame.
    void execute(int job);
    // Waits for the job without running its list (after a failed one: nothing to run).
    void wait(int job);
    // After the scene the job's list was run in has ended: a log line for the first lists (GT3R_GXM_THREADS_LOG=<n>
    // through args.txt's --env: each of the first n lists as recorded, run and ended; with GT3R_GXM_SERIAL=1 the scene's
    // end waits for the GPU, so the last line before a hang names the list the GPU did not finish).
    void ended(int job);
    // Whether every job submitted has been run (Device::end_frame asks).
    bool idle() const { return submitted_ == executed_; }

    // The deferred context the calling thread records into, inside a job; null elsewhere (the immediate context then).
    static SceGxmContext* current_context();
    // The time the recording threads spent in jobs and the main thread waited for them, summed since the last call (us).
    void take_times(uint64_t& work_us, uint64_t& wait_us, uint32_t& jobs);

private:
    struct Job {
        Fn fn = nullptr;
        void* arg = nullptr;
        unsigned w = 0, h = 0;
        SceGxmCommandList list{};
        bool ok = false;
        uint64_t frame = 0;                   // the frame it was submitted in (its list's memory is that frame's)
        uint32_t serial = 0;                  // counted from the start
        uint32_t chunks = 0, chunk_bytes = 0; // what GXM asked for beyond the list's first chunks
        std::atomic<int> state{0}; // 0 free, 1 queued, 2 recording, 3 done
    };
    struct Worker {
        SceGxmContext* context = nullptr;
        void* host = nullptr;
        std::thread thread;
    };
    void run(unsigned index);
    void record(Worker& w, Job& job);
    Device* device_ = nullptr;
    std::vector<Worker*> workers_;
    Job jobs_[kMaxJobs];
    std::mutex m_;
    std::condition_variable wake_, done_;
    unsigned queued_ = 0, taken_ = 0; // (under m_) jobs queued and taken, counted from the start
    unsigned submitted_ = 0, executed_ = 0; // (main thread)
    uint32_t log_lists_ = 0;                // GT3R_GXM_THREADS_LOG
    bool quit_ = false;
    std::atomic<uint64_t> work_us_{0};
    uint64_t wait_us_ = 0;
    uint32_t jobs_done_ = 0;
};

Recorder& recorder();

} // namespace gt3r::render::gxm

#endif
