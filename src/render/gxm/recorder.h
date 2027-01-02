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
// before); 2 by default, on the application's second and third cores. Compiles to nothing elsewhere.
//   Why: recording (the draws' state, uniforms and words) is most of a frame's CPU time in a race, and the Vita's one
// core runs it at some 444 MHz: on the device paris_rally went from 25-33 to 32-41 fps with the threads (docs/VITA.md).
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
    // The jobs that can be given now (a scene in several lists asks before it gives any).
    unsigned free_jobs() const { return workers_.empty() ? 0 : kMaxJobs - (submitted_ - executed_); }
    // Waits for the job and runs its list in the immediate context's open scene. Each job is run once, in its frame.
    // Several lists may be run in one scene, in the order their draws are to be made: each list sets all the state its
    // draws need (record, and View3D::encode's own). `run` false: the list is not run (GT3R_GXM_SPLIT_RUN). `waited`:
    // how long the main thread waited for the job here, and `ran` how long it took to run the list (us, added).
    void execute(int job, bool run = true, uint64_t* waited = nullptr, uint64_t* ran = nullptr);
    // Waits for the job and lets it go without running its list (a scene that could not be begun: nothing to run).
    void discard(int job) { execute(job, false); }
    // Waits for the job (it is still to be run or discarded); returns how long (us).
    uint64_t wait(int job);
    // GT3R_GXM_THREADS_LOG's count: the first lists logged.
    uint32_t log_lists() const { return log_lists_; }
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

    // What running the recorded scenes costs the main thread (View3D::run_recorded and finish fill these in; Gpu3D's
    // "GPU threads" lines log and clear them): by kind of scene (0: into targets, 1: the view on the display), the time
    // to begin the scene, to clear it, waiting for its lists, running them and ending it; the screen overlay's 2D after
    // the view, and View3D::finish as a whole.
    struct RunTimes {
        uint64_t begin_us = 0, clear_us = 0, wait_us = 0, execute_us = 0, end_us = 0;
        uint32_t scenes = 0, lists = 0;
    };
    // The view's scene in several lists (render/gxm/view3d_gxm.cpp: GT3R_GXM_SPLIT): by part, its recording time, how
    // long after the scene was given it began, and its draw units; the frames it was split in.
    struct SplitTimes {
        static constexpr unsigned kMaxParts = 4;
        uint64_t work_us[kMaxParts] = {}, start_us[kMaxParts] = {}, units[kMaxParts] = {};
        uint32_t frames = 0, parts = 0;
    };
    struct MainTimes {
        RunTimes run[2];
        uint64_t overlay_ready_us = 0, overlay_us = 0, finish_us = 0; // (the overlay made ready before the lists are run, drawn after)
        uint32_t finishes = 0;
        SplitTimes split;
    } main_times; // (main thread)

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
