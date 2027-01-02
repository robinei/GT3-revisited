#if defined(__vita__)
// View3D's passes on the Vita's GXM device (docs/VITA.md in GT4 Revisited, "The native 3D"), in place of render/view3d.cpp's
// SDL_GPU passes. The draws are the desktop's own (view3d_encode.cpp, through the Vita's PassEncoder); the arithmetic and
// the composite are shared (view3d_plan.cpp, view3d_shared.cpp). A picture is one scene on the view's own 960 x 544 target
// at most: no render scale, MSAA, HDR, Cinema, mod shaders or post passes. Still to come: the guard band's clipped pieces,
// the environment cube, the off-screen renders, the blur, the photo modes' accumulation and the screen overlays.
#include "render/view3d.h"

#include "base/hitch.h"
#include "base/log.h"
#include "render/guard_band.h"
#include "render/gxm/gpu3d.h"
#include "render/gxm/recorder.h"
#include "render/screen_batch.h"
#include "render/gxm/renderer2d.h"
#include "render/view3d_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace gt3r::render {

using gxm::gpu3d;
using namespace view3d_internal;

View3D::~View3D() {
    if (gpu3d().ready()) gpu3d().device().run_recorded(); // (no scene of its recorded behind outlives it)
    release_target();
    release_offscreen();
    gpu3d().release_texture(placeholder_cube_);
    gpu3d().release_texture(cube_);
    gpu3d().release_texture(cube_copy_);
    gpu3d().release_buffer(quad_vb_);
    gpu3d().release_buffer(quad_ib_);
    delete clip_.vb; // (views of the frame ring: upload_clipped)
    delete clip_.ib;
}

// The guard band's pieces (find_clipped) in the frame's ring memory, which lasts until the GPU has drawn the frame: clip_'s
// buffers point into it. False when the ring has no room (the static draws then keep every triangle).
bool View3D::upload_clipped(SDL_GPUCommandBuffer*, const Mat4& view, const Mat4& proj, const Vec3& eye,
                            const std::vector<DrawItem>& items, const DrawOptions& opt) {
    const Uint64 t0 = SDL_GetTicksNS();
    find_clipped(view, proj, eye, items, opt);
    hitch::work.clip_ms += double(SDL_GetTicksNS() - t0) / 1e6;
    if (clip_tris_.empty()) return true;
    gxm::Device& d = gpu3d().device();
    const size_t vsize = clip_corners_.size() * sizeof(ClipVertex), isize = clip_tris_.size() * sizeof(u32);
    void* v = d.frame_alloc(vsize, 16);
    void* i = v ? d.frame_alloc(isize, 16) : nullptr;
    if (!i) {
        static bool warned = false;
        if (!warned) LOG_WARN("gxm 3D: no frame memory for %zu guard-band corners: drawn unclipped", clip_corners_.size());
        warned = true;
        clear_clipped();
        return false;
    }
    std::memcpy(v, clip_corners_.data(), vsize);
    std::memcpy(i, clip_tris_.data(), isize);
    if (!clip_.vb) clip_.vb = new SDL_GPUBuffer;
    if (!clip_.ib) clip_.ib = new SDL_GPUBuffer;
    clip_.vb->data = v, clip_.vb->size = u32(vsize), clip_.vb->vertices = false;
    clip_.ib->data = i, clip_.ib->size = u32(isize), clip_.ib->vertices = false;
    return true;
}

void View3D::flush_batch() {
    batch_ = false;
    pending_cmd_ = nullptr;
}

// Grown, never shrunk (as the desktop's): the view draws into its corner (used_w_ x used_h_), so a view switching between
// the whole screen and the letterbox's rect keeps one target instead of making a new one each time.
bool View3D::ensure_target(SDL_Renderer* renderer, int w, int h) {
    if (w <= width_ && h <= height_ && wrapper_) return true;
    w = std::max(w, width_), h = std::max(h, height_);
    release_target();
    color_ = gpu3d().create_texture(unsigned(w), unsigned(h), 1, true);
    if (!color_) return false;
    wrapper_ = wrap_texture(renderer, color_, w, h);
    if (!wrapper_) {
        release_target();
        return false;
    }
    width_ = w, height_ = h;
    samples_ = 1;
    return true;
}

void View3D::release_target() {
    if (wrapper_) SDL_DestroyTexture(wrapper_);
    wrapper_ = nullptr;
    gpu3d().release_texture(color_);
    color_ = nullptr;
    composed_ = {};
    drawn_.drawn = false;
    accum_count_ = 0;
    width_ = height_ = 0;
}

// The off-screen slots (render_offscreen) outlive the view's target, as on the desktop: a slot's picture may already be in
// the frame's items (the wet road's reflection) when the view's target is remade, and its texture must not go first.
void View3D::release_offscreen() {
    for (Offscreen& o : offscreen_) {
        ctx_.forget_target(o.color);
        gpu3d().release_texture(o.color);
        o = {};
    }
}

void View3D::release_dof_levels() {}
void View3D::release_accumulation() { accum_count_ = 0; }
// The last picture drawn (color_'s used corner), read once the GPU has finished: a photo's or a capture's, so the wait
// and the uncached reads do not matter. Opaque (texel alpha is reflectivity).
bool View3D::read_picture(std::vector<u32>& rgba, int& w, int& h) {
    if (on_display_ || !color_ || !color_->data || used_w_ <= 0 || used_h_ <= 0) return false; // (on_display_: none kept)
    gpu3d().device().finish();
    const size_t pw = size_t(used_w_), ph = size_t(used_h_);
    rgba.resize(pw * ph);
    for (size_t y = 0; y < ph; ++y)
        std::memcpy(rgba.data() + y * pw, static_cast<const u8*>(color_->data) + y * color_->stride, pw * 4);
    for (u32& c : rgba) c |= 0xFF000000u;
    w = int(pw), h = int(ph);
    return true;
}

SDL_GPUTexture* View3D::placeholder_cube() {
    if (placeholder_cube_) return placeholder_cube_;
    placeholder_cube_ = gpu3d().create_texture(1, 1, 1, false, true);
    if (placeholder_cube_) {
        const u32 grey = 0xFF808080u;
        for (unsigned f = 0; f < 6; ++f) gpu3d().write_level(placeholder_cube_, 0, f, &grey);
    }
    return placeholder_cube_;
}

// ---------------------------------------------------------------------------------------------------------------------
// Scenes recorded behind (render/gxm/recorder.h). A scene's draws are View3D::encode's, made on a recording thread by a
// View3D of that thread's own (its scratch: the visible list, the sorts, the pipeline cache), into a command list; the
// main thread runs the lists in the order the scenes were asked for, each in its own scene, when anything next draws
// (Device::run_recorded). The GPU sees what it would have seen. Not with the guard band (the exact programs): its pieces
// are the view's own.
//
// The view on the display in several lists (GT3R_GXM_SPLIT=<n> through args.txt's --env: 2 by default, 0 or 1 for one list,
// never more than there are recording threads): its scene is the longest to record by far, and the main thread waits for it. Each part is a job of its own,
// on whichever recording thread takes it, and makes the draw units [lo, hi) of the scene (View3D::part_unit; encode's
// account of what a unit is); the main thread runs the parts' lists one after another in the view's scene, so the GPU
// sees the draws in the order one list had them. A part's list begins as an encode begins, with nothing taken as set,
// and its memory is the frame's as any list's (render/gxm/recorder.h): the parts are given after the frame has begun and
// run before it ends, each checked as a list of its own.
//   The cuts come from the units the scene had in the view's last picture (none yet: one list, which counts them) and
// the parts' shares, moved after each picture towards what would have ended the parts' recording at the same moment.
// They decide only which list a draw is in: a scene with fewer units than a cut leaves the later lists empty, one
// with more puts the rest in the last.
//   GT3R_GXM_SPLIT_AT=<permille>: the first part's share fixed (the others share the rest evenly), to compare pictures.
//   GT3R_GXM_SPLIT_RUN=<mask>: only these parts' lists are run (bit 0 the first), the others recorded and left out: with
// GT3R_GXM_SERIAL=1 and GT3R_GXM_THREADS_LOG, a hang then names the part.
//   Why: recorded whole, the view kept the main thread waiting 9.7 ms a frame on paris_rally; in two lists 5.0 ms, the
// frame's work 29.6 -> 24.0 ms (tsukuba 17.0 -> 14.3). What each list repeats of the encode (visibility, sorts) is about
// 6% of it. The main thread making a part itself was tried and lost (it reaches the view too late; docs/VITA.md).

namespace {
constexpr unsigned kMaxParts = gxm::Recorder::SplitTimes::kMaxParts;
constexpr u32 kSplitLeast = 128; // a scene with fewer units than this stays one list

struct SplitOptions {
    unsigned parts = 2;
    int at = -1;          // GT3R_GXM_SPLIT_AT
    unsigned run = ~0u;   // GT3R_GXM_SPLIT_RUN
};
const SplitOptions& split_options() {
    static const SplitOptions o = [] {
        SplitOptions v;
        if (const char* e = std::getenv("GT3R_GXM_SPLIT"); e && *e) v.parts = unsigned(std::clamp(std::atoi(e), 1, int(kMaxParts)));
        if (const char* e = std::getenv("GT3R_GXM_SPLIT_AT"); e && *e) v.at = std::clamp(std::atoi(e), 0, 1000);
        if (const char* e = std::getenv("GT3R_GXM_SPLIT_RUN"); e && *e) v.run = unsigned(std::strtoul(e, nullptr, 0));
        if (v.parts > 1)
            LOG_INFO("gxm: the view's scene in %u lists (GT3R_GXM_SPLIT)%s%s", v.parts, v.at >= 0 ? ", the first part's share fixed (GT3R_GXM_SPLIT_AT)" : "",
                     v.run != ~0u ? ", not every part run (GT3R_GXM_SPLIT_RUN)" : "");
        return v;
    }();
    return o;
}
uint64_t now_us() { return SDL_GetTicksNS() / 1000; }
} // namespace

struct View3D::Recorded {
    View3D* from = nullptr;
    // The scene's lists: one, or the parts of a split scene, in the order they are run.
    struct Part {
        Recorded* scene = nullptr;
        int job = -1;
        u32 lo = 0, hi = ~0u; // its draw units
        u32 units = 0;        // those it counted (the last part: the scene's)
        uint64_t began_us = 0, took_us = 0;
        DrawStats stats;
        bool frame_alpha_written = false;
    } part[kMaxParts];
    unsigned parts = 1;
    bool counted = false; // the units are counted (the view on the display, with GT3R_GXM_SPLIT)
    uint64_t given_us = 0;
    SDL_GPUTexture* target = nullptr; // (null: the display's scene)
    int w = 0, h = 0, face = -1;
    gxm::Gpu3D::SceneKind kind = gxm::Gpu3D::kOtherTarget;
    bool env_cube = false, env_sphere = false, keep_stats = false;
    float clear[4] = {};
    Mat4 view, proj;
    Vec3 eye;
    const std::vector<DrawItem>* items = nullptr; // own_items or the caller's (draw_behind: theirs until finish)
    const DrawOptions* opt = nullptr;
    std::vector<DrawItem> own_items;
    DrawOptions own_opt;
    const std::vector<PrePlaced>* preplaced = nullptr; // (the cube's faces: from's cube_placed_, kept until run)
    int offscreen_w = 0, offscreen_h = 0;

    static Recorded list[gxm::Recorder::kMaxJobs];
    static unsigned count;
};
View3D::Recorded View3D::Recorded::list[gxm::Recorder::kMaxJobs];
unsigned View3D::Recorded::count = 0;

namespace {
// The recording thread's own view (never freed: it borrows the placeholder cube and the quad of the views it draws for).
View3D& thread_view(GpuContext& ctx) {
    thread_local View3D* v = nullptr;
    if (!v) v = new View3D(ctx);
    return *v;
}
} // namespace

// On a recording thread: the scene's draws, as scene_gxm and render_env_cube make them on the main thread.
void View3D::record_job(void* arg) {
    Recorded::Part& part = *static_cast<Recorded::Part*>(arg);
    Recorded& r = *part.scene;
    part.began_us = now_us();
    View3D& v = thread_view(r.from->ctx_);
    v.part_on_ = r.counted, v.part_lo_ = part.lo, v.part_hi_ = part.hi, v.part_next_ = 0;
    v.placeholder_cube_ = r.from->placeholder_cube_, v.quad_vb_ = r.from->quad_vb_, v.quad_ib_ = r.from->quad_ib_;
    v.guard_on_ = false, v.hdr_active_ = false, v.osp_pass_ = 0, v.osp_rest_ = false, v.one_sample_pass_ = false;
    v.frame_alpha_written_ = false;
    v.spin_rects_.clear();
    v.spin_px_ = 0;
    v.offscreen_w_ = r.offscreen_w, v.offscreen_h_ = r.offscreen_h;
    gxm::Gpu3D& g = gpu3d();
    g.set_env_cube(r.env_cube), g.set_env_sphere(r.env_sphere), g.set_scene_kind(r.kind);
    if (r.preplaced) {
        v.encode(nullptr, nullptr, r.view, r.proj, r.eye, *r.items, *r.opt, Items::All, r.preplaced);
    } else {
        v.encode(nullptr, nullptr, r.view, r.proj, r.eye, *r.items, *r.opt, Items::Early);
        const DrawStats early = v.stats_;
        if (!v.part_past()) { // (a part that ends among the early items has nothing of the late ones)
            v.encode(nullptr, nullptr, r.view, r.proj, r.eye, *r.items, *r.opt, Items::Late);
            v.stats_.meshes_drawn += early.meshes_drawn, v.stats_.meshes_culled += early.meshes_culled;
            v.stats_.draw_calls += early.draw_calls, v.stats_.triangles += early.triangles;
        }
    }
    part.stats = v.stats_;
    part.frame_alpha_written = v.frame_alpha_written_;
    part.units = v.part_next_;
    v.part_on_ = false;
    part.took_us = now_us() - part.began_us;
}

// After a split view's lists are run: the scene's units for its next picture's cuts, and the parts' shares moved towards
// what would have ended their recording together. A part k began s_k after the scene was given and made its n_k units in
// d_k: at its rate r_k = n_k / d_k, the parts end together at f = (T + sum r_k s_k) / sum r_k with n_k = r_k (f - s_k).
void View3D::split_done(Recorded& r) {
    Split& sp = r.from->split_;
    const Recorded::Part& last = r.part[r.parts - 1];
    sp.total = last.units;
    gxm::Recorder::SplitTimes& st = gxm::recorder().main_times.split;
    if (r.parts < 2) return;
    ++st.frames, st.parts = r.parts;
    double rate[kMaxParts], start[kMaxParts], sum_r = 0, sum_rs = 0;
    bool known = last.units > 0;
    for (unsigned k = 0; k < r.parts; ++k) {
        const Recorded::Part& p = r.part[k];
        const u32 n = std::min(p.hi, last.units) > p.lo ? std::min(p.hi, last.units) - p.lo : 0;
        start[k] = p.began_us > r.given_us ? double(p.began_us - r.given_us) : 0.0;
        st.work_us[k] += p.took_us, st.start_us[k] += uint64_t(start[k]), st.units[k] += n;
        known = known && n > 0 && p.took_us > 0;
        rate[k] = known ? double(n) / double(p.took_us) : 0.0;
        sum_r += rate[k], sum_rs += rate[k] * start[k];
    }
    if (!known || split_options().at >= 0 || sp.parts != r.parts) return;
    const double end = (double(last.units) + sum_rs) / sum_r;
    double want[kMaxParts], sum = 0;
    for (unsigned k = 0; k < r.parts; ++k) sum += want[k] = std::max(rate[k] * (end - start[k]), 0.05 * double(last.units));
    for (unsigned k = 0; k < r.parts; ++k) sp.share[k] = 0.75f * sp.share[k] + 0.25f * float(want[k] / sum);
}

// On the main thread (Device::run_recorded): the recorded scenes, in order, each begun, cleared, its list run and ended.
void View3D::run_recorded() {
    gxm::Gpu3D& g = gpu3d();
    const gxm::Gpu3D::SceneKind kind = g.scene_kind();
    const unsigned n = Recorded::count;
    Recorded::count = 0; // (first: a scene begun below asks again, and finds none)
    for (unsigned i = 0; i < n; ++i) {
        Recorded& r = Recorded::list[i];
        g.set_scene_kind(r.kind);
        gxm::Recorder& rec = gxm::recorder();
        gxm::Recorder::RunTimes& times = rec.main_times.run[r.target ? 0 : 1];
        const uint64_t t0 = now_us();
        const bool open = r.target ? (g.begin_scene(r.target, r.w, r.h, r.face), true) : g.begin_display_scene(r.w, r.h);
        if (open) {
            const uint64_t t1 = now_us();
            g.renderer2d().fill_scene({r.clear[0], r.clear[1], r.clear[2], r.clear[3]});
            const uint64_t t2 = now_us();
            // (A split scene's lists one after another: the draws in the order one list had them.)
            for (unsigned k = 0; k < r.parts; ++k)
                rec.execute(r.part[k].job, r.parts < 2 || (split_options().run >> k & 1), &times.wait_us, &times.execute_us);
            const uint64_t t3 = now_us();
            if (r.target) g.end_scene();
            else g.end_display_scene();
            times.begin_us += t1 - t0, times.clear_us += t2 - t1, times.end_us += now_us() - t3;
            ++times.scenes, times.lists += r.parts;
            for (unsigned k = 0; k < r.parts; ++k) rec.ended(r.part[k].job);
        } else {
            for (unsigned k = 0; k < r.parts; ++k) rec.discard(r.part[k].job);
        }
        // The scene's counts: the meshes as the last part found them (it runs the encodes whole), the draws every
        // part's own.
        const Recorded::Part& last = r.part[r.parts - 1];
        DrawStats stats = last.stats;
        bool frame_alpha_written = last.frame_alpha_written;
        for (unsigned k = 0; k + 1 < r.parts; ++k) {
            stats.draw_calls += r.part[k].stats.draw_calls, stats.triangles += r.part[k].stats.triangles;
            frame_alpha_written = frame_alpha_written || r.part[k].frame_alpha_written;
        }
        if (r.keep_stats) r.from->stats_ = stats, r.from->frame_alpha_written_ = frame_alpha_written;
        if (r.counted) split_done(r);
        r.from = nullptr, r.items = nullptr, r.opt = nullptr, r.preplaced = nullptr;
    }
    g.set_scene_kind(kind);
}

// The scene (as scene_gxm's or a face of render_env_cube's) recorded behind; false when it is to be drawn here and now:
// no recording threads, a scene no recording thread can take, the display's scene while the 2D draws into a texture.
// The items and options are copied unless draw_behind's finish() comes for them.
bool View3D::record_scene(SDL_GPUTexture* target, int w, int h, int face, const Mat4& view, const Mat4& proj, const Vec3& eye,
                          const std::vector<DrawItem>& items, const DrawOptions& opt, const std::vector<PrePlaced>* preplaced,
                          bool display, bool keep_stats) {
    gxm::Recorder& rec = gxm::recorder();
    gxm::Gpu3D& g = gpu3d();
    // (The display's scene only under draw_behind: the overlay drawn right after it would run it at once.)
    if (!rec.threads() || opt.wire != WireMode::Off || (display && (!later_ || g.renderer2d().target()))) return false;
    // GT3R_GXM_RECORD=<mask> (through args.txt's --env; to bring the recording up on the device in steps): 1 the
    // environment cube's faces, 2 the other scenes into targets, 4 the view on the display. All by default.
    static const unsigned scope = [] {
        const char* e = std::getenv("GT3R_GXM_RECORD");
        const unsigned mask = e && *e ? unsigned(std::strtoul(e, nullptr, 0)) & 7u : 7u;
        if (mask != 7u) LOG_INFO("gxm: recording only scenes of mask %u (GT3R_GXM_RECORD: 1 cube faces, 2 targets, 4 the display's view)", mask);
        return mask;
    }();
    if (!(scope & (face >= 0 ? 1u : display ? 4u : 2u))) return false;
    // The frame begun before a thread takes its memory for the list: the first scene of a frame is often one recorded
    // here, and until the frame has begun its slice of the ring is neither waited for nor started again
    // (Device::begin_frame, frame_alloc).
    g.begin_frame();
    // The view on the display in several lists (above): an opaque picture's scene (a picture over a transparent clear
    // ends with a pass over what its draws covered, which no part alone knows).
    const SplitOptions& so = split_options();
    const bool counted = display && face < 0 && !preplaced && so.parts > 1 && opt.clear[3] >= 1.0f && !opt.transmission;
    unsigned parts = 1;
    if (counted) {
        const unsigned wanted = std::min(so.parts, rec.threads());
        if (split_.parts != wanted && wanted > 1) {
            split_.parts = wanted;
            for (unsigned k = 0; k < wanted; ++k) split_.share[k] = 1.0f / float(wanted);
            if (so.at >= 0) {
                split_.share[0] = float(so.at) / 1000.0f;
                for (unsigned k = 1; k < wanted; ++k) split_.share[k] = (1.0f - split_.share[0]) / float(wanted - 1);
            }
        }
        if (split_.total >= kSplitLeast) parts = std::min(so.parts, rec.threads()); // (no more lists than threads to record them)
    }
    if (Recorded::count == gxm::Recorder::kMaxJobs || rec.free_jobs() < parts) g.device().run_recorded(); // (all taken: those first)
    if (rec.free_jobs() < parts) parts = 1;
    // What the recording thread's view borrows, made here.
    placeholder_cube();
    if (!ensure_quad()) return false;
    Recorded& r = Recorded::list[Recorded::count];
    r.from = this;
    r.target = display ? nullptr : target;
    r.w = w, r.h = h, r.face = face;
    r.kind = g.scene_kind();
    r.env_cube = opt.env_cube && !opt.env_sphere, r.env_sphere = opt.env_sphere != nullptr;
    if (face >= 0) r.env_cube = r.env_sphere = false; // (render_env_cube: the gradient)
    r.keep_stats = keep_stats;
    for (int i = 0; i < 4; ++i) r.clear[i] = opt.clear[i];
    if (face >= 0) r.clear[3] = 1.0f;
    r.view = view, r.proj = proj, r.eye = eye;
    if (preplaced) { // (render_env_cube's faces: its own copy, cube_items_, which cube_placed_ points into)
        r.own_opt = opt;
        r.items = &items, r.opt = &r.own_opt;
    } else if (later_ && display) {
        r.items = &items, r.opt = &opt;
    } else {
        r.own_items.assign(items.begin(), items.end());
        r.own_opt = opt;
        r.items = &r.own_items, r.opt = &r.own_opt;
    }
    r.preplaced = preplaced;
    r.offscreen_w = offscreen_w_, r.offscreen_h = offscreen_h_;
    r.parts = parts, r.counted = counted;
    float share = 0;
    for (unsigned k = 0; k < parts; ++k) {
        Recorded::Part& p = r.part[k];
        p = {};
        p.scene = &r;
        p.lo = k ? r.part[k - 1].hi : 0;
        share += split_.share[k];
        p.hi = k + 1 < parts ? std::max(p.lo, u32(std::lround(double(share) * double(split_.total)))) : ~0u;
    }
    r.given_us = now_us();
    for (unsigned k = 0; k < parts; ++k) {
        r.part[k].job = rec.submit(record_job, &r.part[k], unsigned(w), unsigned(h));
        if (r.part[k].job < 0) { // (none to give: the parts given are let go, and the scene is drawn here)
            for (unsigned j = 0; j < k; ++j) rec.discard(r.part[j].job);
            r.from = nullptr;
            return false;
        }
    }
    if (parts > 1 && rec.log_lists()) {
        static int logged = 0;
        if (logged++ < 8)
            LOG_INFO("gxm: the view's scene in %u lists: cuts at units %u, %u, %u of %u in its last picture", parts, unsigned(r.part[0].hi),
                     parts > 2 ? unsigned(r.part[1].hi) : 0u, parts > 3 ? unsigned(r.part[2].hi) : 0u, unsigned(split_.total));
    }
    ++Recorded::count;
    g.device().set_recorded(&View3D::run_recorded);
    return true;
}

bool View3D::draw_behind() {
    later_ = gxm::recorder().threads() > 0;
    return later_;
}

void View3D::finish() {
    if (!later_) return;
    later_ = false;
    gxm::Recorder::MainTimes& times = gxm::recorder().main_times;
    const uint64_t t0 = now_us();
    // The overlay's vertices made ready first (prepare_2d), while the view's lists are still being recorded: the wait for
    // them below is the shorter for it, and the overlay's draws after them are a few calls.
    const bool overlay = later_overlay_ && !later_overlay_->empty();
    const bool ready = overlay && prepare_2d(later_renderer_, *later_overlay_);
    const uint64_t t1 = now_us();
    gpu3d().device().run_recorded();
    const uint64_t t2 = now_us();
    if (ready) submit_prepared_2d(later_renderer_);
    else if (overlay) submit_2d(later_renderer_, *later_overlay_);
    later_overlay_ = nullptr, later_renderer_ = nullptr;
    const uint64_t t3 = now_us();
    times.overlay_ready_us += t1 - t0, times.overlay_us += t3 - t2, times.finish_us += t3 - t0, ++times.finishes;
}

// The screen overlay drawn here and now with the 2D renderer (no scene recorded behind).
static void overlay_2d(SDL_Renderer* renderer, const ScreenBatch& b) {
    if (prepare_2d(renderer, b)) submit_prepared_2d(renderer);
    else submit_2d(renderer, b);
}

// The scene into `target` (w x h of it): cleared to opt.clear, the early items, then the late ones. (Depth and stencil
// start from the target's background values: the far plane, 0.)
bool View3D::scene_gxm(SDL_GPUTexture* target, int w, int h, const Mat4& view, const Mat4& proj, const Vec3& eye,
                       const std::vector<DrawItem>& items, const DrawOptions& opt, bool guard, bool display) {
    if (!display && (!target || !target->surface.target)) return false;
    if (!opt.env_cube) placeholder_cube();
    if (has_depth_reset(items)) ensure_quad();
    gxm::Gpu3D& g = gpu3d();
    g.set_env_cube(opt.env_cube && !opt.env_sphere); // (View3D::encode: env_ground.w 1 or 2)
    g.set_env_sphere(opt.env_sphere != nullptr);     // (env_ground.w 3)
    g.set_scene_kind(guard ? gxm::Gpu3D::kMainView : gxm::Gpu3D::kOtherTarget); // (`guard`: View3D::draw's picture)
    // The guard band's pieces exist for the GS's colours, which it interpolates linearly on the screen: a piece's span,
    // not the triangle's. Its near plane is the projection's, and the far plane is cut in every pixel without it
    // (model_v.cg). The intent programs interpolate with perspective, which is the same however a triangle is clipped: the
    // GPU clips, and the search for the pieces is not made. (GT3R_GXM_GUARD=0 through args.txt's --env: none with the
    // exact programs either, to measure what the pieces cost: Gpu3D::guard_band_on_cpu.)
    // Recorded behind (record_scene): a view's picture only when it goes to the display under draw_behind (into a target
    // it is composited at once, which would wait for it), the other scenes whenever they can be.
    const bool behind = guard ? display && later_ : true;
    guard = guard && g.guard_band_on_cpu();
    if (!guard && behind && record_scene(target, w, h, -1, view, proj, eye, items, opt, nullptr, display, offscreen_w_ == 0)) return true;
    // `display`: in the display buffer's own scene, over what the 2D renderer drew there and under what it draws next.
    if (display) {
        if (!g.begin_display_scene(w, h)) return false;
    } else {
        g.begin_scene(target, w, h);
    }
    g.renderer2d().fill_scene({opt.clear[0], opt.clear[1], opt.clear[2], opt.clear[3]});
    sceGxmSetFrontStencilRef(g.device().context(), 1); // (the frame alpha's full bit: PipelineKey::stencil)
    guard_on_ = guard && opt.guard_near > 0 && upload_clipped(nullptr, view, proj, eye, items, opt);
    hdr_active_ = false;
    osp_pass_ = 0;
    one_sample_pass_ = false;
    frame_alpha_written_ = false;
    spin_rects_.clear();
    spin_px_ = 0;
    encode(nullptr, nullptr, view, proj, eye, items, opt, Items::Early);
    const DrawStats early = stats_; // (encode starts its counts afresh: the late items' add to the scene's, as the desktop's)
    encode(nullptr, nullptr, view, proj, eye, items, opt, Items::Late);
    stats_.meshes_drawn += early.meshes_drawn, stats_.meshes_culled += early.meshes_culled;
    stats_.draw_calls += early.draw_calls, stats_.triangles += early.triangles;
    if (display) g.end_display_scene();
    else g.end_scene();
    return true;
}

void View3D::draw(SDL_Renderer* renderer, const SDL_FRect& rect, const Mat4& view, const Mat4& proj, const Vec3& eye,
                  const std::vector<DrawItem>& items, const DrawOptions& opt) {
    // Logical (UI) rectangle -> physical pixels, as the desktop's.
    float sx = 1, sy = 1;
    int lw = 0, lh = 0;
    SDL_RendererLogicalPresentation mode;
    SDL_FRect lr;
    if (SDL_GetRenderLogicalPresentation(renderer, &lw, &lh, &mode) && lw > 0 && lh > 0 &&
        SDL_GetRenderLogicalPresentationRect(renderer, &lr)) {
        sx = lr.w / float(lw);
        sy = lr.h / float(lh);
    }
    auto px = [](float v) { return std::clamp(int(std::lround(v)), 1, 4096); };
    int pw = px(rect.w * sx), ph = px(rect.h * sy);
    // A view over the whole logical screen is drawn over the whole screen, pixel for pixel (960 x 544): the letterbox's
    // rounding (847 x 480 at 1.1333) would leave it a pixel or two narrower, and the 2D around it keeps its aspect.
    int ow = 0, oh = 0;
    const bool whole = opt.fixed_width <= 0 && lw > 0 && lh > 0 && std::fabs(rect.x) < 0.5f && std::fabs(rect.y) < 0.5f &&
                       std::fabs(rect.w - float(lw)) < 1.0f && std::fabs(rect.h - float(lh)) < 1.0f &&
                       !SDL_RenderClipEnabled(renderer) && SDL_GetRenderOutputSize(renderer, &ow, &oh) && ow > 0 && oh > 0;
    if (whole) pw = ow, ph = oh;
    if (opt.fixed_width > 0 && opt.fixed_height > 0) pw = opt.fixed_width, ph = opt.fixed_height;
    flush_batch();
    // DrawOptions::direct: a whole-screen opaque picture goes straight into the display buffer's scene. No scene of its
    // own, no 960 x 544 target written and read back by a composite quad: the tile renderer shades each pixel once, and
    // the 2D that follows (the overlay, the HUD) lands over it in the same scene. (GT3R_GXM_DIRECT=0 through args.txt's
    // --env: the off-screen picture, to compare.) The picture is then not kept: read_picture has none.
    static const bool direct_on = [] {
        const char* e = std::getenv("GT3R_GXM_DIRECT");
        return !e || *e != '0';
    }();
    on_display_ = false;
    if (whole && opt.direct && direct_on && opt.clear[3] >= 1.0f && opt.composite_alpha >= 1.0f && !opt.transmission &&
        scene_gxm(nullptr, pw, ph, view, proj, eye, items, opt, true, true)) {
        used_w_ = pw, used_h_ = ph;
        on_display_ = true;
        composed_ = {};
        if (later_) later_overlay_ = opt.overlay, later_renderer_ = renderer; // (finish)
        else if (opt.overlay && !opt.overlay->empty()) overlay_2d(renderer, *opt.overlay);
        return;
    }
    if (!ensure_target(renderer, pw, ph)) return;
    used_w_ = pw, used_h_ = ph;
    if (!scene_gxm(color_, pw, ph, view, proj, eye, items, opt, true)) return;
    composed_.texture = wrapper_;
    composed_.src = {0, 0, float(pw), float(ph)};
    if (whole) {
        SDL_SetRenderLogicalPresentation(renderer, 0, 0, SDL_LOGICAL_PRESENTATION_DISABLED);
        composite(renderer, {0, 0, float(pw), float(ph)}, opt);
        SDL_SetRenderLogicalPresentation(renderer, lw, lh, mode);
    } else {
        composite(renderer, rect, opt);
    }
    // The screen overlay (the glare, lamp glows, a mod course's weather) laid over the composited view with the 2D
    // renderer, under the HUD: the desktop draws it into the scene, under the post grade (none here).
    if (later_) later_overlay_ = opt.overlay, later_renderer_ = renderer; // (finish)
    else if (opt.overlay && !opt.overlay->empty()) overlay_2d(renderer, *opt.overlay);
}

bool View3D::draw_to(SDL_GPUTexture* target, int w, int h, const Mat4& view, const Mat4& proj, const Vec3& eye,
                     const std::vector<DrawItem>& items, const DrawOptions& opt, SDL_GPUCommandBuffer*, bool) {
    if (!target || w <= 0 || h <= 0) return false;
    const bool ok = scene_gxm(target, std::min(w, int(target->width)), std::min(h, int(target->height)), view, proj, eye, items, opt);
    if (ok) ctx_.note_target_drawn(target);
    return ok;
}

// As the desktop's: a box downsample into `dst` when the sizes differ, then the separable blur through `tmp` into `dst`,
// each pass a scene (render/gxm/shaders/resample_f.cg).
bool View3D::blur_to(SDL_GPUTexture* src, int sw, int sh, SDL_GPUTexture* tmp, SDL_GPUTexture* dst, int dw, int dh, int taps, float sigma,
                     SDL_GPUCommandBuffer*) {
    if (!src || !tmp || !dst || sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0 || !ensure_quad()) return false;
    gxm::Gpu3D& g = gpu3d();
    // ResampleUniforms for the w x h corner of a cap_w x cap_h texture, clamped half a texel in (Resample::corner).
    auto corner = [](float (&u)[20], float w, float h, float cap_w, float cap_h) {
        std::fill(std::begin(u), std::end(u), 0.0f);
        u[0] = w / cap_w, u[1] = h / cap_h;
        u[4] = 0.5f / cap_w, u[5] = 0.5f / cap_h, u[6] = (w - 0.5f) / cap_w, u[7] = (h - 0.5f) / cap_h;
        u[8] = u[9] = 1.0f;
        u[16] = u[17] = u[18] = u[19] = 1.0f;
    };
    float u[20];
    SDL_GPUTexture* h_src = src;
    if (sw != dw || sh != dh) {
        const int nx = std::clamp(int(std::ceil(float(sw) / float(dw) * 0.5f)), 1, 8);
        const int ny = std::clamp(int(std::ceil(float(sh) / float(dh) * 0.5f)), 1, 8);
        corner(u, float(sw), float(sh), float(src->width), float(src->height));
        u[8] = float(nx), u[9] = float(ny), u[10] = 1.0f / float(dw * nx) * u[0], u[11] = 1.0f / float(dh * ny) * u[1];
        if (!g.resample(src, dst, dw, dh, u, quad_vb_, quad_ib_)) return false;
        h_src = dst;
    }
    const float n = float(std::clamp(taps, 1, 15));
    for (int pass = 0; pass < 2; ++pass) {
        SDL_GPUTexture* from = pass == 0 ? h_src : tmp;
        SDL_GPUTexture* to = pass == 0 ? tmp : dst;
        corner(u, float(dw), float(dh), float(from->width), float(from->height));
        u[8 + pass] = n;
        u[10 + pass] = pass == 0 ? 1.0f / float(from->width) : 1.0f / float(from->height);
        u[12 + pass] = sigma;
        if (!g.resample(from, to, dw, dh, u, quad_vb_, quad_ib_)) return false;
    }
    return true;
}

bool View3D::ensure_cube(int size) {
    if (cube_ && cube_size_ == size) return true;
    gpu3d().release_texture(cube_);
    cube_ = gpu3d().create_cube_target(unsigned(size));
    cube_size_ = cube_ ? size : 0;
    return cube_ != nullptr;
}

// As the desktop's (view3d.cpp): the six faces' scenes, each into its face of the cube.
SDL_GPUTexture* View3D::render_env_cube(const Vec3& pos, const std::vector<DrawItem>& items, const DrawOptions& opt, int size,
                                        unsigned faces) {
    gpu3d().device().run_recorded(); // (the faces recorded before read cube_placed_ and draw into the cube)
    if (!ensure_cube(size)) return nullptr;
    const Uint64 t0 = SDL_GetTicksNS();
    struct Timed {
        Uint64 t0;
        ~Timed() { hitch::work.env_ms += double(SDL_GetTicksNS() - t0) / 1e6; }
    } timed{t0};
    static const Vec3 kDir[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    static const Vec3 kUp[6] = {{0, 1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}, {0, 1, 0}, {0, 1, 0}};
    Mat4 proj = perspective(1.5707963f, 1.0f, 0.1f, std::max(opt.draw_distance, 10.0f) * 1.5f);
    for (int c = 0; c < 4; ++c) proj.at(0, c) = -proj.at(0, c);
    DrawStats keep = stats_;
    DrawOptions o = opt;
    o.env_cube = nullptr;
    o.mirrored = !opt.mirrored;
    cube_placed_.clear();
    for (const DrawItem& item : items) {
        const GpuModel* model = item.model;
        if (!model || !model->valid() || item.cinema_class == 2 || item.spin_mask_shape || item.offscreen_depth == 1) continue;
        const int lod = item_lod(item, o);
        const float max_dist = item.draw_distance >= 0 ? item.draw_distance : o.draw_distance;
        for_each_mesh(item, [&](size_t mi) {
            const GpuModel::MeshInfo& mesh = model->meshes()[mi];
            if (lod >= 0 && mesh.lod != lod) return;
            const Placed m = place(item, mesh, pos);
            if (!item.background && !item.helper && max_dist > 0 && m.dist - m.radius > max_dist) return;
            cube_placed_.push_back({&item, &mesh, m.world, m.center, m.radius, m.dist, m.scale});
        });
    }
    if (!opt.env_cube) placeholder_cube();
    if (has_depth_reset(items)) ensure_quad();
    gxm::Gpu3D& g = gpu3d();
    g.set_env_cube(false); // (o.env_cube is none: the gradient)
    g.set_env_sphere(false);
    g.set_scene_kind(gxm::Gpu3D::kEnvCube);
    guard_on_ = false, hdr_active_ = false, osp_pass_ = 0, one_sample_pass_ = false;
    // GT3R_GXM_CUBE_FACES=<mask> (through args.txt's --env; a measurement): only these of the six faces are drawn, the
    // others left as they were, so the frame's time against the whole cube's is what a face's scene costs.
    static const unsigned face_mask = [] {
        const char* e = std::getenv("GT3R_GXM_CUBE_FACES");
        return e && *e ? unsigned(std::strtoul(e, nullptr, 0)) & 0x3Fu : 0x3Fu;
    }();
    faces &= face_mask;
    // With recording threads the faces are recorded behind (record_scene), from a copy of the items the caller may change
    // before they are run.
    const std::vector<DrawItem>* face_items = &items;
    if (gxm::recorder().threads() && opt.wire == WireMode::Off && faces) {
        cube_items_.assign(items.begin(), items.end());
        for (PrePlaced& p : cube_placed_) p.item = cube_items_.data() + (p.item - items.data());
        face_items = &cube_items_;
    }
    for (int f = 0; f < 6; ++f) {
        if (!(faces & (1u << f))) continue;
        if (record_scene(cube_, size, size, f, look_at(pos, pos + kDir[f], kUp[f]), proj, pos, *face_items, o, &cube_placed_, false, false))
            continue;
        g.begin_scene(cube_, size, size, f);
        g.renderer2d().fill_scene({opt.clear[0], opt.clear[1], opt.clear[2], 1.0f});
        sceGxmSetFrontStencilRef(g.device().context(), 1);
        frame_alpha_written_ = false;
        spin_rects_.clear();
        spin_px_ = 0;
        encode(nullptr, nullptr, look_at(pos, pos + kDir[f], kUp[f]), proj, pos, *face_items, o, Items::All, &cube_placed_);
        g.end_scene();
    }
    stats_ = keep;
    ctx_.note_target_drawn(cube_);
    // Vita3K samples a texture over a surface it has drawn from its own copy of the surface, not as a cube: there
    // (GT3R_GXM_CUBE_COPY=1, through args.txt's --env) the cube is sampled from a copy. The Vita samples the faces where
    // they were drawn (swizzled surfaces are swizzled textures); the copy, read from uncached memory, is too slow there.
    static const bool copy_cube = [] {
        const char* e = std::getenv("GT3R_GXM_CUBE_COPY");
        return e && *e == '1';
    }();
    if (copy_cube) {
        if (!cube_copy_ || cube_copy_->bytes != cube_->bytes) {
            gpu3d().release_texture(cube_copy_);
            cube_copy_ = gpu3d().create_cube_copy(*cube_);
        }
        if (cube_copy_) {
            g.device().finish();
            std::memcpy(cube_copy_->data, cube_->data, cube_->bytes);
            ctx_.note_target_drawn(cube_copy_);
            return cube_copy_;
        }
    }
    return cube_;
}

// As the desktop's: a scene on the slot's own target, cleared to opt.clear. (The wet road's and GT4's road reflection
// buffers, their blur passes reading the other slot: GXM's scenes run in order, so a slot drawn over after another
// scene sampled it needs no copy.)
SDL_GPUTexture* View3D::render_offscreen(int slot, int w, int h, const Mat4& view, const Mat4& proj, const Vec3& eye,
                                         const std::vector<DrawItem>& items, const DrawOptions& opt) {
    if (slot < 0 || slot >= 4 || w <= 0 || h <= 0) return nullptr;
    Offscreen& o = offscreen_[slot];
    if (!o.color || o.w != w || o.h != h) {
        ctx_.forget_target(o.color);
        gpu3d().release_texture(o.color);
        o.color = gpu3d().create_texture(unsigned(w), unsigned(h), 1, true);
        o.w = o.color ? w : 0, o.h = o.color ? h : 0, o.samples = 1;
        if (!o.color) return nullptr;
    }
    DrawStats keep = stats_;
    offscreen_w_ = w, offscreen_h_ = h;
    const bool ok = scene_gxm(o.color, w, h, view, proj, eye, items, opt);
    offscreen_w_ = offscreen_h_ = 0;
    stats_ = keep;
    if (!ok) return nullptr;
    ctx_.note_target_drawn(o.color);
    return o.color;
}

} // namespace gt3r::render

#endif
