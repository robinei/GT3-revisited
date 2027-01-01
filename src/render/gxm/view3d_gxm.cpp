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
    // exact programs either, to measure what the pieces cost.)
    static const bool guard_wanted = [] {
        const char* e = std::getenv("GT3R_GXM_GUARD");
        return !e || *e != '0';
    }();
    guard = guard && guard_wanted && !g.intent();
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
        if (opt.overlay && !opt.overlay->empty()) submit_2d(renderer, *opt.overlay);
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
    if (opt.overlay && !opt.overlay->empty()) submit_2d(renderer, *opt.overlay);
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
    for (int f = 0; f < 6; ++f) {
        if (!(faces & (1u << f))) continue;
        g.begin_scene(cube_, size, size, f);
        g.renderer2d().fill_scene({opt.clear[0], opt.clear[1], opt.clear[2], 1.0f});
        sceGxmSetFrontStencilRef(g.device().context(), 1);
        frame_alpha_written_ = false;
        spin_rects_.clear();
        spin_px_ = 0;
        encode(nullptr, nullptr, look_at(pos, pos + kDir[f], kUp[f]), proj, pos, items, o, Items::All, &cube_placed_);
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
