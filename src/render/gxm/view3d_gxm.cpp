#if defined(__vita__)
// View3D's passes on the Vita's GXM device (docs/VITA.md in GT4 Revisited, "The native 3D"), in place of render/view3d.cpp's
// SDL_GPU passes. The draws are the desktop's own (view3d_encode.cpp, through the Vita's PassEncoder); the arithmetic and
// the composite are shared (view3d_plan.cpp, view3d_shared.cpp). A picture is one scene on the view's own 960 x 544 target
// at most: no render scale, MSAA, HDR, Cinema, mod shaders or post passes. Still to come: the guard band's clipped pieces,
// the environment cube, the off-screen renders, the blur, the photo modes' accumulation and the screen overlays.
#include "render/view3d.h"

#include "base/log.h"
#include "render/gxm/gpu3d.h"
#include "render/gxm/renderer2d.h"
#include "render/view3d_internal.h"

#include <algorithm>
#include <cmath>

namespace gt3r::render {

using gxm::gpu3d;
using namespace view3d_internal;

View3D::~View3D() {
    release_target();
    gpu3d().release_texture(placeholder_cube_);
    gpu3d().release_buffer(quad_vb_);
    gpu3d().release_buffer(quad_ib_);
}

void View3D::flush_batch() {
    batch_ = false;
    pending_cmd_ = nullptr;
}

bool View3D::ensure_target(SDL_Renderer* renderer, int w, int h) {
    if (w == width_ && h == height_ && wrapper_) return true;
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

void View3D::release_dof_levels() {}
void View3D::release_accumulation() { accum_count_ = 0; }
bool View3D::read_picture(std::vector<u32>&, int&, int&) { return false; }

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
                       const std::vector<DrawItem>& items, const DrawOptions& opt) {
    if (!target || !target->surface.target) return false;
    if (!opt.env_cube) placeholder_cube();
    if (has_depth_reset(items)) ensure_quad();
    gxm::Gpu3D& g = gpu3d();
    g.begin_scene(target, w, h);
    g.renderer2d().fill_scene({opt.clear[0], opt.clear[1], opt.clear[2], opt.clear[3]});
    guard_on_ = false;
    hdr_active_ = false;
    osp_pass_ = 0;
    one_sample_pass_ = false;
    frame_alpha_written_ = false;
    spin_rects_.clear();
    spin_px_ = 0;
    encode(nullptr, nullptr, view, proj, eye, items, opt, Items::Early);
    encode(nullptr, nullptr, view, proj, eye, items, opt, Items::Late);
    g.end_scene();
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
    if (opt.fixed_width > 0 && opt.fixed_height > 0) pw = opt.fixed_width, ph = opt.fixed_height;
    flush_batch();
    if (!ensure_target(renderer, pw, ph)) return;
    used_w_ = pw, used_h_ = ph;
    if (!scene_gxm(color_, pw, ph, view, proj, eye, items, opt)) return;
    composed_.texture = wrapper_;
    composed_.src = {0, 0, float(pw), float(ph)};
    composite(renderer, rect, opt);
}

bool View3D::draw_to(SDL_GPUTexture* target, int w, int h, const Mat4& view, const Mat4& proj, const Vec3& eye,
                     const std::vector<DrawItem>& items, const DrawOptions& opt, SDL_GPUCommandBuffer*, bool) {
    if (!target || w <= 0 || h <= 0) return false;
    const bool ok = scene_gxm(target, std::min(w, int(target->width)), std::min(h, int(target->height)), view, proj, eye, items, opt);
    if (ok) ctx_.note_target_drawn(target);
    return ok;
}

bool View3D::blur_to(SDL_GPUTexture*, int, int, SDL_GPUTexture*, SDL_GPUTexture*, int, int, int, float, SDL_GPUCommandBuffer*) {
    return false;
}

SDL_GPUTexture* View3D::render_env_cube(const Vec3&, const std::vector<DrawItem>&, const DrawOptions&, int, unsigned) {
    return nullptr;
}

SDL_GPUTexture* View3D::render_offscreen(int, int, int, const Mat4&, const Mat4&, const Vec3&, const std::vector<DrawItem>&,
                                         const DrawOptions&) {
    return nullptr;
}

} // namespace gt3r::render

#endif
