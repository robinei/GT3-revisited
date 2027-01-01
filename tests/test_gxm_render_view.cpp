// render/gxm/render_view.h (the Vita GXM renderer's copy of SDL's view state), held to SDL's own software renderer: the
// logical presentation's destination, the viewport, the clip rectangle and the mapping from window to render coordinates,
// on the window and on a target texture, for each presentation mode, scale and clip the game uses and some it does not.

#include "render/gxm/render_view.h"
#include "test_framework.h"

#include <SDL3/SDL.h>

#include <cmath>

using gt3r::render::gxm::RenderView;

namespace {

bool near(float a, float b) { return std::fabs(a - b) < 1e-3f; }
bool same(const SDL_FRect& a, const SDL_FRect& b) { return near(a.x, b.x) && near(a.y, b.y) && near(a.w, b.w) && near(a.h, b.h); }
bool same(const SDL_Rect& a, const SDL_Rect& b) { return a.x == b.x && a.y == b.y && a.w == b.w && a.h == b.h; }

struct Case {
    int logical_w, logical_h;
    SDL_RendererLogicalPresentation mode;
    float sx, sy;
    bool clip;
    SDL_Rect clip_rect;
};

constexpr Case kCases[] = {
    {0, 0, SDL_LOGICAL_PRESENTATION_DISABLED, 1, 1, false, {}},
    {640, 448, SDL_LOGICAL_PRESENTATION_LETTERBOX, 1, 1, false, {}},
    {640, 448, SDL_LOGICAL_PRESENTATION_LETTERBOX, 1, 1, true, {13, 7, 301, 99}},
    {640, 480, SDL_LOGICAL_PRESENTATION_LETTERBOX, 1, 1, true, {0, 0, 640, 480}},
    {1920, 1080, SDL_LOGICAL_PRESENTATION_LETTERBOX, 1, 1, true, {100, 50, 200, 100}},
    {512, 448, SDL_LOGICAL_PRESENTATION_OVERSCAN, 1, 1, false, {}},
    {320, 240, SDL_LOGICAL_PRESENTATION_INTEGER_SCALE, 1, 1, true, {5, 5, 17, 19}},
    {960, 544, SDL_LOGICAL_PRESENTATION_STRETCH, 1, 1, false, {}},
    {0, 0, SDL_LOGICAL_PRESENTATION_DISABLED, 1.5f, 2.0f, true, {3, 4, 50, 60}},
    {640, 448, SDL_LOGICAL_PRESENTATION_LETTERBOX, 0.75f, 0.75f, true, {33, 21, 111, 77}},
};

// Applies a case to both and compares what SDL reports for the renderer's current target.
void check_case(SDL_Renderer* r, RenderView& v, const Case& c, int case_index) {
    SDL_SetRenderLogicalPresentation(r, c.logical_w, c.logical_h, c.mode);
    v.set_logical(c.logical_w, c.logical_h, c.mode);
    SDL_SetRenderScale(r, c.sx, c.sy);
    v.set_scale(c.sx, c.sy);
    SDL_SetRenderClipRect(r, c.clip ? &c.clip_rect : nullptr);
    v.set_clip(c.clip ? &c.clip_rect : nullptr);

    SDL_FRect dst{};
    SDL_GetRenderLogicalPresentationRect(r, &dst);
    SDL_Rect viewport{}, clip{};
    SDL_GetRenderViewport(r, &viewport);
    SDL_GetRenderClipRect(r, &clip);
    const bool ok = same(dst, v.logical_dst) && same(viewport, v.viewport()) && same(clip, v.clipping ? v.clip_rect : SDL_Rect{}) &&
                    SDL_RenderClipEnabled(r) == v.clipping;
    if (!ok)
        std::printf("case %d: SDL dst %g,%g %gx%g viewport %dx%d; ours dst %g,%g %gx%g viewport %dx%d\n", case_index, dst.x, dst.y, dst.w, dst.h,
                    viewport.w, viewport.h, v.logical_dst.x, v.logical_dst.y, v.logical_dst.w, v.logical_dst.h, v.viewport().w, v.viewport().h);
    CHECK(ok);
}

} // namespace

TEST(gxm_render_view_matches_sdl_on_the_window) {
    SDL_Surface* surface = SDL_CreateSurface(960, 544, SDL_PIXELFORMAT_RGBA32);
    SDL_Renderer* r = surface ? SDL_CreateSoftwareRenderer(surface) : nullptr;
    CHECK(r);
    if (!r) return;
    RenderView v;
    v.reset(960, 544, true);
    int i = 0;
    for (const Case& c : kCases) {
        check_case(r, v, c, i++);
        // The window's mapping (what touches and the mouse go through).
        for (const SDL_FPoint p : {SDL_FPoint{0, 0}, SDL_FPoint{123.5f, 77.25f}, SDL_FPoint{959, 543}}) {
            float sx = 0, sy = 0;
            SDL_RenderCoordinatesToWindow(r, p.x, p.y, &sx, &sy);
            if (c.logical_w && c.mode != SDL_LOGICAL_PRESENTATION_DISABLED) {
                // SDL maps by the logical rectangles before the scale; ours maps to pixels the same way.
                CHECK(near(sx, v.logical_dst.x + p.x * c.sx * v.logical_dst.w / v.logical_src.w));
                CHECK(near(sy, v.logical_dst.y + p.y * c.sy * v.logical_dst.h / v.logical_src.h));
            } else {
                CHECK(near(sx, v.to_pixel_x(p.x)));
                CHECK(near(sy, v.to_pixel_y(p.y)));
            }
        }
    }
    SDL_DestroyRenderer(r);
    SDL_DestroySurface(surface);
}

TEST(gxm_render_view_matches_sdl_on_a_target) {
    SDL_Surface* surface = SDL_CreateSurface(960, 544, SDL_PIXELFORMAT_RGBA32);
    SDL_Renderer* r = surface ? SDL_CreateSoftwareRenderer(surface) : nullptr;
    SDL_Texture* t = r ? SDL_CreateTexture(r, SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_TARGET, 700, 300) : nullptr;
    CHECK(t);
    if (!t) return;
    // The window's settings stay the window's.
    SDL_SetRenderLogicalPresentation(r, 640, 448, SDL_LOGICAL_PRESENTATION_LETTERBOX);
    SDL_SetRenderTarget(r, t);
    RenderView v;
    v.reset(700, 300, false);
    SDL_FRect dst{};
    SDL_GetRenderLogicalPresentationRect(r, &dst);
    CHECK(same(dst, v.logical_dst));
    int i = 0;
    for (const Case& c : kCases) check_case(r, v, c, i++);
    SDL_SetRenderTarget(r, nullptr);
    SDL_GetRenderLogicalPresentationRect(r, &dst);
    RenderView window;
    window.reset(960, 544, true);
    window.set_logical(640, 448, SDL_LOGICAL_PRESENTATION_LETTERBOX);
    CHECK(same(dst, window.logical_dst));
    SDL_DestroyTexture(t);
    SDL_DestroyRenderer(r);
    SDL_DestroySurface(surface);
}
