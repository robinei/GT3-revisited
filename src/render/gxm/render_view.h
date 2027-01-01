#pragma once

// The view state of one SDL_Renderer target, computed as SDL 3 computes it (SDL_render.c: UpdateLogicalPresentation,
// UpdatePixelViewport, UpdatePixelClipRect), for the Vita's GXM renderer that stands in for SDL's (docs: GT4's
// docs/VITA.md, stage 3). Each target, the window and every target texture, has its own: logical presentation, scale
// and clip rectangle. The viewport is always the whole target (the game sets no other). Portable, so the desktop tests
// can hold it to SDL's own renderer.

#include <SDL3/SDL_rect.h>
#include <SDL3/SDL_render.h>
#include <SDL3/SDL_stdinc.h>

namespace gt3r::render::gxm {

struct RenderView {
    int target_w = 0, target_h = 0; // the target's size in pixels

    SDL_RendererLogicalPresentation logical_mode = SDL_LOGICAL_PRESENTATION_DISABLED;
    int logical_w = 0, logical_h = 0;
    SDL_FRect logical_src{}, logical_dst{};
    SDL_FPoint logical_scale{1, 1}, logical_offset{0, 0};

    SDL_FPoint scale{1, 1};
    SDL_FPoint current_scale{1, 1}; // scale * logical_scale

    int pixel_w = 0, pixel_h = 0; // the logical destination's size in pixels
    SDL_Rect pixel_viewport{};    // where drawing lands in the target
    bool clipping = false;
    SDL_Rect clip_rect{};       // in the viewport's units
    SDL_Rect pixel_clip_rect{}; // in pixels, from the viewport's corner

    // A target's view as SDL starts it: the window's computed, a texture's with an empty logical rectangle until its
    // presentation is first set (SDL_CreateTexture).
    void reset(int w, int h, bool window) {
        *this = RenderView{};
        target_w = w, target_h = h;
        if (window) return update_logical();
        pixel_w = w, pixel_h = h;
        update_pixel_viewport();
        update_pixel_clip();
    }

    void set_logical(int w, int h, SDL_RendererLogicalPresentation mode) {
        logical_mode = mode;
        logical_w = mode == SDL_LOGICAL_PRESENTATION_DISABLED ? 0 : w;
        logical_h = mode == SDL_LOGICAL_PRESENTATION_DISABLED ? 0 : h;
        update_logical();
    }

    void set_scale(float x, float y) {
        scale = {x, y};
        current_scale = {x * logical_scale.x, y * logical_scale.y};
        update_pixel_viewport();
        update_pixel_clip();
    }

    void set_clip(const SDL_Rect* rect) {
        clipping = rect != nullptr;
        clip_rect = rect ? *rect : SDL_Rect{};
        update_pixel_clip();
    }

    // The viewport in its own units (SDL_GetRenderViewport).
    SDL_Rect viewport() const {
        return {0, 0, int(SDL_ceilf(float(pixel_w) / current_scale.x)), int(SDL_ceilf(float(pixel_h) / current_scale.y))};
    }

    // A point in the render's units to the target's pixels.
    float to_pixel_x(float x) const { return x * current_scale.x + float(pixel_viewport.x); }
    float to_pixel_y(float y) const { return y * current_scale.y + float(pixel_viewport.y); }

    // The pixels drawing may touch: the viewport, cut to the clip rectangle when clipping, cut to the target.
    SDL_Rect pixel_scissor() const {
        SDL_Rect r = pixel_viewport;
        if (clipping) {
            const SDL_Rect c{pixel_viewport.x + pixel_clip_rect.x, pixel_viewport.y + pixel_clip_rect.y, pixel_clip_rect.w, pixel_clip_rect.h};
            if (!SDL_GetRectIntersection(&r, &c, &r)) return {0, 0, 0, 0};
        }
        const SDL_Rect whole{0, 0, target_w, target_h};
        if (!SDL_GetRectIntersection(&r, &whole, &r)) return {0, 0, 0, 0};
        return r;
    }

private:
    void update_pixel_viewport() {
        pixel_viewport.x = int(SDL_floorf(logical_offset.x));
        pixel_viewport.y = int(SDL_floorf(logical_offset.y));
        pixel_viewport.w = pixel_w;
        pixel_viewport.h = pixel_h;
    }

    void update_pixel_clip() {
        pixel_clip_rect.x = int(SDL_floorf(float(clip_rect.x) * current_scale.x));
        pixel_clip_rect.y = int(SDL_floorf(float(clip_rect.y) * current_scale.y));
        pixel_clip_rect.w = int(SDL_ceilf(float(clip_rect.w) * current_scale.x));
        pixel_clip_rect.h = int(SDL_ceilf(float(clip_rect.h) * current_scale.y));
    }

    void update_logical() {
        const float lw = float(logical_w), lh = float(logical_h);
        const float ow = float(target_w), oh = float(target_h);
        logical_src = {0, 0, lw, lh};
        if (logical_mode == SDL_LOGICAL_PRESENTATION_DISABLED) {
            logical_dst = {0, 0, ow, oh};
            logical_offset = {0, 0};
            logical_scale = {1, 1};
            current_scale = scale;
        } else {
            const float want_aspect = lw / lh, real_aspect = ow / oh;
            if (lw <= 0 || lh <= 0) {
                logical_dst = {0, 0, ow, oh};
            } else if (logical_mode == SDL_LOGICAL_PRESENTATION_INTEGER_SCALE) {
                float s = want_aspect > real_aspect ? float(int(ow) / int(lw)) : float(int(oh) / int(lh));
                if (s < 1) s = 1;
                logical_dst.w = SDL_floorf(lw * s);
                logical_dst.x = (ow - logical_dst.w) / 2;
                logical_dst.h = SDL_floorf(lh * s);
                logical_dst.y = (oh - logical_dst.h) / 2;
            } else if (logical_mode == SDL_LOGICAL_PRESENTATION_STRETCH || SDL_fabsf(want_aspect - real_aspect) < 0.0001f) {
                logical_dst = {0, 0, ow, oh};
            } else if (want_aspect > real_aspect) {
                if (logical_mode == SDL_LOGICAL_PRESENTATION_LETTERBOX) {
                    const float s = ow / lw;
                    logical_dst.x = 0, logical_dst.w = ow;
                    logical_dst.h = SDL_floorf(lh * s);
                    logical_dst.y = (oh - logical_dst.h) / 2;
                } else {
                    const float s = oh / lh;
                    logical_dst.y = 0, logical_dst.h = oh;
                    logical_dst.w = SDL_floorf(lw * s);
                    logical_dst.x = (ow - logical_dst.w) / 2;
                }
            } else {
                if (logical_mode == SDL_LOGICAL_PRESENTATION_LETTERBOX) {
                    const float s = oh / lh;
                    logical_dst.y = 0, logical_dst.h = oh;
                    logical_dst.w = SDL_floorf(lw * s);
                    logical_dst.x = (ow - logical_dst.w) / 2;
                } else {
                    const float s = ow / lw;
                    logical_dst.x = 0, logical_dst.w = ow;
                    logical_dst.h = SDL_floorf(lh * s);
                    logical_dst.y = (oh - logical_dst.h) / 2;
                }
            }
            logical_scale.x = lw > 0 ? logical_dst.w / lw : 0;
            logical_scale.y = lh > 0 ? logical_dst.h / lh : 0;
            current_scale = {scale.x * logical_scale.x, scale.y * logical_scale.y};
            logical_offset = {logical_dst.x, logical_dst.y};
        }
        pixel_w = int(logical_dst.w);
        pixel_h = int(logical_dst.h);
        update_pixel_viewport();
        update_pixel_clip();
    }
};

} // namespace gt3r::render::gxm
