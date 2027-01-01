// PlayStation Vita: the SDL_Renderer calls the game makes, routed at link time (--wrap, cmake/Vita.cmake) to the engine's
// GXM renderer (render/gxm/renderer2d.h), so the game's 2D code is the desktop's, unchanged. SDL_CreateRenderer makes the
// GXM renderer; every call with it or one of its textures is drawn there, and calls with any other renderer (the
// software renderers the game makes for pictures in memory) go on to SDL's own.

#if defined(__vita__)

#include "base/log.h"
#include "render/gxm/debug_font.h"
#include "render/gxm/renderer2d.h"

#include <SDL3/SDL.h>

#include <cstring>
#include <vector>

using gt3r::render::gxm::Renderer2D;
using gt3r::render::gxm::RenderView;
using gt3r::render::gxm::Texture2D;

namespace {

Renderer2D* g_renderer = nullptr;
Texture2D* g_debug_font = nullptr; // SDL_RenderDebugText's glyphs, made at its first use

bool mine(const SDL_Renderer* r) { return g_renderer && r == reinterpret_cast<const SDL_Renderer*>(g_renderer); }
bool mine(const SDL_Texture* t) { return g_renderer && t && g_renderer->owns(t); }
Texture2D* tex(SDL_Texture* t) { return Renderer2D::cast(t); }
SDL_FColor u8_color(Uint8 r, Uint8 g, Uint8 b, Uint8 a) { return {r / 255.0f, g / 255.0f, b / 255.0f, a / 255.0f}; }
Uint8 to_u8(float f) { return Uint8(SDL_clamp(f, 0.0f, 1.0f) * 255.0f + 0.5f); }

// The window's mapping (SDL_render.c: SDL_RenderCoordinatesFromWindow, SDL_RenderVectorFromWindow): the Vita's window is
// its screen, so window coordinates are pixels.
void from_window(const RenderView& v, float wx, float wy, float* x, float* y) {
    float rx = wx, ry = wy;
    if (v.logical_mode != SDL_LOGICAL_PRESENTATION_DISABLED) {
        rx = ((rx - v.logical_dst.x) * v.logical_src.w) / v.logical_dst.w;
        ry = ((ry - v.logical_dst.y) * v.logical_src.h) / v.logical_dst.h;
    }
    if (x) *x = rx / v.scale.x;
    if (y) *y = ry / v.scale.y;
}

void vector_from_window(const RenderView& v, float wx, float wy, float* x, float* y) {
    float rx = wx, ry = wy;
    if (v.logical_mode != SDL_LOGICAL_PRESENTATION_DISABLED) {
        rx = rx * v.logical_src.w / v.logical_dst.w;
        ry = ry * v.logical_src.h / v.logical_dst.h;
    }
    if (x) *x = rx / v.scale.x;
    if (y) *y = ry / v.scale.y;
}

} // namespace

namespace gt3r::render::gxm {
Renderer2D* renderer2d_of(SDL_Renderer* r) { return mine(r) ? g_renderer : nullptr; }
} // namespace gt3r::render::gxm

// clang-format off
#define REAL(ret, name, ...) extern "C" ret __real_##name(__VA_ARGS__); extern "C" ret __wrap_##name(__VA_ARGS__)
// clang-format on

// ---------------------------------------------------------------------------------------------------------------------
// The renderer

REAL(SDL_Renderer*, SDL_CreateRenderer, SDL_Window* window, const char* name) {
    if (name && std::strcmp(name, "vita gxm") != 0) return __real_SDL_CreateRenderer(window, name);
    if (g_renderer) {
        SDL_SetError("gxm 2D: one renderer at a time");
        return nullptr;
    }
    auto* r = new Renderer2D;
    if (!r->create(window)) {
        delete r;
        SDL_SetError("gxm 2D: no GXM device");
        return nullptr;
    }
    g_renderer = r;
    return reinterpret_cast<SDL_Renderer*>(r);
}

REAL(void, SDL_DestroyRenderer, SDL_Renderer* r) {
    if (!mine(r)) return __real_SDL_DestroyRenderer(r);
    g_debug_font = nullptr; // (with the renderer's textures)
    g_renderer->destroy();
    delete g_renderer;
    g_renderer = nullptr;
}

REAL(SDL_Window*, SDL_GetRenderWindow, SDL_Renderer* r) { return mine(r) ? g_renderer->window() : __real_SDL_GetRenderWindow(r); }
REAL(const char*, SDL_GetRendererName, SDL_Renderer* r) { return mine(r) ? "vita gxm" : __real_SDL_GetRendererName(r); }
REAL(SDL_PropertiesID, SDL_GetRendererProperties, SDL_Renderer* r) {
    return mine(r) ? g_renderer->properties() : __real_SDL_GetRendererProperties(r);
}

REAL(bool, SDL_GetRenderOutputSize, SDL_Renderer* r, int* w, int* h) {
    if (!mine(r)) return __real_SDL_GetRenderOutputSize(r, w, h);
    const RenderView& v = g_renderer->window_view();
    if (w) *w = v.target_w;
    if (h) *h = v.target_h;
    return true;
}

REAL(bool, SDL_GetCurrentRenderOutputSize, SDL_Renderer* r, int* w, int* h) {
    if (!mine(r)) return __real_SDL_GetCurrentRenderOutputSize(r, w, h);
    const RenderView& v = g_renderer->view();
    if (w) *w = v.target_w;
    if (h) *h = v.target_h;
    return true;
}

REAL(bool, SDL_SetRenderVSync, SDL_Renderer* r, int vsync) {
    if (!mine(r)) return __real_SDL_SetRenderVSync(r, vsync);
    g_renderer->vsync = vsync; // (the display queue always waits for vsync)
    SDL_SetNumberProperty(g_renderer->properties(), SDL_PROP_RENDERER_VSYNC_NUMBER, vsync);
    return true;
}

REAL(bool, SDL_GetRenderVSync, SDL_Renderer* r, int* vsync) {
    if (!mine(r)) return __real_SDL_GetRenderVSync(r, vsync);
    if (vsync) *vsync = g_renderer->vsync;
    return true;
}

REAL(bool, SDL_FlushRenderer, SDL_Renderer* r) {
    if (!mine(r)) return __real_SDL_FlushRenderer(r);
    g_renderer->flush();
    return true;
}

REAL(bool, SDL_RenderPresent, SDL_Renderer* r) {
    if (!mine(r)) return __real_SDL_RenderPresent(r);
    g_renderer->present();
    return true;
}

REAL(SDL_Surface*, SDL_RenderReadPixels, SDL_Renderer* r, const SDL_Rect* rect) {
    return mine(r) ? g_renderer->read_pixels(rect) : __real_SDL_RenderReadPixels(r, rect);
}

// ---------------------------------------------------------------------------------------------------------------------
// State

REAL(bool, SDL_SetRenderTarget, SDL_Renderer* r, SDL_Texture* t) {
    if (!mine(r)) return __real_SDL_SetRenderTarget(r, t);
    if (t && (!mine(t) || tex(t)->access != SDL_TEXTUREACCESS_TARGET)) return SDL_SetError("gxm 2D: not a target texture of this renderer");
    g_renderer->set_target(t ? tex(t) : nullptr);
    return true;
}

REAL(SDL_Texture*, SDL_GetRenderTarget, SDL_Renderer* r) {
    if (!mine(r)) return __real_SDL_GetRenderTarget(r);
    return g_renderer->target() ? &g_renderer->target()->pub : nullptr;
}

REAL(bool, SDL_SetRenderLogicalPresentation, SDL_Renderer* r, int w, int h, SDL_RendererLogicalPresentation mode) {
    if (!mine(r)) return __real_SDL_SetRenderLogicalPresentation(r, w, h, mode);
    g_renderer->flush();
    g_renderer->view().set_logical(w, h, mode);
    return true;
}

REAL(bool, SDL_GetRenderLogicalPresentation, SDL_Renderer* r, int* w, int* h, SDL_RendererLogicalPresentation* mode) {
    if (!mine(r)) return __real_SDL_GetRenderLogicalPresentation(r, w, h, mode);
    const RenderView& v = g_renderer->view();
    if (w) *w = v.logical_w;
    if (h) *h = v.logical_h;
    if (mode) *mode = v.logical_mode;
    return true;
}

REAL(bool, SDL_GetRenderLogicalPresentationRect, SDL_Renderer* r, SDL_FRect* rect) {
    if (!mine(r)) return __real_SDL_GetRenderLogicalPresentationRect(r, rect);
    if (rect) *rect = g_renderer->view().logical_dst;
    return true;
}

REAL(bool, SDL_GetRenderViewport, SDL_Renderer* r, SDL_Rect* rect) {
    if (!mine(r)) return __real_SDL_GetRenderViewport(r, rect);
    if (rect) *rect = g_renderer->view().viewport();
    return true;
}

REAL(bool, SDL_SetRenderClipRect, SDL_Renderer* r, const SDL_Rect* rect) {
    if (!mine(r)) return __real_SDL_SetRenderClipRect(r, rect);
    g_renderer->view().set_clip(rect); // (applied as vertices are written: no flush needed)
    return true;
}

REAL(bool, SDL_GetRenderClipRect, SDL_Renderer* r, SDL_Rect* rect) {
    if (!mine(r)) return __real_SDL_GetRenderClipRect(r, rect);
    const RenderView& v = g_renderer->view();
    if (rect) *rect = v.clipping ? v.clip_rect : SDL_Rect{};
    return true;
}

REAL(bool, SDL_RenderClipEnabled, SDL_Renderer* r) { return mine(r) ? g_renderer->view().clipping : __real_SDL_RenderClipEnabled(r); }

REAL(bool, SDL_SetRenderScale, SDL_Renderer* r, float x, float y) {
    if (!mine(r)) return __real_SDL_SetRenderScale(r, x, y);
    g_renderer->view().set_scale(x, y);
    return true;
}

REAL(bool, SDL_GetRenderScale, SDL_Renderer* r, float* x, float* y) {
    if (!mine(r)) return __real_SDL_GetRenderScale(r, x, y);
    const RenderView& v = g_renderer->view();
    if (x) *x = v.scale.x;
    if (y) *y = v.scale.y;
    return true;
}

REAL(bool, SDL_SetRenderDrawColor, SDL_Renderer* r, Uint8 cr, Uint8 cg, Uint8 cb, Uint8 ca) {
    if (!mine(r)) return __real_SDL_SetRenderDrawColor(r, cr, cg, cb, ca);
    g_renderer->draw_color = u8_color(cr, cg, cb, ca);
    return true;
}

REAL(bool, SDL_SetRenderDrawColorFloat, SDL_Renderer* r, float cr, float cg, float cb, float ca) {
    if (!mine(r)) return __real_SDL_SetRenderDrawColorFloat(r, cr, cg, cb, ca);
    g_renderer->draw_color = {cr, cg, cb, ca};
    return true;
}

REAL(bool, SDL_GetRenderDrawColor, SDL_Renderer* r, Uint8* cr, Uint8* cg, Uint8* cb, Uint8* ca) {
    if (!mine(r)) return __real_SDL_GetRenderDrawColor(r, cr, cg, cb, ca);
    const SDL_FColor& c = g_renderer->draw_color;
    if (cr) *cr = to_u8(c.r);
    if (cg) *cg = to_u8(c.g);
    if (cb) *cb = to_u8(c.b);
    if (ca) *ca = to_u8(c.a);
    return true;
}

REAL(bool, SDL_GetRenderDrawColorFloat, SDL_Renderer* r, float* cr, float* cg, float* cb, float* ca) {
    if (!mine(r)) return __real_SDL_GetRenderDrawColorFloat(r, cr, cg, cb, ca);
    const SDL_FColor& c = g_renderer->draw_color;
    if (cr) *cr = c.r;
    if (cg) *cg = c.g;
    if (cb) *cb = c.b;
    if (ca) *ca = c.a;
    return true;
}

REAL(bool, SDL_SetRenderDrawBlendMode, SDL_Renderer* r, SDL_BlendMode mode) {
    if (!mine(r)) return __real_SDL_SetRenderDrawBlendMode(r, mode);
    g_renderer->draw_blend = mode;
    return true;
}

REAL(bool, SDL_GetRenderDrawBlendMode, SDL_Renderer* r, SDL_BlendMode* mode) {
    if (!mine(r)) return __real_SDL_GetRenderDrawBlendMode(r, mode);
    if (mode) *mode = g_renderer->draw_blend;
    return true;
}

REAL(bool, SDL_SetRenderTextureAddressMode, SDL_Renderer* r, SDL_TextureAddressMode u, SDL_TextureAddressMode v) {
    if (!mine(r)) return __real_SDL_SetRenderTextureAddressMode(r, u, v);
    g_renderer->address_u = u, g_renderer->address_v = v;
    return true;
}

REAL(bool, SDL_RenderCoordinatesFromWindow, SDL_Renderer* r, float wx, float wy, float* x, float* y) {
    if (!mine(r)) return __real_SDL_RenderCoordinatesFromWindow(r, wx, wy, x, y);
    from_window(g_renderer->window_view(), wx, wy, x, y);
    return true;
}

REAL(bool, SDL_RenderCoordinatesToWindow, SDL_Renderer* r, float x, float y, float* wx, float* wy) {
    if (!mine(r)) return __real_SDL_RenderCoordinatesToWindow(r, x, y, wx, wy);
    const RenderView& v = g_renderer->window_view();
    x *= v.scale.x, y *= v.scale.y;
    if (v.logical_mode != SDL_LOGICAL_PRESENTATION_DISABLED) {
        x = v.logical_dst.x + x * v.logical_dst.w / v.logical_src.w;
        y = v.logical_dst.y + y * v.logical_dst.h / v.logical_src.h;
    }
    if (wx) *wx = x;
    if (wy) *wy = y;
    return true;
}

REAL(bool, SDL_ConvertEventToRenderCoordinates, SDL_Renderer* r, SDL_Event* e) {
    if (!mine(r)) return __real_SDL_ConvertEventToRenderCoordinates(r, e);
    const RenderView& v = g_renderer->window_view();
    switch (e->type) {
    case SDL_EVENT_MOUSE_MOTION:
        from_window(v, e->motion.x, e->motion.y, &e->motion.x, &e->motion.y);
        vector_from_window(v, e->motion.xrel, e->motion.yrel, &e->motion.xrel, &e->motion.yrel);
        break;
    case SDL_EVENT_MOUSE_BUTTON_DOWN:
    case SDL_EVENT_MOUSE_BUTTON_UP: from_window(v, e->button.x, e->button.y, &e->button.x, &e->button.y); break;
    case SDL_EVENT_MOUSE_WHEEL: from_window(v, e->wheel.mouse_x, e->wheel.mouse_y, &e->wheel.mouse_x, &e->wheel.mouse_y); break;
    case SDL_EVENT_FINGER_DOWN:
    case SDL_EVENT_FINGER_UP:
    case SDL_EVENT_FINGER_CANCELED:
    case SDL_EVENT_FINGER_MOTION: {
        const float w = float(v.target_w), h = float(v.target_h);
        from_window(v, e->tfinger.x * w, e->tfinger.y * h, &e->tfinger.x, &e->tfinger.y);
        vector_from_window(v, e->tfinger.dx * w, e->tfinger.dy * h, &e->tfinger.dx, &e->tfinger.dy);
        break;
    }
    default: break;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Drawing

REAL(bool, SDL_RenderClear, SDL_Renderer* r) {
    if (!mine(r)) return __real_SDL_RenderClear(r);
    g_renderer->clear();
    return true;
}

REAL(bool, SDL_RenderFillRect, SDL_Renderer* r, const SDL_FRect* rect) {
    if (!mine(r)) return __real_SDL_RenderFillRect(r, rect);
    g_renderer->fill_rects(rect, 1);
    return true;
}

REAL(bool, SDL_RenderFillRects, SDL_Renderer* r, const SDL_FRect* rects, int count) {
    if (!mine(r)) return __real_SDL_RenderFillRects(r, rects, count);
    if (rects && count > 0) g_renderer->fill_rects(rects, count);
    return true;
}

REAL(bool, SDL_RenderRect, SDL_Renderer* r, const SDL_FRect* rect) {
    if (!mine(r)) return __real_SDL_RenderRect(r, rect);
    SDL_FRect whole;
    if (!rect) {
        const SDL_Rect vp = g_renderer->view().viewport();
        whole = {0, 0, float(vp.w), float(vp.h)};
        rect = &whole;
    }
    g_renderer->rect_outline(*rect);
    return true;
}

REAL(bool, SDL_RenderLine, SDL_Renderer* r, float x1, float y1, float x2, float y2) {
    if (!mine(r)) return __real_SDL_RenderLine(r, x1, y1, x2, y2);
    const SDL_FPoint p[2] = {{x1, y1}, {x2, y2}};
    g_renderer->lines(p, 2);
    return true;
}

REAL(bool, SDL_RenderLines, SDL_Renderer* r, const SDL_FPoint* points, int count) {
    if (!mine(r)) return __real_SDL_RenderLines(r, points, count);
    if (points && count > 1) g_renderer->lines(points, count);
    return true;
}

REAL(bool, SDL_RenderTexture, SDL_Renderer* r, SDL_Texture* t, const SDL_FRect* src, const SDL_FRect* dst) {
    if (!mine(r)) return __real_SDL_RenderTexture(r, t, src, dst);
    if (!mine(t)) return SDL_SetError("gxm 2D: not a texture of this renderer");
    g_renderer->texture(tex(t), src, dst, 0.0, nullptr, SDL_FLIP_NONE);
    return true;
}

REAL(bool, SDL_RenderTextureRotated, SDL_Renderer* r, SDL_Texture* t, const SDL_FRect* src, const SDL_FRect* dst, double angle,
     const SDL_FPoint* center, SDL_FlipMode flip) {
    if (!mine(r)) return __real_SDL_RenderTextureRotated(r, t, src, dst, angle, center, flip);
    if (!mine(t)) return SDL_SetError("gxm 2D: not a texture of this renderer");
    g_renderer->texture(tex(t), src, dst, angle, center, flip);
    return true;
}

REAL(bool, SDL_RenderGeometry, SDL_Renderer* r, SDL_Texture* t, const SDL_Vertex* vertices, int vertex_count, const int* indices,
     int index_count) {
    if (!mine(r)) return __real_SDL_RenderGeometry(r, t, vertices, vertex_count, indices, index_count);
    if (t && !mine(t)) return SDL_SetError("gxm 2D: not a texture of this renderer");
    if (!vertices) return SDL_InvalidParamError("vertices");
    g_renderer->geometry(t ? tex(t) : nullptr, vertices, vertex_count, indices, index_count);
    return true;
}

// SDL's debug text: its 8x8 font in an atlas laid out as SDL's (14 glyphs a row, each with a pixel of space around it),
// in the draw colour, a glyph every 8 units (SDL_render.c: SDL_RenderDebugText, DrawDebugCharacter).
REAL(bool, SDL_RenderDebugText, SDL_Renderer* r, float x, float y, const char* s) {
    if (!mine(r)) return __real_SDL_RenderDebugText(r, x, y, s);
    constexpr int kPerRow = 14, kCell = 10, kGlyphs = 190;
    if (!g_debug_font) {
        constexpr int w = kPerRow * kCell, h = (kGlyphs / kPerRow + 1) * kCell;
        std::vector<Uint32> px(size_t(w) * h, 0);
        for (int g = 0; g < kGlyphs; ++g)
            for (int iy = 0; iy < 8; ++iy)
                for (int ix = 0; ix < 8; ++ix)
                    if (gt3r::render::gxm::kDebugFont[g * 8 + iy] & (1 << ix))
                        px[size_t((g / kPerRow) * kCell + 1 + iy) * w + size_t((g % kPerRow) * kCell + 1 + ix)] = 0xFFFFFFFFu;
        g_debug_font = g_renderer->create_texture(SDL_PIXELFORMAT_RGBA32, SDL_TEXTUREACCESS_STATIC, w, h);
        if (!g_debug_font) return false;
        g_renderer->update_texture(g_debug_font, nullptr, px.data(), w * 4);
        g_debug_font->scale = SDL_SCALEMODE_NEAREST;
        g_debug_font->blend = SDL_BLENDMODE_BLEND;
    }
    g_debug_font->color = g_renderer->draw_color;
    float cx = x;
    for (Uint32 c; (c = SDL_StepUTF8(&s, nullptr)) != 0; cx += 8) {
        if (c <= 32 || (c >= 127 && c <= 160)) continue;
        const Uint32 g = c > 255 ? kGlyphs - 1 : c < 127 ? c - 33 : c - 67;
        const SDL_FRect src{float((g % kPerRow) * kCell + 1), float((g / kPerRow) * kCell + 1), 8, 8};
        const SDL_FRect dst{cx, y, 8, 8};
        g_renderer->texture(g_debug_font, &src, &dst, 0.0, nullptr, SDL_FLIP_NONE);
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Textures

REAL(SDL_Texture*, SDL_CreateTexture, SDL_Renderer* r, SDL_PixelFormat format, SDL_TextureAccess access, int w, int h) {
    if (!mine(r)) return __real_SDL_CreateTexture(r, format, access, w, h);
    Texture2D* t = g_renderer->create_texture(format, access, w, h);
    return t ? &t->pub : nullptr;
}

REAL(SDL_Texture*, SDL_CreateTextureWithProperties, SDL_Renderer* r, SDL_PropertiesID props) {
    if (!mine(r)) return __real_SDL_CreateTextureWithProperties(r, props);
    const auto format = SDL_PixelFormat(SDL_GetNumberProperty(props, SDL_PROP_TEXTURE_CREATE_FORMAT_NUMBER, SDL_PIXELFORMAT_RGBA32));
    const auto access = SDL_TextureAccess(SDL_GetNumberProperty(props, SDL_PROP_TEXTURE_CREATE_ACCESS_NUMBER, SDL_TEXTUREACCESS_STATIC));
    const int w = int(SDL_GetNumberProperty(props, SDL_PROP_TEXTURE_CREATE_WIDTH_NUMBER, 0));
    const int h = int(SDL_GetNumberProperty(props, SDL_PROP_TEXTURE_CREATE_HEIGHT_NUMBER, 0));
    Texture2D* t = g_renderer->create_texture(format, access, w, h);
    return t ? &t->pub : nullptr;
}

REAL(void, SDL_DestroyTexture, SDL_Texture* t) {
    if (!mine(t)) return __real_SDL_DestroyTexture(t);
    g_renderer->destroy_texture(tex(t));
}

REAL(bool, SDL_UpdateTexture, SDL_Texture* t, const SDL_Rect* rect, const void* pixels, int pitch) {
    if (!mine(t)) return __real_SDL_UpdateTexture(t, rect, pixels, pitch);
    if (!pixels) return SDL_InvalidParamError("pixels");
    return g_renderer->update_texture(tex(t), rect, pixels, pitch);
}

REAL(bool, SDL_UpdateYUVTexture, SDL_Texture* t, const SDL_Rect* rect, const Uint8* y, int y_pitch, const Uint8* u, int u_pitch,
     const Uint8* v, int v_pitch) {
    if (!mine(t)) return __real_SDL_UpdateYUVTexture(t, rect, y, y_pitch, u, u_pitch, v, v_pitch);
    if (!y || !u || !v) return SDL_InvalidParamError("planes");
    return g_renderer->update_yuv(tex(t), rect, y, y_pitch, u, u_pitch, v, v_pitch);
}

REAL(bool, SDL_GetTextureSize, SDL_Texture* t, float* w, float* h) {
    if (!mine(t)) return __real_SDL_GetTextureSize(t, w, h);
    if (w) *w = float(t->w);
    if (h) *h = float(t->h);
    return true;
}

REAL(SDL_PropertiesID, SDL_GetTextureProperties, SDL_Texture* t) {
    if (!mine(t)) return __real_SDL_GetTextureProperties(t);
    Texture2D* p = tex(t);
    if (!p->props) p->props = SDL_CreateProperties();
    return p->props;
}

REAL(bool, SDL_SetTextureBlendMode, SDL_Texture* t, SDL_BlendMode mode) {
    if (!mine(t)) return __real_SDL_SetTextureBlendMode(t, mode);
    tex(t)->blend = mode;
    return true;
}

REAL(bool, SDL_GetTextureBlendMode, SDL_Texture* t, SDL_BlendMode* mode) {
    if (!mine(t)) return __real_SDL_GetTextureBlendMode(t, mode);
    if (mode) *mode = tex(t)->blend;
    return true;
}

REAL(bool, SDL_SetTextureScaleMode, SDL_Texture* t, SDL_ScaleMode mode) {
    if (!mine(t)) return __real_SDL_SetTextureScaleMode(t, mode);
    tex(t)->scale = mode;
    return true;
}

REAL(bool, SDL_GetTextureScaleMode, SDL_Texture* t, SDL_ScaleMode* mode) {
    if (!mine(t)) return __real_SDL_GetTextureScaleMode(t, mode);
    if (mode) *mode = tex(t)->scale;
    return true;
}

REAL(bool, SDL_SetTextureColorMod, SDL_Texture* t, Uint8 r, Uint8 g, Uint8 b) {
    if (!mine(t)) return __real_SDL_SetTextureColorMod(t, r, g, b);
    SDL_FColor& c = tex(t)->color;
    c.r = r / 255.0f, c.g = g / 255.0f, c.b = b / 255.0f;
    return true;
}

REAL(bool, SDL_SetTextureColorModFloat, SDL_Texture* t, float r, float g, float b) {
    if (!mine(t)) return __real_SDL_SetTextureColorModFloat(t, r, g, b);
    SDL_FColor& c = tex(t)->color;
    c.r = r, c.g = g, c.b = b;
    return true;
}

REAL(bool, SDL_SetTextureAlphaMod, SDL_Texture* t, Uint8 a) {
    if (!mine(t)) return __real_SDL_SetTextureAlphaMod(t, a);
    tex(t)->color.a = a / 255.0f;
    return true;
}

REAL(bool, SDL_SetTextureAlphaModFloat, SDL_Texture* t, float a) {
    if (!mine(t)) return __real_SDL_SetTextureAlphaModFloat(t, a);
    tex(t)->color.a = a;
    return true;
}

REAL(bool, SDL_GetTextureAlphaModFloat, SDL_Texture* t, float* a) {
    if (!mine(t)) return __real_SDL_GetTextureAlphaModFloat(t, a);
    if (a) *a = tex(t)->color.a;
    return true;
}

#endif
