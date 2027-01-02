#pragma once

// PlayStation Vita: SDL_Renderer's 2D drawing on the engine's own GXM device (docs: GT4's docs/VITA.md, stage 3).
//
// The game draws its 2D with SDL_Renderer calls; on the Vita those calls are routed here at link time
// (platform/vita_sdl_render.cpp), so the menus, movies and HUD are drawn by the renderer that owns GXM and the display,
// and the 3D can share it. What it keeps of SDL's behaviour:
//   - each target (the window, every target texture) has its own view: logical presentation, scale and clip
//     (render_view.h, tested against SDL's own);
//   - SDL's blend modes, custom ones included, as fragment programs patched per mode;
//   - RenderTexture's colour and alpha modulation; RenderGeometry's per-vertex colours only;
//   - the clip rectangle, applied exactly on the CPU as vertices are written (no stencil, no state change).
// Vertices go into the frame's ring, batched while the texture, blend and sampler stay the same. A texture the GPU may
// still be reading is given new memory when it is updated, and freed only once the GPU is done with it.
// Compiles to nothing elsewhere.

#if defined(__vita__)

#include "render/gxm/gxm_device.h"
#include "render/gxm/render_view.h"

#include <SDL3/SDL.h>

#include <cstdint>
#include <vector>

namespace gt3r::render::gxm {

// An SDL_Texture of this renderer. Starts with SDL_Texture's public fields, which callers read (format, w, h).
struct Texture2D {
    SDL_Texture pub{};
    SDL_TextureAccess access = SDL_TEXTUREACCESS_STATIC;
    bool yuv = false;
    // An RGBA texture not yet written: it reads as zeros, and is cleared only if it is drawn or partly updated first (a
    // picture made and updated whole at once, the menus' way, is written once, not cleared and then written).
    bool blank = false;
    Pool* pool = nullptr;
    uint8_t* data = nullptr;
    size_t bytes = 0;
    unsigned stride = 0;   // bytes a row (the luma plane's for YUV)
    float u_scale = 1.0f;  // the image's width over the texture's (YUV textures are as wide as their aligned rows)
    SceGxmTexture gxm{};
    Surface surface{};     // target textures
    RenderView view;       // target textures
    SDL_BlendMode blend = SDL_BLENDMODE_NONE;
    SDL_ScaleMode scale = SDL_SCALEMODE_LINEAR;
    SDL_FColor color{1, 1, 1, 1};
    uint64_t last_frame = UINT64_MAX; // the last frame that drew with it
    SDL_PropertiesID props = 0;
    bool live = false;
};

class Renderer2D {
public:
    bool create(SDL_Window* window);
    void destroy();
    bool ready() const { return device_.ready(); }
    Device& device() { return device_; }
    SDL_Window* window() const { return window_; }
    SDL_PropertiesID properties() const { return props_; }

    // Whether `t` is one of this renderer's textures (its textures come from one array).
    bool owns(const SDL_Texture* t) const {
        const auto* p = reinterpret_cast<const Texture2D*>(t);
        return p >= textures_.data() && p < textures_.data() + textures_.size();
    }
    static Texture2D* cast(SDL_Texture* t) { return reinterpret_cast<Texture2D*>(t); }

    Texture2D* create_texture(SDL_PixelFormat format, SDL_TextureAccess access, int w, int h);
    void destroy_texture(Texture2D* t);
    // A texture over `gxm` (w x h, RGBA8), whose memory is another's (the 3D renderer's targets: GpuContext's wrap_texture).
    Texture2D* wrap(const SceGxmTexture& gxm, int w, int h);
    // Sends what is batched and ends the scene, for a 3D scene on another surface (its frame begun if it was not).
    void end_scene();
    // Begins the frame when none is begun (no scene): before anything takes frame memory (Device::frame_alloc), which a
    // scene recorded on another thread does before any scene begins (render/gxm/recorder.h).
    void begin_frame();
    // In the scene the 3D renderer began: every pixel (in its region clip) set to `c`, nothing else tested or written.
    void fill_scene(const SDL_FColor& c);
    bool update_texture(Texture2D* t, const SDL_Rect* rect, const void* pixels, int pitch);
    bool update_yuv(Texture2D* t, const SDL_Rect* rect, const uint8_t* y, int y_pitch, const uint8_t* u, int u_pitch, const uint8_t* v,
                    int v_pitch);

    // The target and its view.
    void set_target(Texture2D* t);
    Texture2D* target() const { return target_; }
    RenderView& view() { return target_ ? target_->view : window_view_; }
    const RenderView& window_view() const { return window_view_; }

    SDL_FColor draw_color{0, 0, 0, 1};
    SDL_BlendMode draw_blend = SDL_BLENDMODE_NONE;
    SDL_TextureAddressMode address_u = SDL_TEXTURE_ADDRESS_AUTO, address_v = SDL_TEXTURE_ADDRESS_AUTO;
    int vsync = 1;

    void clear();
    void fill_rects(const SDL_FRect* rects, int count);
    void rect_outline(const SDL_FRect& r);
    void lines(const SDL_FPoint* points, int count);
    void texture(Texture2D* t, const SDL_FRect* src, const SDL_FRect* dst, double angle, const SDL_FPoint* center, SDL_FlipMode flip);
    void geometry(Texture2D* t, const SDL_Vertex* vertices, int vertex_count, const int* indices, int index_count);
    SDL_Surface* read_pixels(const SDL_Rect* rect);
    void flush();
    void present();
    // The 3D renderer's draws in the display's scene, between the 2D's (render/gxm/gpu3d.cpp: begin_display_scene).
    bool begin_3d();
    void end_3d();

private:
    // One vertex, as both 2D vertex programs read it: clip-space position, texture coordinates, RGBA8 colour.
    struct Vertex {
        float x, y, u, v;
        uint32_t rgba;
    };
    // A vertex before the view and clip: target pixels, texture coordinates, colour.
    struct Point {
        float x, y, u, v, r, g, b, a;
    };
    enum Kind : uint8_t { kFill, kSprite };
    struct State {
        Kind kind = kFill;
        SDL_BlendMode blend = SDL_BLENDMODE_NONE;
        Texture2D* texture = nullptr;
        bool linear = true, wrap_u = false, wrap_v = false;
        bool operator==(const State&) const = default;
    };
    struct FragmentProgram {
        Kind kind;
        SDL_BlendMode blend;
        SceGxmFragmentProgram* program;
    };

    Device device_;
    SDL_Window* window_ = nullptr;
    SDL_PropertiesID props_ = 0;
    RenderView window_view_;
    Texture2D* target_ = nullptr;
    std::vector<Texture2D> textures_; // fixed size: SDL_Texture pointers into it stay valid
    std::vector<Texture2D*> free_;

    SceGxmShaderPatcherId sprite_v_ = nullptr, fill_v_ = nullptr, texture_f_ = nullptr, color_f_ = nullptr;
    SceGxmVertexProgram* sprite_vp_ = nullptr, *fill_vp_ = nullptr;
    std::vector<FragmentProgram> fragment_programs_;

    // The batch being written: its state, and its vertices and indices in the frame's ring.
    State state_{}, bound_{};
    bool state_set_ = false; // the GPU state is bound_'s for this scene
    bool whole_ = false;     // emit to the whole target, ignoring the view's clip (clears)
    // A clear of the display's buffer, drawn first in the next scene on it (ensure_scene) or before the buffer is presented or
    // read: a frame's clear does not take a scene of its own before the 3D's scenes on other surfaces.
    bool pending_clear_ = false;
    SDL_FColor clear_color_{};
    void emit_clear(const SDL_FColor& c);
    void emit_pending_clear();
    Vertex* vertices_ = nullptr;
    uint16_t* indices_ = nullptr;
    unsigned vertex_cap_ = 0, index_cap_ = 0, vertex_start_ = 0, vertex_end_ = 0, index_start_ = 0, index_end_ = 0;
    std::vector<Point> clip_in_, clip_out_, geometry_points_, piece_points_;
    std::vector<uint16_t> geometry_indices_, piece_indices_;
    std::vector<uint8_t> triangle_where_; // (emit_triangles: each triangle against the clip)
    unsigned max_scenes_ = 0;

    SceGxmFragmentProgram* fragment_program(Kind kind, SDL_BlendMode blend);
    void begin_draw(const State& s, unsigned vertices, unsigned indices);
    void ensure_scene();
    void scene_state(const Surface* want);
    void bind(const State& s);
    void emit_triangles(const State& s, const Point* points, unsigned point_count, const uint16_t* indices, unsigned index_count);
    void emit_quad(const State& s, const Point quad[4]);
    void emit_clipped_triangle(const Point& a, const Point& b, const Point& c, const SDL_FRect& clip);
    void append(const Point* points, unsigned count, const uint16_t* indices, unsigned index_count);
    bool storage(Texture2D* t, bool keep_contents);
    static void clear_blank(Texture2D* t);
    void prepare_update(Texture2D* t, bool whole);
    State texture_state(Texture2D* t, bool wrap_u, bool wrap_v, SDL_BlendMode blend) const;
    Point to_point(float x, float y, float u, float v, const SDL_FColor& c) const;
};

// The renderer SDL_CreateRenderer(window, "vita gxm") made (platform/vita_sdl_render.cpp); null for another.
Renderer2D* renderer2d_of(SDL_Renderer* r);

} // namespace gt3r::render::gxm

#endif
