#include "render/view3d.h"

#include <algorithm>

// View3D's code that is the same on every device: the quad over the viewport (made through an Uploader) and the picture
// composited by the 2D renderer. (view3d.cpp: the SDL_GPU passes.)

namespace gt3r::render {

// A quad over the viewport: clip-space corners (an identity transform), texture rows from the
// top (SDL_GPU), v_uv 0..1 across.
bool View3D::ensure_quad() {
    if (quad_vb_ && quad_ib_) return true;
    scene::Vertex v[4] = {};
    const float xy[4][2] = {{-1, 1}, {1, 1}, {-1, -1}, {1, -1}}, uv[4][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
    for (int i = 0; i < 4; ++i) {
        v[i].pos[0] = xy[i][0], v[i].pos[1] = xy[i][1], v[i].pos[2] = 0;
        v[i].normal[2] = 1;
        v[i].uv[0] = uv[i][0], v[i].uv[1] = uv[i][1];
    }
    const u32 idx[6] = {0, 2, 1, 1, 2, 3};
    Uploader up(ctx_.device());
    if (!quad_vb_) quad_vb_ = up.buffer(SDL_GPU_BUFFERUSAGE_VERTEX, v, sizeof(v));
    if (!quad_ib_) quad_ib_ = up.buffer(SDL_GPU_BUFFERUSAGE_INDEX, idx, sizeof(idx));
    up.submit();
    return quad_vb_ && quad_ib_;
}

// The last picture drawn (composed_) over what the 2D renderer already holds.
void View3D::composite(SDL_Renderer* renderer, const SDL_FRect& rect, const DrawOptions& opt) {
    SDL_Texture* shown = composed_.texture;
    // Opaque pictures replace what is behind (texel alpha is reflectivity, not coverage);
    // a transparent clear or a partial composite blends over it.
    bool over = opt.clear[3] < 1.0f || opt.composite_alpha < 1.0f;
    SDL_SetTextureBlendMode(shown, over ? SDL_BLENDMODE_BLEND : SDL_BLENDMODE_NONE);
    if (!over && composed_.color_only) {
        static const SDL_BlendMode kColourOnly =
            SDL_ComposeCustomBlendMode(SDL_BLENDFACTOR_ONE, SDL_BLENDFACTOR_ZERO, SDL_BLENDOPERATION_ADD,
                                       SDL_BLENDFACTOR_ZERO, SDL_BLENDFACTOR_ONE, SDL_BLENDOPERATION_ADD);
        SDL_SetTextureBlendMode(shown, kColourOnly);
    }
    SDL_SetTextureAlphaModFloat(shown, std::clamp(opt.composite_alpha, 0.0f, 1.0f));
    // A transmission picture: its colour as is, and the target's alpha (1 there) times what the
    // picture lets through: 1 - that = the coverage.
    if (opt.transmission) {
        static const SDL_BlendMode kCoverage = SDL_ComposeCustomBlendMode(
            SDL_BLENDFACTOR_ONE, SDL_BLENDFACTOR_ZERO, SDL_BLENDOPERATION_ADD, SDL_BLENDFACTOR_ZERO,
            SDL_BLENDFACTOR_ONE_MINUS_SRC_ALPHA, SDL_BLENDOPERATION_ADD);
        SDL_SetTextureBlendMode(shown, kCoverage);
        SDL_SetTextureAlphaModFloat(shown, 1.0f);
    }
#if SDL_VERSION_ATLEAST(3, 4, 0)
    if (composed_.graded && grade_state_) SDL_SetGPURenderState(renderer, grade_state_);
#endif
    SDL_RenderTexture(renderer, shown, &composed_.src, &rect);
#if SDL_VERSION_ATLEAST(3, 4, 0)
    if (composed_.graded && grade_state_) SDL_SetGPURenderState(renderer, nullptr);
#endif
    SDL_SetTextureAlphaModFloat(shown, 1.0f);
}

} // namespace gt3r::render
