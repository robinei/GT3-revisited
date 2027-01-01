#include "render/pipeline_state.h"

namespace gt3r::render {

PipelineState pipeline_state(const PipelineKey& key, SDL_GPUTextureFormat depth_format, bool stencil) {
    PipelineState s;
    SDL_GPUColorTargetBlendState& b = s.blend;
    // RGB only unless the key asks for alpha (below): the view is cleared to opaque and stays opaque, otherwise
    // translucent texels (car paint layers, alpha-tested foliage) leak into the composited view and screenshots.
    b.enable_color_write_mask = true;
    b.color_write_mask = SDL_GPU_COLORCOMPONENT_R | SDL_GPU_COLORCOMPONENT_G | SDL_GPU_COLORCOMPONENT_B;
    if (key.coverage) b.color_write_mask |= SDL_GPU_COLORCOMPONENT_A;
    switch (key.blend) {
    case BlendMode::Opaque:
        break;
    case BlendMode::Alpha:
        b.enable_blend = true;
        b.src_color_blendfactor = SDL_GPU_BLENDFACTOR_SRC_ALPHA;
        b.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
        b.color_blend_op = SDL_GPU_BLENDOP_ADD;
        b.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
        b.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
        b.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
        break;
    case BlendMode::Additive:
        b.enable_blend = true;
        b.src_color_blendfactor = SDL_GPU_BLENDFACTOR_SRC_ALPHA;
        b.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
        b.color_blend_op = SDL_GPU_BLENDOP_ADD;
        b.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ZERO;
        b.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
        b.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
        break;
    case BlendMode::MultiplyDest:
        b.enable_blend = true;
        b.src_color_blendfactor = SDL_GPU_BLENDFACTOR_ZERO;
        b.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_SRC_ALPHA;
        b.color_blend_op = SDL_GPU_BLENDOP_ADD;
        b.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ZERO;
        b.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
        b.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
        break;
    case BlendMode::DestAlphaAdd:
        b.enable_blend = true;
        b.src_color_blendfactor = SDL_GPU_BLENDFACTOR_DST_ALPHA;
        b.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
        b.color_blend_op = SDL_GPU_BLENDOP_ADD;
        b.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ZERO;
        b.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
        b.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
        break;
    case BlendMode::DestAlphaLerp:
        b.enable_blend = true;
        b.src_color_blendfactor = SDL_GPU_BLENDFACTOR_DST_ALPHA;
        b.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_DST_ALPHA;
        b.color_blend_op = SDL_GPU_BLENDOP_ADD;
        b.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ZERO;
        b.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
        b.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
        break;
    }
    // Transmission (DrawOptions::transmission): the alpha is multiplied by the blend's own factor
    // on the destination colour, so it ends as what the pixel lets through of what is behind.
    if (key.transmission) {
        if (!b.enable_blend) { // opaque: the colour as is, nothing let through
            b.enable_blend = true;
            b.src_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
            b.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ZERO;
            b.color_blend_op = SDL_GPU_BLENDOP_ADD;
        }
        b.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ZERO;
        b.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
        switch (key.blend) {
        case BlendMode::Opaque: b.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ZERO; break;
        case BlendMode::Alpha: b.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA; break;
        case BlendMode::MultiplyDest: b.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_SRC_ALPHA; break;
        // The additive blends (frame alpha is off in these pictures, so the destination-alpha
        // blends never come here).
        default: b.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE; break;
        }
        b.color_write_mask |= SDL_GPU_COLORCOMPONENT_A;
    }
    // GS-style frame alpha: the source alpha replaces the destination's (the GS never blends
    // the alpha channel), with the colour channels written or masked off.
    if (key.alpha != AlphaWrite::Keep) {
        if (!b.enable_blend) { // opaque: the colour as is
            b.enable_blend = true;
            b.src_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
            b.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ZERO;
            b.color_blend_op = SDL_GPU_BLENDOP_ADD;
        }
        b.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
        b.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ZERO;
        b.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
        b.color_write_mask = key.alpha == AlphaWrite::Only
                                 ? SDL_GPU_COLORCOMPONENT_A
                                 : SDL_GPU_COLORCOMPONENT_R | SDL_GPU_COLORCOMPONENT_G | SDL_GPU_COLORCOMPONENT_B |
                                       SDL_GPU_COLORCOMPONENT_A;
    }
    if (key.cover_alpha) {
        b.enable_blend = true;
        b.src_color_blendfactor = SDL_GPU_BLENDFACTOR_ZERO, b.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
        // Coverage mode: 1 clears alpha to 0, 2 blends As + Ad*(1-As).
        // Transmission mode: 1 resets alpha to 1 (View3D forces o_color.a = 1), 2 multiplies Ad*(1-As).
        b.src_alpha_blendfactor = key.transmission ? (key.cover_alpha == 1 ? SDL_GPU_BLENDFACTOR_ONE : SDL_GPU_BLENDFACTOR_ZERO)
                                                   : (key.cover_alpha == 1 ? SDL_GPU_BLENDFACTOR_ZERO : SDL_GPU_BLENDFACTOR_ONE);
        b.dst_alpha_blendfactor = key.cover_alpha == 1 ? SDL_GPU_BLENDFACTOR_ZERO : SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
        b.color_blend_op = b.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
        b.color_write_mask = SDL_GPU_COLORCOMPONENT_A;
    }
    if (key.offscreen == 3) { // the transmittance: the colour times 1 - the source alpha (from white)
        b.enable_blend = true;
        b.src_color_blendfactor = SDL_GPU_BLENDFACTOR_ZERO;
        b.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
        b.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ZERO, b.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
        b.color_blend_op = b.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
    } else if (key.offscreen == 4) { // the target times the quad's colour
        b.enable_blend = true;
        b.src_color_blendfactor = SDL_GPU_BLENDFACTOR_ZERO;
        b.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_SRC_COLOR;
        b.src_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ZERO, b.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ONE;
        b.color_blend_op = b.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
    }
    if (key.depth_only || key.offscreen == 1) b.color_write_mask = 0; // (the off-screen particles' depth: no colour)
    if (key.spin_mask) { // black where the copies cover, whatever their colour
        b.enable_blend = true;
        b.src_color_blendfactor = b.dst_color_blendfactor = SDL_GPU_BLENDFACTOR_ZERO;
        b.src_alpha_blendfactor = b.dst_alpha_blendfactor = SDL_GPU_BLENDFACTOR_ZERO;
        b.color_blend_op = b.alpha_blend_op = SDL_GPU_BLENDOP_ADD;
        b.color_write_mask = SDL_GPU_COLORCOMPONENT_R | SDL_GPU_COLORCOMPONENT_G | SDL_GPU_COLORCOMPONENT_B;
    }
    if (key.depth_reset) { // the depth alone, whatever is there (GT3's Z resets)
        b.enable_blend = false;
        b.color_write_mask = 0;
    }

    const bool depth_vs = !key.clipped && !key.spin_copy &&
                          (key.depth_reset || key.prepass || key.alpha_fill || key.alpha_zero ||
                           (key.depth_only && key.no_discard));
    const bool fast_vs = !key.clipped && !key.spin_copy && !depth_vs && !key.post && !key.env_refl &&
                         !key.resample && !key.half_samples && !key.fx && !key.gs_filter &&
                         key.plain && key.fast_plain;
    s.vertex = key.clipped     ? VertexStage::Clipped
               : key.spin_copy ? VertexStage::Copy
               : depth_vs      ? VertexStage::Depth
               : fast_vs       ? VertexStage::Fast
                               : VertexStage::Model;
    s.fragment = key.depth_reset || key.prepass || (key.depth_only && key.no_discard) ? FragmentStage::NoColor
                           : key.alpha_fill                                                     ? FragmentStage::AlphaFill
                           : key.alpha_zero                                                     ? FragmentStage::AlphaZero
                           : key.post                                                           ? FragmentStage::Post
                           : key.env_refl                                                       ? FragmentStage::EnvRefl
                           : key.spin_copy                                                      ? FragmentStage::Copy
                           : key.resample                                                       ? FragmentStage::Resample
                           : key.half_samples                                                   ? FragmentStage::Half
                           : key.fx                                                             ? FragmentStage::Fx
                           : key.gs_filter                                                      ? FragmentStage::Filter
                           : key.plain && key.fast_plain && key.fast_uvr && key.no_discard      ? FragmentStage::FastUvrOpaque
                           : key.plain && key.fast_plain && key.fast_uvr                        ? FragmentStage::FastUvr
                           : key.plain && key.fast_plain && key.no_discard                      ? FragmentStage::FastOpaque
                           : key.plain && key.fast_plain                                        ? FragmentStage::FastPlain
                           : key.plain && key.no_discard                                        ? FragmentStage::Opaque
                           : key.plain                                                          ? FragmentStage::Plain
                                                                                                : FragmentStage::Model;
    s.lines = key.lines;
    s.raster.fill_mode = SDL_GPU_FILLMODE_FILL;
    s.raster.cull_mode = key.lines || key.cull == CullMode::None ? SDL_GPU_CULLMODE_NONE
                                      : key.cull == CullMode::Back          ? SDL_GPU_CULLMODE_BACK
                                                                            : SDL_GPU_CULLMODE_FRONT;
    s.raster.front_face = SDL_GPU_FRONTFACE_COUNTER_CLOCKWISE;
    s.raster.enable_depth_clip = true;
    const bool float_depth =
        depth_format == SDL_GPU_TEXTUREFORMAT_D32_FLOAT || depth_format == SDL_GPU_TEXTUREFORMAT_D32_FLOAT_S8_UINT;
    if (key.prepass) {
        // Away from the eye on the reversed depth: the item's own passes compute their depth in
        // other pipelines, which may round it differently.
        s.raster.enable_depth_bias = true;
        s.raster.depth_bias_constant_factor = float_depth ? -16.0f : -2.0f;
    } else if (key.depth_bias) {
        // Towards the eye on the reversed depth. A float buffer's unit is 2^-23 of the face's
        // depth: 64 of them are about 0.5 mm at 60 m, more than the faces' differences and well
        // under GT3's Z step there (~3 mm). The fixed-point fallbacks' unit is absolute and larger.
        s.raster.enable_depth_bias = true;
        s.raster.depth_bias_constant_factor =
            float_depth ? 64.0f
            : depth_format == SDL_GPU_TEXTUREFORMAT_D24_UNORM || depth_format == SDL_GPU_TEXTUREFORMAT_D24_UNORM_S8_UINT ? 2.0f
                                                                                                                  : 1.0f;
        // At a grazing angle, a sixteenth of a pixel's depth change: covers the rounding of two
        // triangulations of one plane. Not more: a whole pixel's worth in a small or low-resolution
        // view is centimetres of road, and the face lifted that far hid the start line painted
        // 1 cm above it (A-4's preview box, issue 429) and faces other models draw over it later.
        s.raster.depth_bias_slope_factor = 1.0f / 16.0f;
    }
    const bool particles = key.offscreen >= 1 && key.offscreen <= 3; // (the off-screen particles' passes: no stencil)
    s.one_sample = key.single || particles || key.offscreen == 5;
    s.alpha_to_coverage = key.alpha_coverage;
    s.depth_stencil.enable_depth_test = !key.single;
    s.depth_stencil.enable_depth_write = (key.depth_write || key.depth_reset) && !key.spin_mask;
    // GT3's depth test, for every pass with or without depth writes: GEQUAL on a reversed depth
    // (render::perspective: 1 near, 0 far), so second passes over the same vertices (decals,
    // reflections) pass on equal depth.
    s.depth_stencil.compare_op =
        key.depth_reset || key.alpha_fill || (key.alpha_zero && key.stencil == 4)
            ? SDL_GPU_COMPAREOP_ALWAYS
            : SDL_GPU_COMPAREOP_GREATER_OR_EQUAL;
    // (The reference: 1, or with cover 2 where the full bit is cleared or untouched and 3 where it is set; stencil 4's 2,
    // 5's 0.)
    if ((key.stencil || key.cover) && stencil && !key.single && !particles) {
        SDL_GPUStencilOpState& so = s.depth_stencil.front_stencil_state;
        so.fail_op = so.depth_fail_op = SDL_GPU_STENCILOP_KEEP;
        so.pass_op = key.stencil >= 4 ? SDL_GPU_STENCILOP_KEEP
                     : key.stencil == 1 && !key.cover ? SDL_GPU_STENCILOP_ZERO : SDL_GPU_STENCILOP_REPLACE;
        so.compare_op = key.stencil == 3 ? SDL_GPU_COMPAREOP_NOT_EQUAL
                        : key.stencil >= 4 ? SDL_GPU_COMPAREOP_EQUAL : SDL_GPU_COMPAREOP_ALWAYS;
        s.depth_stencil.back_stencil_state = so;
        s.depth_stencil.compare_mask = (key.stencil == 4 || key.stencil == 5) ? 2 : 1;
        s.depth_stencil.write_mask = key.stencil >= 4 ? 0 : key.cover ? (key.stencil ? 3 : 2) : 1;
        s.depth_stencil.enable_stencil_test = true;
    }
    s.depth_target = !key.single;
    return s;
}

} // namespace gt3r::render
