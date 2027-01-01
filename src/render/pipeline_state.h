#pragma once
// What a PipelineKey asks of the GPU, whatever the device: the shaders' variants, the blend, the rasterizer's and the depth
// and stencil tests' state, as SDL_GPU's structures (plain data). GpuContext makes its device's pipelines from it.
#include "render/gpu_context.h"

#include <SDL3/SDL_gpu.h>

namespace gt3r::render {

// model.vert's variants (render/shaders/compile_shaders.py).
enum class VertexStage : u8 { Model, Clipped, Copy, Depth, Fast };
// model.frag's, and the small fragment shaders'.
enum class FragmentStage : u8 {
    Model,
    Plain,
    Opaque,
    FastPlain,
    FastOpaque,
    FastUvr,
    FastUvrOpaque,
    Post,
    EnvRefl,
    Copy,
    Resample,
    Half,
    Fx,
    Filter,
    NoColor,
    AlphaFill,
    AlphaZero
};

struct PipelineState {
    VertexStage vertex = VertexStage::Model;
    FragmentStage fragment = FragmentStage::Model;
    SDL_GPUColorTargetBlendState blend{};
    SDL_GPURasterizerState raster{};
    SDL_GPUDepthStencilState depth_stencil{};
    bool lines = false;             // a line list, not triangles
    bool one_sample = false;        // one sample whatever the view's MSAA
    bool alpha_to_coverage = false; // where there are samples
    bool depth_target = true;
};

// `depth_format`: the depth target's (the depth bias is in its units); `stencil`: the device draws with a stencil.
PipelineState pipeline_state(const PipelineKey& key, SDL_GPUTextureFormat depth_format, bool stencil);

} // namespace gt3r::render
