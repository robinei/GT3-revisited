#pragma once

// GpuModel's own helpers, shared by its files: gpu_model_prepare.cpp (what needs no GPU) and the device's own (gpu_model.cpp).
// Not for other code.
#include "render/gpu_model.h"

#include <vector>

namespace gt3r::render::gpu_model_internal {

void assemble(const std::vector<scene::Mesh>& meshes, size_t texture_count, bool lines,
              std::vector<scene::Vertex>& vertices, std::vector<u32>& indices, std::vector<GpuModel::MeshInfo>& out);

u8 run_min_alpha(const u32* rgba, size_t count);

u8 texture_min_alpha(const u32* rgba, size_t count);

u8 texture_region_min_alpha(const scene::Texture& t, const float uvr[4], u8 whole);

bool fits_u16(const std::vector<scene::Mesh>& meshes, const std::vector<u32>& indices);

// out[j] = in[j] plus its mesh's vertex offset, over each mesh's index range (`out` may be `in`).
template <class T>
inline void bake_indices(const std::vector<GpuModel::MeshInfo>& meshes, const std::vector<u32>& in, std::vector<T>& out) {
    for (size_t mi = 0; mi < meshes.size(); ++mi) {
        const u32 start = meshes[mi].index_offset;
        const u32 end = mi + 1 < meshes.size() ? meshes[mi + 1].index_offset : u32(in.size());
        const u32 vo = u32(meshes[mi].vertex_offset);
        for (u32 j = start; j < end; ++j) out[j] = T(in[j] + vo);
    }
}
void compute_primitive_tex_min_alphas(std::vector<GpuModel::MeshInfo>& meshes, const std::vector<scene::Texture>& textures);
// With GpuModel::tight_alpha_proof, after compute_primitive_tex_min_alphas, with the model's vertices and indices as assemble left them (each mesh's
// indices its own, from MeshInfo::index_offset; its vertices from vertex_offset): MeshInfo::primitive_tex_min_alpha of
// each scene::kAlphaTest primitive raised to the lowest alpha among the texels its triangles' texture coordinates
// reach, where that is higher. A page shared by a car's parts has holes for a grille or a window frame; the panels
// that read none of them then pass the alpha test everywhere (View3D's alpha_always_passes) and are drawn without it.
// A solid cut-out of which only some triangles reach a hole is split: those that reach none become a primitive of their
// own before the rest (the indices reordered within the primitive's range, the primitives after it one further on).
void tighten_primitive_tex_min_alphas(std::vector<GpuModel::MeshInfo>& meshes, const std::vector<scene::Vertex>& vertices,
                                      std::vector<u32>& indices, const std::vector<scene::Texture>& textures);
// GpuModel::MeshInfo::primitive_state of every mesh.
void compute_primitive_states(std::vector<GpuModel::MeshInfo>& meshes);

} // namespace gt3r::render::gpu_model_internal
