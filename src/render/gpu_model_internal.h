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
// GpuModel::MeshInfo::primitive_state of every mesh.
void compute_primitive_states(std::vector<GpuModel::MeshInfo>& meshes);

} // namespace gt3r::render::gpu_model_internal
