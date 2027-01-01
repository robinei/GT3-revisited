#include "render/gpu_model.h"
#include "render/gpu_model_internal.h"

#include "base/log.h"
#include "base/texel_hash.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

// What GpuModel does without the GPU: the meshes' draw ranges, the textures' least alphas, the texels prepared on a worker,
// the updates compared with the last. (gpu_model.cpp: its buffers and textures on the device.)

namespace gt3r::render {

namespace gpu_model_internal {

// Meshes -> one vertex and one index list, per-mesh draw info; `lines`: wireframe edge lists.
void assemble(const std::vector<scene::Mesh>& meshes, size_t texture_count, bool lines,
              std::vector<scene::Vertex>& vertices, std::vector<u32>& indices, std::vector<GpuModel::MeshInfo>& out) {
    size_t total_verts = 0, total_idx = 0;
    for (const scene::Mesh& m : meshes) total_verts += m.vertices.size(), total_idx += m.indices.size();
    vertices.reserve(vertices.size() + total_verts);
    indices.reserve(indices.size() + (lines ? total_idx * 2 : total_idx));
    out.reserve(out.size() + meshes.size());
    for (const scene::Mesh& m : meshes) {
        GpuModel::MeshInfo info;
        info.transform = Mat4::from(m.transform);
        info.lod = m.lod;
        info.node = m.node;
        info.vertex_offset = s32(vertices.size());
        info.index_offset = u32(indices.size());
        vertices.insert(vertices.end(), m.vertices.begin(), m.vertices.end());
        if (!m.vertices.empty()) {
            float lo[3], hi[3];
            for (int k = 0; k < 3; ++k) lo[k] = hi[k] = m.vertices[0].pos[k];
            for (const scene::Vertex& v : m.vertices)
                for (int k = 0; k < 3; ++k) lo[k] = std::min(lo[k], v.pos[k]), hi[k] = std::max(hi[k], v.pos[k]);
            info.center = {(lo[0] + hi[0]) * 0.5f, (lo[1] + hi[1]) * 0.5f, (lo[2] + hi[2]) * 0.5f};
            float r2 = 0;
            for (const scene::Vertex& v : m.vertices) {
                Vec3 d = Vec3{v.pos[0], v.pos[1], v.pos[2]} - info.center;
                r2 = std::max(r2, dot(d, d));
            }
            info.radius = std::sqrt(r2);
        }
        u32 nv = u32(m.vertices.size());
        // Drop out-of-range indices instead of letting the GPU read garbage.
        for (const scene::Primitive& p : m.primitives) {
            scene::Primitive q = p;
            q.first_index = u32(indices.size()) - info.index_offset;
            u32 end = std::min<u32>(p.first_index + p.index_count, u32(m.indices.size()));
            u32 tri_end = p.first_index + (end > p.first_index ? (end - p.first_index) / 3 * 3 : 0);
            for (u32 i = p.first_index; i < tri_end; i += 3) {
                u32 a = m.indices[i], b = m.indices[i + 1], c = m.indices[i + 2];
                if (a >= nv || b >= nv || c >= nv) continue;
                indices.insert(indices.end(), {a, b, c});
            }
            q.index_count = u32(indices.size()) - info.index_offset - q.first_index;
            if (q.texture >= int(texture_count)) q.texture = -1;
            if (!q.index_count) continue;
            info.primitives.push_back(q);
            // Its sphere: the box centre, the farthest vertex.
            const u32* idx = indices.data() + info.index_offset + q.first_index;
            float lo[3], hi[3];
            for (int k = 0; k < 3; ++k) lo[k] = hi[k] = m.vertices[idx[0]].pos[k];
            for (u32 i = 0; i < q.index_count; ++i)
                for (int k = 0; k < 3; ++k)
                    lo[k] = std::min(lo[k], m.vertices[idx[i]].pos[k]), hi[k] = std::max(hi[k], m.vertices[idx[i]].pos[k]);
            GpuModel::MeshInfo::Sphere sp;
            sp.center = {(lo[0] + hi[0]) * 0.5f, (lo[1] + hi[1]) * 0.5f, (lo[2] + hi[2]) * 0.5f};
            sp.half = {(hi[0] - lo[0]) * 0.5f, (hi[1] - lo[1]) * 0.5f, (hi[2] - lo[2]) * 0.5f};
            float r2 = 0;
            u8 min_a = 255;
            for (u32 i = 0; i < q.index_count; ++i) {
                const scene::Vertex& vtx = m.vertices[idx[i]];
                const Vec3 d = Vec3{vtx.pos[0], vtx.pos[1], vtx.pos[2]} - sp.center;
                r2 = std::max(r2, dot(d, d));
                min_a = std::min(min_a, u8(vtx.color >> 24));
            }
            sp.radius = std::sqrt(r2);
            info.primitive_spheres.push_back(sp);
            info.primitive_min_alpha.push_back(min_a);
        }
        // Unique edges for the wireframe view.
        info.line_first = u32(indices.size()) - info.index_offset;
        if (lines) {
            // The mesh's edges, each once, in the order the triangles first name them, through an open-addressing
            // table (an unordered_set allocated a node per edge). A mesh has no more edges than indices, so the
            // table, at least 1.5 slots per index, is never more than two thirds full.
            const size_t index_count = indices.size() - info.index_offset;
            int bits = 4;
            while ((size_t(1) << bits) < index_count + index_count / 2 + 16) ++bits;
            std::vector<u64> table(size_t(1) << bits, ~u64(0)); // ~0: empty (no edge joins vertex 0xFFFFFFFF to itself)
            const size_t mask = table.size() - 1;
            for (size_t i = info.index_offset; i < info.index_offset + index_count; i += 3)
                for (int e = 0; e < 3; ++e) {
                    u32 a = indices[i + e], b = indices[i + (e + 1) % 3];
                    if (a > b) std::swap(a, b);
                    const u64 key = (u64(a) << 32) | b;
                    size_t h = size_t((key * 0x9E3779B97F4A7C15ull) >> (64 - bits));
                    while (table[h] != ~u64(0) && table[h] != key) h = (h + 1) & mask;
                    if (table[h] == key) continue;
                    table[h] = key;
                    indices.insert(indices.end(), {a, b});
                }
        }
        info.line_count = u32(indices.size()) - info.index_offset - info.line_first;
        out.push_back(std::move(info));
    }
}

// The least alpha byte of a run of texels, all of them read (without a way out in the middle the compiler reads several at
// a time). Alpha is a texel's top byte, so the least texel has the least alpha.
u8 run_min_alpha(const u32* rgba, size_t count) {
    u32 least = ~u32(0);
    for (size_t i = 0; i < count; ++i) least = std::min(least, rgba[i]);
    return u8(least >> 24);
}

u8 texture_min_alpha(const u32* rgba, size_t count) {
    constexpr size_t kRun = 256;
    u8 m = 255;
    for (size_t i = 0; i < count && m > 0; i += kRun) m = std::min(m, run_min_alpha(rgba + i, std::min(kRun, count - i)));
    return m;
}

// The least alpha in the texture's region `uvr`. `whole`: the whole texture's, which ends the search where it is met.
u8 texture_region_min_alpha(const scene::Texture& t, const float uvr[4], u8 whole) {
    const int w = int(t.width), h = int(t.height);
    if (w <= 0 || h <= 0 || t.rgba.size() < size_t(w) * size_t(h)) return 255;
    const bool has_u = uvr[2] > uvr[0], has_v = uvr[3] > uvr[1];
    const int x0 = has_u ? std::clamp(int(std::floor(uvr[0] * float(w))), 0, w - 1) : 0;
    const int x1 = has_u ? std::clamp(int(std::ceil(uvr[2] * float(w))), x0 + 1, w) : w;
    const int y0 = has_v ? std::clamp(int(std::floor(uvr[1] * float(h))), 0, h - 1) : 0;
    const int y1 = has_v ? std::clamp(int(std::ceil(uvr[3] * float(h))), y0 + 1, h) : h;
    u8 m = 255;
    for (int y = y0; y < y1 && m > whole; ++y)
        m = std::min(m, run_min_alpha(t.rgba.data() + size_t(y) * size_t(w) + size_t(x0), size_t(x1 - x0)));
    return m;
}

// Whether a model's indices can be u16: each mesh's own fit (65535 vertices or fewer).
bool fits_u16(const std::vector<scene::Mesh>& meshes, const std::vector<u32>& indices) {
    bool fits16 = !indices.empty();
    for (const scene::Mesh& m : meshes)
        if (m.vertices.size() > 65535) fits16 = false;
    return fits16;
}


void compute_primitive_tex_min_alphas(std::vector<GpuModel::MeshInfo>& meshes, const std::vector<scene::Texture>& textures) {
    std::vector<u8> whole(textures.size(), 255);
    for (size_t k = 0; k < textures.size(); ++k) {
        const scene::Texture& t = textures[k];
        if (t.width && t.height && t.rgba.size() >= size_t(t.width) * t.height)
            whole[k] = texture_min_alpha(t.rgba.data(), size_t(t.width) * t.height);
    }
    for (GpuModel::MeshInfo& m : meshes) {
        m.primitive_tex_min_alpha.resize(m.primitives.size(), 255);
        for (size_t pi = 0; pi < m.primitives.size(); ++pi) {
            const scene::Primitive& p = m.primitives[pi];
            if (p.texture < 0 || size_t(p.texture) >= textures.size()) continue;
            if (whole[size_t(p.texture)] == 255) continue;
            if (p.uv_region[2] > p.uv_region[0] || p.uv_region[3] > p.uv_region[1])
                m.primitive_tex_min_alpha[pi] =
                    texture_region_min_alpha(textures[size_t(p.texture)], p.uv_region, whole[size_t(p.texture)]);
            else
                m.primitive_tex_min_alpha[pi] = whole[size_t(p.texture)];
        }
    }
}

void compute_primitive_states(std::vector<GpuModel::MeshInfo>& meshes) {
    // The primitives seen so far, each with its indices taken off, by a hash of a few of their fields: equal ones
    // (scene::Primitive's own ==, so a field added there is compared here) take the first one's number.
    std::unordered_multimap<u64, u32> by_hash;
    std::vector<scene::Primitive> seen;
    for (GpuModel::MeshInfo& m : meshes) {
        m.primitive_state.resize(m.primitives.size());
        for (size_t pi = 0; pi < m.primitives.size(); ++pi) {
            scene::Primitive p = m.primitives[pi];
            p.first_index = 0, p.index_count = 0;
            u32 bits[6];
            std::memcpy(bits, p.uv_region, 16);
            std::memcpy(bits + 4, &p.alpha_ref, 4);
            std::memcpy(bits + 5, p.material.diffuse, 4);
            u64 h = u64(p.flags) * 0x9E3779B97F4A7C15ull ^ u64(u32(p.texture + 1)) * 0xC2B2AE3D27D4EB4Full;
            for (u32 b : bits) h = (h ^ b) * 0x100000001B3ull;
            u32 id = 0;
            const auto range = by_hash.equal_range(h);
            for (auto it = range.first; it != range.second && !id; ++it)
                if (seen[it->second - 1] == p) id = it->second;
            if (!id) {
                seen.push_back(p);
                id = u32(seen.size());
                by_hash.emplace(h, id);
            }
            m.primitive_state[pi] = id;
        }
    }
    // The states numbered again in the order View3D::encode draws its buckets: by what sets a draw's pipeline (its
    // culling, texture region, lighting, doubled colour, own fog), then its texture, then as first met.
    std::vector<std::pair<u64, u32>> order(seen.size());
    for (size_t i = 0; i < seen.size(); ++i) {
        const scene::Primitive& p = seen[i];
        const u64 cull = (p.flags & scene::kDoubleSided) ? 0 : 1;
        const u64 region = p.texture >= 0 && (p.uv_region[2] > p.uv_region[0] || p.uv_region[3] > p.uv_region[1]) ? 1 : 0;
        const u64 lit = (p.flags & scene::kUnlit) ? 0 : p.material.valid ? 1 : 2;
        const u64 doubled = (p.flags & scene::kVertexColor2x) ? 1 : 0;
        const u64 fog = p.fog_own ? 1 : 0;
        order[i] = {cull << 24 | region << 23 | lit << 21 | doubled << 20 | fog << 19 | u64(u16(p.texture + 1)), u32(i)};
    }
    std::sort(order.begin(), order.end());
    std::vector<u32> number(seen.size());
    for (size_t i = 0; i < order.size(); ++i) number[order[i].second] = u32(i) + 1;
    for (GpuModel::MeshInfo& m : meshes) {
        m.plan.resize(m.primitives.size());
        m.plan_states = u32(seen.size());
        m.plan_blended = false;
        m.plan_id = m.transform == Mat4::identity();
        for (size_t pi = 0; pi < m.primitives.size(); ++pi) {
            const scene::Primitive& p = m.primitives[pi];
            const u32 state = number[m.primitive_state[pi] - 1];
            m.primitive_state[pi] = state;
            GpuModel::MeshInfo::Plan& r = m.plan[pi];
            using Plan = GpuModel::MeshInfo::Plan;
            r.first = p.first_index, r.count = p.index_count, r.state = state;
            r.alpha_ref = p.alpha_ref, r.texture = p.texture, r.alpha_test = (p.flags & scene::kAlphaTest) != 0;
            r.kind = prim_blended(p) ? (prim_split(p) ? Plan::Split : prim_hole_split(p) ? Plan::Hole : Plan::Blended)
                     : (p.flags & kPrimUnsortable) ? Plan::Ordered
                                                   : Plan::Solid;
            m.plan_blended = m.plan_blended || prim_blended(p);
        }
    }
}

} // namespace gpu_model_internal

using namespace gpu_model_internal;

ModelStats model_stats(const scene::Model& model, int lod) {
    ModelStats s;
    s.textures = model.textures.size();
    for (const scene::Mesh& m : model.meshes) {
        s.max_lod = std::max(s.max_lod, m.lod);
        if (lod >= 0 && m.lod != lod) continue;
        ++s.meshes;
        s.vertices += m.vertices.size();
        s.primitives += m.primitives.size();
        for (const scene::Primitive& p : m.primitives) s.triangles += p.index_count / 3;
    }
    return s;
}


GpuModel::Prepared GpuModel::prepare(BlockFormat format, const scene::Model& model, bool wireframe) {
    Prepared p;
    assemble(model.meshes, model.textures.size(), wireframe, p.vertices, p.indices, p.meshes);
    compute_primitive_tex_min_alphas(p.meshes, model.textures);
    compute_primitive_states(p.meshes);
    p.index16 = fits_u16(model.meshes, p.indices);
    if (p.index16) {
        p.indices16.resize(p.indices.size());
        if (p.vertices.size() <= 65535) {
            bake_indices(p.meshes, p.indices, p.indices16);
        } else {
            for (size_t i = 0; i < p.indices.size(); ++i) p.indices16[i] = u16(p.indices[i]);
        }
        p.indices = {};
    } else if (!p.indices.empty()) {
        bake_indices(p.meshes, p.indices, p.indices);
    }
    p.textures = model.textures;
    p.levels.resize(model.textures.size());
    p.min_alphas.assign(model.textures.size(), 255);
    for (size_t k = 0; k < model.textures.size(); ++k) {
        const scene::Texture& t = model.textures[k];
        if (!t.width || !t.height || t.rgba.size() < size_t(t.width) * t.height) continue;
        const size_t n = size_t(t.width) * t.height;
        p.min_alphas[k] = texture_min_alpha(t.rgba.data(), n);
        const std::array<u64, 2> hash = t.rgba.size() == n ? t.rgba.hash() : texel_hash(t.rgba.data(), n);
        p.levels[k] = prepare_texture(format, t.width, t.height, t.rgba.data(), hash, !t.no_mips && !t.nearest, t.coverage_ref);
    }
    return p;
}

void GpuModel::Geometry::fill_positions() {
    const size_t n = vertices.size();
    positions.resize(3 * n);
    float* x = positions.data();
    for (size_t i = 0; i < n; ++i) {
        const float* q = vertices[i].pos;
        x[i] = q[0], x[n + i] = q[1], x[2 * n + i] = q[2];
    }
}

bool GpuModel::same_update(const std::vector<scene::Vertex>& vertices, const std::vector<u32>* indices,
                           const std::vector<MeshInfo>* before) {
    if (ctx_->scene_still()) {
        std::array<u64, 2> now = content_hash(vertices.data(), vertices.size() * sizeof(scene::Vertex));
        if (indices) {
            const std::array<u64, 2> i = content_hash(indices->data(), indices->size() * sizeof(u32));
            now = content_hash(std::array{now, i}.data(), 2 * sizeof now);
        }
        const bool same = updated_ == now && (!before || *before == meshes_);
        updated_ = now;
        if (same) return true;
    } else {
        updated_.reset();
    }
    note_gpu_change();
    return false;
}

bool GpuModel::same_range_update(const VertexRange* ranges, size_t range_count) {
    if (ctx_->scene_still()) {
        struct RangeDigest {
            u32 first;
            u32 count;
            std::array<u64, 2> hash;
        };
        static_assert(sizeof(RangeDigest) == 24);
        RangeDigest stack[16];
        std::vector<RangeDigest> heap;
        RangeDigest* digests = range_count <= 16 ? stack : (heap.resize(range_count), heap.data());
        for (size_t i = 0; i < range_count; ++i) {
            digests[i].first = ranges[i].first_vertex;
            digests[i].count = ranges[i].count;
            digests[i].hash = content_hash(ranges[i].data, size_t(ranges[i].count) * sizeof(scene::Vertex));
        }
        const std::array<u64, 2> body = content_hash(digests, range_count * sizeof(RangeDigest));
        const u64 tagged[4] = {0x52414E4745533031ull, u64(range_count), body[0], body[1]};
        const std::array<u64, 2> now = content_hash(tagged, sizeof(tagged));
        const bool same = updated_ == now;
        updated_ = now;
        if (same) return true;
    } else {
        updated_.reset();
    }
    note_gpu_change();
    return false;
}

bool GpuModel::update_vertex_range(const scene::Vertex* data, u32 first_vertex, u32 count, bool discard_rest) {
    const VertexRange r{data, first_vertex, count};
    return update_vertex_ranges(&r, 1, discard_rest);
}

void GpuModel::set_primitive_range(size_t mesh_index, size_t prim_index, u32 first_index, u32 index_count) {
    if (mesh_index >= meshes_.size() || prim_index >= meshes_[mesh_index].primitives.size()) return;
    scene::Primitive& p = meshes_[mesh_index].primitives[prim_index];
    if (p.first_index == first_index && p.index_count == index_count) return;
    updated_.reset();
    note_gpu_change();
    p.first_index = first_index;
    p.index_count = index_count;
    if (auto& plan = meshes_[mesh_index].plan; prim_index < plan.size()) // (MeshInfo::Plan keeps the two)
        plan[prim_index].first = first_index, plan[prim_index].count = index_count;
}

void GpuModel::set_primitive_index_count(size_t mesh_index, size_t prim_index, u32 index_count) {
    if (mesh_index >= meshes_.size() || prim_index >= meshes_[mesh_index].primitives.size()) return;
    set_primitive_range(mesh_index, prim_index, meshes_[mesh_index].primitives[prim_index].first_index, index_count);
}

void GpuModel::set_mesh_bounds(size_t mesh_index, const Vec3& center, float radius, bool clear_primitive_spheres) {
    if (mesh_index >= meshes_.size()) return;
    MeshInfo& m = meshes_[mesh_index];
    const bool clearing = clear_primitive_spheres && !m.primitive_spheres.empty();
    if (m.center.x == center.x && m.center.y == center.y && m.center.z == center.z &&
        m.radius == radius && !clearing)
        return;
    updated_.reset();
    note_gpu_change();
    m.center = center;
    m.radius = radius;
    if (clearing) m.primitive_spheres.clear();
}

void GpuModel::index_texture(size_t index, std::vector<u8> texels) {
    if (index >= textures_.size()) return; // (its size is checked when it is uploaded: DeferredUploads may not have made it yet)
    if (indexed_.size() < textures_.size()) indexed_.resize(textures_.size());
    auto t = std::make_unique<IndexedTexture>();
    for (u8 i : texels) t->used[i] = true;
    t->texels = std::move(texels);
    indexed_[index] = std::move(t);
}

std::vector<u32> GpuModel::IndexedTexture::rgba() const {
    std::vector<u32> out(texels.size());
    for (size_t i = 0; i < texels.size(); ++i) out[i] = colors[texels[i]];
    return out;
}

void GpuModel::index_nodes() {
    node_start_.clear(), node_meshes_.clear();
    int top = -1;
    for (const MeshInfo& m : meshes_) top = std::max(top, m.node);
    if (top < 0) return;
    // A counting sort: the meshes of each node, in model order.
    node_start_.assign(size_t(top) + 2, 0);
    for (const MeshInfo& m : meshes_)
        if (m.node >= 0) ++node_start_[size_t(m.node) + 1];
    for (size_t n = 1; n < node_start_.size(); ++n) node_start_[n] += node_start_[n - 1];
    node_meshes_.resize(node_start_.back());
    std::vector<u32> next(node_start_.begin(), node_start_.end() - 1);
    for (size_t i = 0; i < meshes_.size(); ++i)
        if (meshes_[i].node >= 0) node_meshes_[next[size_t(meshes_[i].node)]++] = u32(i);
}

} // namespace gt3r::render
