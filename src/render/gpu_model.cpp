#include "render/gpu_model.h"
#include "render/gpu_model_internal.h"

#include "base/log.h"
#include "base/texel_hash.h"
#include "render/deferred_uploads.h"
#include "render/rt_bvh.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace gt3r::render {

using namespace gpu_model_internal;

namespace {

// Makes `buffer` hold at least `size` bytes, creating it or replacing it with one twice the size
// (contents lost). True when it is now a new buffer.
bool ensure_buffer(SDL_GPUDevice* device, SDL_GPUBufferUsageFlags usage, SDL_GPUBuffer*& buffer, u32& capacity,
                   u32 size, bool& ok) {
    ok = true;
    if (buffer && capacity >= size) return false;
    if (buffer) SDL_ReleaseGPUBuffer(device, buffer);
    SDL_GPUBufferCreateInfo bi{};
    bi.usage = usage;
    bi.size = std::max(size, capacity * 2);
    buffer = SDL_CreateGPUBuffer(device, &bi);
    capacity = buffer ? bi.size : 0;
    ok = buffer != nullptr;
    return true;
}

// The model's ray tracing tree, queued for the worker, with ray tracing chosen; null when there is nothing to trace.
std::shared_ptr<RtBlasBuild> start_rt_build(const GpuContext& ctx, const scene::Model& model) {
    if (!ctx.ray_tracing() || !ctx.cinema_supported()) return nullptr;
    std::unique_ptr<RtModelSource> source = build_rt_source(model);
    if (!source || source->tris.empty()) return nullptr;
    auto build = std::make_shared<RtBlasBuild>();
    build->source = std::move(source);
    build_rt_blas_async(build);
    return build;
}


} // namespace

GpuModel::GpuModel(GpuContext& ctx, const scene::Model& model, bool keep_geometry, bool wireframe)
    : ctx_(&ctx), device_(ctx.device()), keep_(keep_geometry) {
    std::vector<scene::Vertex> vertices;
    std::vector<u32> indices;
    assemble(model.meshes, model.textures.size(), wireframe, vertices, indices, meshes_);
    compute_primitive_tex_min_alphas(meshes_, model.textures);
    index_nodes();
    vertex_count_ = vertices.size();
    index16_ = fits_u16(model.meshes, indices);
    for (const scene::Texture& t : model.textures) {
        TextureInfo ti;
        ti.clamp_u = t.clamp_u;
        ti.clamp_v = t.clamp_v;
        ti.no_mips = t.no_mips;
        textures_.push_back(ti);
    }
    rt_build_ = start_rt_build(ctx, model);
    if (DeferredUploads* d = DeferredUploads::current()) { // (uploaded later, by run() on the GPU's thread)
        if (keep_) geometry_ = {vertices, indices}, geometry_.fill_positions();
        pending_ = std::make_shared<char>();
        d->add([this, alive = std::weak_ptr<char>(pending_), v = std::move(vertices), i = std::move(indices),
                t = model.textures] {
            if (alive.expired()) return; // (the model is gone)
            pending_.reset();
            upload(v, i, t);
        });
        return;
    }
    upload(vertices, indices, model.textures);
    if (keep_) geometry_ = {std::move(vertices), std::move(indices)}, geometry_.fill_positions();
}

GpuModel::Prepared GpuModel::prepare(const GpuContext& ctx, const scene::Model& model, bool wireframe) {
    Prepared p = prepare(ctx.compressed_format(), model, wireframe);
    p.rt_build = start_rt_build(ctx, model);
    return p;
}

constexpr size_t kStepCopyBytes = 256 * 1024;

struct GpuModel::Steps {
    Prepared p;
    Uploader up;
    bool buffers = false; // sent
    size_t next = 0;      // the next texture
};

GpuModel::GpuModel(GpuContext& ctx, Prepared p, bool in_steps) : ctx_(&ctx), device_(ctx.device()) {
    meshes_ = std::move(p.meshes);
    rt_build_ = std::move(p.rt_build);
    index_nodes();
    vertex_count_ = p.vertices.size();
    index16_ = p.index16;
    index_baked_ = (!p.index16 && !p.indices.empty()) || (p.index16 && !p.indices16.empty() && p.vertices.size() <= 65535);
    for (size_t k = 0; k < p.textures.size(); ++k) {
        const scene::Texture& t = p.textures[k];
        TextureInfo ti;
        ti.clamp_u = t.clamp_u;
        ti.clamp_v = t.clamp_v;
        ti.no_mips = t.no_mips;
        ti.coverage_ref = t.coverage_ref;
        ti.min_alpha = k < p.min_alphas.size() ? p.min_alphas[k] : u8(0);
        textures_.push_back(ti);
    }
    steps_ = std::make_unique<Steps>(Steps{std::move(p), Uploader(device_, ctx_->compressed_format())});
    if (!in_steps)
        while (!step()) {
        }
}

bool GpuModel::step() {
    if (!steps_) return true;
    Steps& s = *steps_;
    Prepared& p = s.p;
    if (!s.buffers) {
        s.buffers = true;
        if (!p.vertices.empty() && (p.index16 ? !p.indices16.empty() : !p.indices.empty())) {
            vertices_ = s.up.buffer(SDL_GPU_BUFFERUSAGE_VERTEX, p.vertices.data(), u32(p.vertices.size() * sizeof(scene::Vertex)));
            indices_ = p.index16 ? s.up.buffer(SDL_GPU_BUFFERUSAGE_INDEX, p.indices16.data(), u32(p.indices16.size() * sizeof(u16)))
                                 : s.up.buffer(SDL_GPU_BUFFERUSAGE_INDEX, p.indices.data(), u32(p.indices.size() * sizeof(u32)));
        }
        return false;
    }
    if (s.next < p.textures.size()) {
        const size_t k = s.next++;
        const scene::Texture& t = p.textures[k]; // (const: its texels read where they are)
        TextureInfo& ti = textures_[k];
        if (k < p.levels.size() && p.levels[k].width) {
            ti.texture = ctx_->acquire_prepared(s.up, p.levels[k], t.rgba.data(), !t.no_mips && !t.nearest, &ti.compressed);
            ti.width = t.width, ti.height = t.height;
        }
        if (!ti.texture) LOG_WARN("Texture '%s' (%ux%u) not uploaded", t.name.c_str(), t.width, t.height);
        // The copies sent a quarter MB at a time (a model's at once was several MB, some ms to stage and submit; a submit
        // a texture, a millisecond or so each on a phone).
        if (s.up.staged_bytes() >= kStepCopyBytes && !s.up.submit()) LOG_WARN("Model upload failed: %s", SDL_GetError());
        return false;
    }
    if (!s.up.submit()) LOG_WARN("Model upload failed: %s", SDL_GetError());
    steps_.reset();
    return true;
}

void GpuModel::flush() {
    if (steps_ && steps_->up.staged_bytes() && !steps_->up.submit()) LOG_WARN("Model upload failed: %s", SDL_GetError());
}

void GpuModel::upload(const std::vector<scene::Vertex>& vertices, const std::vector<u32>& indices,
                      const std::vector<scene::Texture>& textures) {
    Uploader up(device_, ctx_->compressed_format());
    if (!vertices.empty() && !indices.empty()) {
        vertices_ = up.buffer(SDL_GPU_BUFFERUSAGE_VERTEX, vertices.data(), u32(vertices.size() * sizeof(scene::Vertex)));
        if (index16_) {
            std::vector<u16> idx16(indices.size());
            if (vertices.size() <= 65535) {
                bake_indices(meshes_, indices, idx16);
                indices_ = up.buffer(SDL_GPU_BUFFERUSAGE_INDEX, idx16.data(), u32(idx16.size() * sizeof(u16)));
                index_baked_ = indices_ != nullptr;
            } else {
                for (size_t i = 0; i < indices.size(); ++i) idx16[i] = u16(indices[i]);
                indices_ = up.buffer(SDL_GPU_BUFFERUSAGE_INDEX, idx16.data(), u32(idx16.size() * sizeof(u16)));
            }
        } else {
            std::vector<u32> baked(indices);
            bake_indices(meshes_, baked, baked);
            indices_ = up.buffer(SDL_GPU_BUFFERUSAGE_INDEX, baked.data(), u32(baked.size() * sizeof(u32)));
            index_baked_ = indices_ != nullptr;
        }
    }
    for (size_t k = 0; k < textures.size(); ++k) {
        const scene::Texture& t = textures[k];
        if (t.width && t.height && t.rgba.size() >= size_t(t.width) * t.height) {
            const size_t n = size_t(t.width) * t.height;
            textures_[k].min_alpha = texture_min_alpha(t.rgba.data(), n);
            // (texels that are exactly the picture: their hash, made once for every model sharing them)
            const std::array<u64, 2> hash = t.rgba.size() == n ? t.rgba.hash()
                                                               : texel_hash(t.rgba.data(), n);
            const bool want_compress = !t.no_mips && !t.nearest;
            textures_[k].texture = ctx_->acquire_texture(up, t.width, t.height, t.rgba.data(), &hash, want_compress,
                                                         &textures_[k].compressed, t.coverage_ref);
            textures_[k].width = t.width, textures_[k].height = t.height;
        }
        if (!textures_[k].texture) LOG_WARN("Texture '%s' (%ux%u) not uploaded", t.name.c_str(), t.width, t.height);
    }
    if (!up.submit()) LOG_WARN("Model upload failed: %s", SDL_GetError());
}

// Each upload goes through staging_ (grown when too small), at 16-byte aligned offsets, into its
// buffer at `offset` (with cycling when requested so frames still drawing keep the old contents).
bool GpuModel::stage(const Upload* uploads, int count) {
    auto aligned = [](u32 v) { return (v + 15u) & ~15u; };
    u32 total = 0;
    for (int i = 0; i < count; ++i) total += aligned(uploads[i].size);
    if (total == 0) return true;
    if (!staging_ || staging_capacity_ < total) {
        if (staging_) SDL_ReleaseGPUTransferBuffer(device_, staging_);
        SDL_GPUTransferBufferCreateInfo ti{};
        ti.usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD;
        ti.size = std::max(total, staging_capacity_ * 2);
        staging_ = SDL_CreateGPUTransferBuffer(device_, &ti);
        staging_capacity_ = staging_ ? ti.size : 0;
        if (!staging_) return false;
    }
    auto* p = static_cast<u8*>(SDL_MapGPUTransferBuffer(device_, staging_, true));
    if (!p) return false;
    for (int i = 0, at = 0; i < count; at += int(aligned(uploads[i].size)), ++i)
        std::memcpy(p + at, uploads[i].data, uploads[i].size);
    SDL_UnmapGPUTransferBuffer(device_, staging_);
    SDL_GPUCommandBuffer* cmd = SDL_AcquireGPUCommandBuffer(device_);
    if (!cmd) return false;
    SDL_GPUCopyPass* cp = SDL_BeginGPUCopyPass(cmd);
    for (int i = 0, at = 0; i < count; at += int(aligned(uploads[i].size)), ++i) {
        if (!uploads[i].size) continue;
        SDL_GPUTransferBufferLocation src{staging_, u32(at)};
        SDL_GPUBufferRegion dst{uploads[i].buffer, uploads[i].offset, uploads[i].size};
        SDL_UploadToGPUBuffer(cp, &src, &dst, uploads[i].cycle);
    }
    SDL_EndGPUCopyPass(cp);
    if (!SDL_SubmitGPUCommandBuffer(cmd)) return false;
    note_gpu_submits(device_, 1); // staging_ is this model's own: no new transfer buffer
    return true;
}

bool GpuModel::update_vertices(const std::vector<scene::Vertex>& all) {
    if (!vertices_ || all.size() != vertex_count_) return false;
    if (same_update(all)) return true;
    const Upload u{vertices_, all.data(), u32(all.size() * sizeof(scene::Vertex))};
    if (keep_) geometry_.vertices = all, geometry_.fill_positions();
    const bool ok = stage(&u, 1);
    if (!ok) updated_.reset();
    return ok;
}

bool GpuModel::update_vertex_ranges(const VertexRange* ranges, size_t range_count, bool discard_rest) {
    if (!vertices_ || (range_count > 0 && !ranges)) return false;
    if (range_count == 0) return true;
    for (size_t i = 0; i < range_count; ++i) {
        const VertexRange& r = ranges[i];
        if (!r.data || r.count == 0 || r.first_vertex > vertex_count_ || r.count > vertex_count_ - r.first_vertex)
            return false;
    }
    if (same_range_update(ranges, range_count)) return true;
    if (keep_ && geometry_.vertices.size() >= vertex_count_) {
        const size_t n = geometry_.vertices.size();
        const bool has_pos = geometry_.positions.size() == 3 * n;
        for (size_t i = 0; i < range_count; ++i) {
            const VertexRange& r = ranges[i];
            std::memcpy(geometry_.vertices.data() + r.first_vertex, r.data, size_t(r.count) * sizeof(scene::Vertex));
            if (has_pos) {
                float* x = geometry_.positions.data();
                for (u32 j = 0; j < r.count; ++j) {
                    const size_t idx = size_t(r.first_vertex) + j;
                    x[idx] = r.data[j].pos[0], x[n + idx] = r.data[j].pos[1], x[2 * n + idx] = r.data[j].pos[2];
                }
            }
        }
        if (!has_pos) geometry_.fill_positions();
    }
    Upload stack[16];
    std::vector<Upload> heap;
    Upload* uploads = range_count <= 16 ? stack : (heap.resize(range_count), heap.data());
    const bool full_cover = (range_count == 1 && ranges[0].first_vertex == 0 && ranges[0].count == vertex_count_);
    for (size_t i = 0; i < range_count; ++i) {
        const VertexRange& r = ranges[i];
        // Cycle only on the first upload when replacing all drawn data: subsequent uploads in the
        // same copy pass must target the freshly cycled buffer rather than cycling it again.
        const bool cycle = (i == 0) && (discard_rest || full_cover);
        uploads[i] = Upload{vertices_, r.data, u32(r.count * sizeof(scene::Vertex)),
                            u32(r.first_vertex * sizeof(scene::Vertex)), cycle};
    }
    const bool ok = stage(uploads, int(range_count));
    if (!ok) updated_.reset();
    return ok;
}

bool GpuModel::update_textures(const std::vector<TextureUpdate>& updates) {
    bool ok = true;
    Uploader up(device_);
    for (const TextureUpdate& u : updates) {
        TextureInfo* t = u.index < textures_.size() ? &textures_[u.index] : nullptr;
        if (!t || !t->texture || !u.rgba || u.rgba->size() != size_t(t->width) * t->height) {
            ok = false;
            continue;
        }
        if (!t->compressed && ctx_->take_texture(t->texture)) {
            up.update_rgba(t->texture, t->width, t->height, u.rgba->data(), true, true, t->coverage_ref);
        } else if (SDL_GPUTexture* own = up.texture_rgba(t->width, t->height, u.rgba->data(), true, false, nullptr, t->coverage_ref)) {
            ctx_->release_texture(t->texture); // other models keep drawing the shared texels
            t->texture = own;
            t->compressed = false;
        } else {
            ok = false;
            continue;
        }
        t->min_alpha = texture_min_alpha(u.rgba->data(), u.rgba->size());
        t->dynamic = true;
    }
    return up.submit() && ok;
}

bool GpuModel::update_palettes(const std::vector<PaletteUpdate>& updates) {
#if GT3R_XR
    // (A headset's device has no window, and SDL's Vulkan backend may then move textures in memory at any submit: none in
    // the middle of its frames.)
    const bool all_now = ctx_->xr();
#else
    constexpr bool all_now = false;
#endif
    bool ok = true;
    std::vector<std::vector<u32>> rgba;
    std::vector<TextureUpdate> now;
    rgba.reserve(updates.size()); // (`now` points into it)
    for (const PaletteUpdate& u : updates) {
        IndexedTexture* t = u.index < indexed_.size() ? indexed_[u.index].get() : nullptr;
        if (!t) {
            ok = false;
            continue;
        }
        std::copy(std::begin(u.colors), std::end(u.colors), t->colors);
        TextureInfo& info = textures_[u.index];
        // (The first upload makes the texture this model's own, so a later one, in the middle of a frame, keeps it.)
        if (t->sampled || !info.dynamic || all_now) {
            rgba.push_back(t->rgba());
            now.push_back({u.index, &rgba.back()});
            t->sampled = t->stale = false;
            continue;
        }
        t->stale = true;
        // What a draw asks before it samples: the smallest alpha of the texels as they will be.
        info.min_alpha = 255;
        for (size_t i = 0; i < 256; ++i)
            if (t->used[i]) info.min_alpha = std::min(info.min_alpha, u8(t->colors[i] >> 24));
    }
    return (now.empty() || update_textures(now)) && ok;
}

void GpuModel::sample_indexed(size_t index) const {
    IndexedTexture& t = *indexed_[index];
    t.sampled = true;
    if (!t.stale) return;
    t.stale = false;
    const TextureInfo& info = textures_[index];
    Uploader up(device_);
    up.update_rgba(info.texture, info.width, info.height, t.rgba().data(), true, true, info.coverage_ref);
    if (!up.submit()) LOG_WARN("Texture upload failed: %s", SDL_GetError());
}

GpuModel::GpuModel(GpuContext& ctx, const GpuModel& textures)
    : ctx_(&ctx), device_(ctx.device()), texture_source_(&textures) {}

bool GpuModel::update_geometry(const std::vector<scene::Mesh>& meshes) {
    scratch_verts_.clear();
    scratch_indices_.clear();
    std::vector<MeshInfo> before; // (for same_update)
    if (ctx_->scene_still()) before.swap(meshes_);
    meshes_.clear();
    index_baked_ = false;
    index16_ = false; // (these buffers hold u32 indices, whatever the model was built with)
    assemble(meshes, textures().size(), false, scratch_verts_, scratch_indices_, meshes_);
    return upload_geometry(scratch_verts_, scratch_indices_, before);
}

bool GpuModel::update_geometry_raw(const std::vector<scene::Vertex>& verts, const std::vector<u32>& indices,
                                   std::vector<MeshInfo>&& meshes) {
    std::vector<MeshInfo> before; // (for same_update)
    if (ctx_->scene_still()) before.swap(meshes_);
    meshes_ = std::move(meshes);
    index_baked_ = false;
    index16_ = false; // (u32 indices, as update_geometry)
    return upload_geometry(verts, indices, before);
}

bool GpuModel::upload_geometry(const std::vector<scene::Vertex>& verts, const std::vector<u32>& indices,
                               const std::vector<MeshInfo>& before) {
    index_nodes();
    if (same_update(verts, &indices, &before)) return true;
    vertex_count_ = verts.size();
    const u32 vsize = u32(verts.size() * sizeof(scene::Vertex));
    const u32 isize = u32(indices.size() * sizeof(u32));
    if (vsize == 0 || isize == 0) return true; // (nothing drawn)
    bool vok = true, iok = true;
    ensure_buffer(device_, SDL_GPU_BUFFERUSAGE_VERTEX, vertices_, vertex_capacity_, vsize, vok);
    // The index buffer only when its contents change (the animated nodes' usually don't).
    if (ensure_buffer(device_, SDL_GPU_BUFFERUSAGE_INDEX, indices_, index_capacity_, isize, iok))
        uploaded_indices_.clear();
    Upload uploads[2] = {{vertices_, verts.data(), vsize}, {indices_, indices.data(), isize}};
    const bool same_indices = indices == uploaded_indices_;
    bool ok = vok && iok && stage(uploads, same_indices ? 1 : 2);
    if (ok && keep_) geometry_ = {verts, indices}, geometry_.fill_positions();
    if (ok && !same_indices) uploaded_indices_ = indices;
    if (!ok) meshes_.clear(), node_start_.clear(), node_meshes_.clear(), uploaded_indices_.clear(), geometry_ = {}, updated_.reset();
    return ok;
}

const RtModelBlas* GpuModel::rt_blas() const {
    return rt_build_ && rt_build_->done.load(std::memory_order_acquire) ? rt_build_->blas.get() : nullptr;
}

bool GpuModel::rt_blas_pending() const {
    return rt_build_ && !rt_build_->done.load(std::memory_order_acquire);
}

GpuModel::~GpuModel() {
    flush(); // (the textures it has made may be shared already)
    if (staging_) SDL_ReleaseGPUTransferBuffer(device_, staging_);
    if (vertices_) SDL_ReleaseGPUBuffer(device_, vertices_);
    if (indices_) SDL_ReleaseGPUBuffer(device_, indices_);
    for (TextureInfo& t : textures_) ctx_->release_texture(t.texture);
}

} // namespace gt3r::render
