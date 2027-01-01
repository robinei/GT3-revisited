#include "render/view3d.h"

#include "render/guard_band.h"
#include "render/view3d_internal.h"

#include <algorithm>

// View3D's code that is the same on every device: the quad over the viewport (made through an Uploader), the picture
// composited by the 2D renderer and the guard band's clipped triangles. (view3d.cpp: the SDL_GPU passes.)

namespace gt3r::render {

using namespace view3d_internal;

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

// The clipped triangles of the guard band (upload_clipped): found on the CPU into clip_corners_ and clip_tris_, with
// their ranges in clipped_.
void View3D::find_clipped(const Mat4& view, const Mat4& proj, const Vec3& eye, const std::vector<DrawItem>& items,
                          const DrawOptions& opt) {
    clipped_.clear();
    const Mat4 view_proj = proj * view;
    float planes[6][4];
    frustum_planes(view_proj, planes);
    auto& corners = clip_corners_;
    auto& tris = clip_tris_;
    auto& soa = clip_soa_;
    auto& outside = clip_outside_;
    corners.clear();
    tris.clear();
    for (const DrawItem& item : items) {
        const GpuModel* model = item.model;
        const GpuModel::Geometry* g = model ? model->geometry() : nullptr;
        if (!item.guard_band || !g || !model->valid() || item.late) continue;
        const float near_w = opt.guard_near / clip_scale(item);
        const float far_w = item_far(item, opt);
        const int lod = item_lod(item, opt);
        const GuardBand band(view_proj, near_w, far_w);
        const std::vector<GpuModel::MeshInfo>& meshes = model->meshes();
        for_each_mesh(item, [&](size_t mi) {
            const GpuModel::MeshInfo& mesh = meshes[mi];
            if (lod >= 0 && mesh.lod != lod) return;
            const Placed m = place(item, mesh, eye);
            if (culled(item, m, opt, planes, view) || band.inside(m.center, m.radius))
                return;
            // The mesh's vertices in clip space, and whether GT3's VU clips them: with a margin, so
            // every vertex model.vert finds outside is (a triangle the static draw leaves out is
            // always here; the clipped draw drops what the GPU keeps itself).
            const size_t first = size_t(mesh.vertex_offset);
            const size_t end = mi + 1 < meshes.size() ? size_t(meshes[mi + 1].vertex_offset) : g->vertices.size();
            if (end <= first || end > g->vertices.size()) return; // (no vertices: no triangle to clip)
            const Mat4 mvp = view_proj * m.world;
            const size_t nv = end - first;
            // The vertices in clip space (x, y, w, in runs), and their positions: the geometry's own
            // runs (Geometry::positions), else copied here as the vertices are reached.
            const size_t all = g->vertices.size();
            const bool runs = g->positions.size() == 3 * all;
            soa.resize(runs ? 3 * nv : 6 * nv);
            outside.assign(nv, 0xFF); // 0xFF: not transformed yet; else clip_transform's flags
            float* const cx = soa.data();
            float* const cy = cx + nv;
            float* const cw = cy + nv;
            float* const own = cw + nv; // (without the geometry's runs)
            const float* const px = runs ? g->positions.data() + first : own;
            const float* const py = runs ? px + all : own + nv;
            const float* const pz = runs ? py + all : own + 2 * nv;
            const float near_guard = near_w * (1.0f + 1e-4f) + 1e-6f;
            const float far_guard = far_w * (1.0f - 1e-4f);
            const ClipXform xf{mvp.m[0], mvp.m[4], mvp.m[8],  mvp.m[12], // x row
                               mvp.m[1], mvp.m[5], mvp.m[9],  mvp.m[13], // y row
                               mvp.m[3], mvp.m[7], mvp.m[11], mvp.m[15], // w row
                               near_w,   far_w,    near_guard, far_guard};
            const scene::Vertex* vbase = g->vertices.data() + first;
            // Vertices [lo, end): their positions in runs, then into clip space (doing a vertex
            // again gives the same result).
            auto transform = [&](size_t lo, size_t end) {
                if (!runs)
                    for (size_t k = lo; k < end; ++k)
                        own[k] = vbase[k].pos[0], own[nv + k] = vbase[k].pos[1], own[2 * nv + k] = vbase[k].pos[2];
                clip_transform(xf, px, py, pz, cx, cy, cw, outside.data(), lo, end);
            };
            auto vertex = [&](u32 k) {
                if (outside[k] == 0xFF) transform(k, size_t(k) + 1);
            };
            // The primitives to walk (those their spheres leave open), each with the run of vertices
            // its triangles use when that run is about its own size: GT3's packets own their
            // vertices, so neighbours' runs join and the vertices are transformed a run at a time.
            auto& walk = clip_walk_;
            walk.clear();
            const size_t isz = g->indices.size();
            for (size_t pi = 0; pi < mesh.primitives.size(); ++pi) {
                const scene::Primitive& p = mesh.primitives[pi];
                // A primitive wholly inside (none of its triangles clipped) or wholly past the far
                // plane (all culled; the primitive's own draw leaves them out too) needs nothing.
                if (pi < mesh.primitive_spheres.size()) {
                    const GpuModel::MeshInfo::Sphere& ps = mesh.primitive_spheres[pi];
                    const Vec3 c = m.world.transform_point(ps.center);
                    const float r = ps.radius * m.scale;
                    if (opt.frustum_cull && sphere_outside_frustum(planes, c, r)) continue;
                    if (band.inside(c, r)) continue;
                    if (far_w > 0 && eye_depth(view, c) - r > far_w) continue;
                }
                ClipWalk w{u32(pi), 0, 0};
                const size_t base = size_t(mesh.index_offset) + p.first_index;
                const size_t nidx = (base < isz ? std::min<size_t>(p.index_count, isz - base) : 0) / 3 * 3;
                if (nidx && nv) {
                    const u32* ix = g->indices.data() + base;
                    u32 lo = ix[0], hi = ix[0];
                    for (size_t i = 1; i < nidx; ++i) lo = std::min(lo, ix[i]), hi = std::max(hi, ix[i]);
                    hi = u32(std::min<size_t>(hi, nv - 1));
                    if (lo <= hi && size_t(hi - lo) < nidx + 32) w.lo = lo, w.end = hi + 1;
                }
                walk.push_back(w);
            }
            size_t run_lo = 0, run_end = 0;
            for (const ClipWalk& w : walk) {
                if (w.end == 0) continue; // (vertex by vertex, as its triangles reach them)
                if (run_end && w.lo >= run_lo && w.lo <= run_end + 16) {
                    run_end = std::max<size_t>(run_end, w.end);
                    continue;
                }
                if (run_end) transform(run_lo, run_end);
                run_lo = w.lo, run_end = w.end;
            }
            if (run_end) transform(run_lo, run_end);
            for (const ClipWalk& w : walk) {
                const size_t pi = w.prim;
                const scene::Primitive& p = mesh.primitives[pi];
                const u32 tri_first = u32(tris.size());
                bool had_outside = false;
                const size_t base = size_t(mesh.index_offset) + p.first_index;
                const u32 clip_sz = u32(nv);
                for (u32 t = 0; t + 2 < p.index_count && base + t + 2 < g->indices.size(); t += 3) {
                    const u32* abc = &g->indices[base + t];
                    const u32 a0 = abc[0], a1 = abc[1], a2 = abc[2];
                    if (a0 >= clip_sz || a1 >= clip_sz || a2 >= clip_sz) continue;
                    if (!w.end) vertex(a0), vertex(a1), vertex(a2); // (else all done above)
                    const u8 o0 = outside[a0], o1 = outside[a1], o2 = outside[a2];
                    if (((o0 | o1 | o2) & 0x40) == 0) continue; // (all inside the guard band: drawn whole)
                    if ((o0 & o1 & o2 & 0x3F) != 0) {           // (all beyond one plane: not seen)
                        // Wholly past GT3's far plane, which the GPU's own far plane doesn't cut: the
                        // main draw drops it, so the primitive is listed (and so keeps its discard,
                        // View3D::encode's prim_no_clip). Nearer than GT3's near plane needs nothing:
                        // the GPU's (0.1 m) leaves a band of about 3 cm in front of the camera.
                        if ((o0 & o1 & o2 & 0x10) != 0) had_outside = true;
                        continue;
                    }
                    had_outside = true;
                    // Clipped in the order of their positions (clip_order), the same for every pass
                    // that lists this triangle; the stored order is a rotation of it (even) or not.
                    const float* const pos[3] = {g->vertices[first + abc[0]].pos, g->vertices[first + abc[1]].pos,
                                                 g->vertices[first + abc[2]].pos};
                    int order[3];
                    clip_order(pos, order);
                    const u32 s[3] = {abc[order[0]], abc[order[1]], abc[order[2]]};
                    const bool even = (abc[0] == s[0] && abc[1] == s[1]) || (abc[0] == s[1] && abc[1] == s[2]) ||
                                      (abc[0] == s[2] && abc[1] == s[0]);
                    const ClipPos v[3] = {{cx[s[0]], cy[s[0]], cw[s[0]]}, {cx[s[1]], cy[s[1]], cw[s[1]]},
                                          {cx[s[2]], cy[s[2]], cw[s[2]]}};
                    ClipCorner out[kMaxClipCorners];
                    const int n = guard_clip(v, near_w, far_w, out);
                    if (n < 3) continue;
                    const u32 at = u32(corners.size());
                    for (int i = 0; i < n; ++i) {
                        ClipVertex cv;
                        for (int k = 0; k < 3; ++k) cv.v[k] = g->vertices[first + s[k]], cv.b[k] = out[i].b[k];
                        corners.push_back(cv);
                    }
                    // GT3's strip, each piece wound as the stored triangle: the sign of the
                    // determinant of its corners' weights is the sign of its turn about the
                    // triangle's.
                    for (int i = 0; i + 2 < n; ++i) {
                        const float* a = out[i].b;
                        const float* b = out[i + 1].b;
                        const float* c = out[i + 2].b;
                        const float det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) +
                                          a[2] * (b[0] * c[1] - b[1] * c[0]);
                        if (det == 0) continue;
                        const u32 j = (det > 0) == even ? 1 : 2; // the second corner (else swapped)
                        tris.insert(tris.end(), {at + u32(i), at + u32(i) + j, at + u32(i) + 3 - j});
                    }
                }
                if (had_outside || tris.size() > tri_first)
                    clipped_[{&item, &mesh, pi}] = {tri_first, u32(tris.size()) - tri_first};
            }
        });
    }
}

} // namespace gt3r::render
