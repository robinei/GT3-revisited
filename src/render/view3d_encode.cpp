#include "render/view3d.h"
#include "render/pass_encoder.h"
#include "render/view3d_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>

// View3D::encode: the draws of a pass, the state each needs set only where it changes. (view3d.cpp: the passes.)

namespace gt3r::render {

using namespace view3d_internal;

namespace {

// The scenery's buckets (View3D::encode's in-order runs): on the Vita unless GT3R_SCENERY_BUCKETS=0 (args.txt's --env),
// elsewhere only with GT3R_SCENERY_BUCKETS=1 (to compare the two ways: the buckets draw a run's solid primitives in
// another order).
bool scenery_buckets() {
    static const bool on = [] {
        const char* e = std::getenv("GT3R_SCENERY_BUCKETS");
#if defined(__vita__)
        return !(e && *e == '0');
#else
        return e && *e == '1';
#endif
    }();
    return on;
}

} // namespace

void View3D::encode(SDL_GPUCommandBuffer* cmd, SDL_GPURenderPass* pass, const Mat4& view, const Mat4& proj,
                    const Vec3& eye, const std::vector<DrawItem>& items, const DrawOptions& opt, Items which,
                    const std::vector<PrePlaced>* preplaced) {
    PassEncoder enc(cmd, pass);
    const Mat4 view_proj = proj * view;
    // Wireframe lines are pulled slightly towards the camera (to a larger depth) to avoid z-fighting.
    Mat4 line_proj = proj;
    for (int c = 0; c < 4; ++c) line_proj.at(2, c) += 1e-4f * proj.at(3, c);
    const Mat4 line_view_proj = line_proj * view;

    float planes[6][4];
    frustum_planes(view_proj, planes);

    // (The lights, fog color and tint: each model draw sets its own; the wireframe's flat color reads none of them.)
    FragmentUniforms fu{};
    fu.light_dir[3] = opt.ambient;
    fu.camera_pos[0] = eye.x, fu.camera_pos[1] = eye.y, fu.camera_pos[2] = eye.z;
    for (int i = 0; i < 4; ++i) fu.flat_color[i] = opt.wire_color[i];
    fu.fog_params[0] = opt.fog_start;
    fu.fog_params[1] = 1.0f / std::max(opt.fog_end - opt.fog_start, 1e-3f);
    fu.fog_params[2] = opt.fog_max;
    fu.fog_params[3] = opt.fog_gt3 ? 1.0f : 0.0f;
    for (int i = 0; i < 3; ++i)
        fu.env_sky[i] = opt.env_sky[i], fu.env_horizon[i] = opt.env_horizon[i], fu.env_ground[i] = opt.env_ground[i];
    fu.light_ambient[3] = opt.gt3_lighting ? 1.0f : 0.0f;
    fu.env_sky[3] = opt.reflection_fresnel;
    SDL_GPUTexture* env_tex = opt.env_cube ? opt.env_cube : placeholder_cube();
    fu.env_ground[3] = opt.env_sphere ? 3.0f : opt.env_cube ? (opt.env_gt3_lookup ? 2.0f : 1.0f) : 0.0f;
    SDL_GPUTextureSamplerBinding sphere_sb{opt.env_sphere ? opt.env_sphere : ctx_.white_texture(),
                                           ctx_.sampler(true, true)};
    fu.output[0] = opt.quantize_rgb5 ? 1.0f : 0.0f;
    // The view-dependent lookups' orientation (DrawOptions::reflection_view).
    const Mat4& rview = opt.reflection_view ? *opt.reflection_view : view;
    for (int i = 0; i < 4; ++i) fu.view_row0[i] = rview.at(0, i), fu.view_row1[i] = rview.at(1, i);

    // Visibility: one entry per mesh that passes LOD selection and culling.
    auto& vis = vis_;
    vis.clear();
    stats_ = {};
    // The guard band's planes, made again only for another pair of planes (the items mostly share one): GuardBand's test.
    std::optional<GuardBand> band;
    float band_near = 0, band_far = 0;
    // GpuModel's tighter proofs (the PS Vita), and with them the draws they leave nothing to discard in go to the
    // programs that cannot: a discard with a depth write is what the Vita's GPU shades slowest.
    const bool tight_proof = GpuModel::tight_alpha_proof();
    auto no_clip_ok = [&](const DrawItem& it, const Vec3& center, float radius) {
        if (it.background || it.helper) return true;
        const float far = item_far(it, opt);
        if (guard_on_ && it.guard_band) {
            const float near_w = opt.guard_near / clip_scale(it);
            if (!band || band_near != near_w || band_far != far) band.emplace(view_proj, near_w, far), band_near = near_w, band_far = far;
            return band->inside(center, radius);
        }
        if (far <= 0) return true;
        // (A scaled item, the backdrop: its far plane is item_far's, 1 / its scale as far, and the depth compared with
        // it is the drawn position's as here. With the tighter proofs alone: the backdrop's ground and haze, drawn
        // first and all over the picture, otherwise always in the programs that discard.)
        if (clip_scale(it) != 1.0f && !tight_proof) return false;
        const float w = view_proj.at(3, 0) * center.x + view_proj.at(3, 1) * center.y +
                        view_proj.at(3, 2) * center.z + view_proj.at(3, 3);
        return w + radius < far;
    };
    if (preplaced) {
        const DrawItem* far_item = nullptr;
        bool far_culled = false;
        for (const PrePlaced& pp : *preplaced) {
            const DrawItem& item = *pp.item;
            if (&item != far_item) {
                far_item = &item;
                far_culled = reaches_past_far(item, opt, view, eye);
            }
            if (far_culled) {
                ++stats_.meshes_culled;
                continue;
            }
            const Placed m{pp.world, pp.center, pp.radius, pp.dist, pp.scale};
            if (culled(item, m, opt, planes, view)) {
                ++stats_.meshes_culled;
                continue;
            }
            ++stats_.meshes_drawn;
            vis.push_back({&item, pp.mesh, pp.world, pp.dist, pp.scale, 0, 0, false,
                           no_clip_ok(item, pp.center, pp.radius), mat4_is_id(pp.world)});
        }
    } else
    for (const DrawItem& item : items) {
        const GpuModel* model = item.model;
        if (!model || !model->valid() || item.cinema_class == 2) continue;
        if (which == Items::Late && item.cinema_class == 4 && opt.cinema.late_smoke()) continue;
        if ((which == Items::Early && item.late) || (which == Items::Late && !item.late)) continue;
        // The rims' mask shapes go into their mask alone, and the mask has nothing else.
        if (which == Items::SpinMask ? !item.spin_mask_shape || item.late || !ctx_.spin_copies() : item.spin_mask_shape)
            continue;
        // DrawItem::offscreen_depth: into the off-screen particles' depth alone, or never into it.
        const bool particle_depth = osp_pass_ == 1 && which != Items::ModDepth;
        if (item.offscreen_depth == (particle_depth ? 2 : 1)) continue;
        if (reaches_past_far(item, opt, view, eye)) {
            stats_.meshes_culled += int(model->meshes().size());
            continue;
        }
        const int lod = item_lod(item, opt);
        // DrawItem::depth_prepass: where nothing of the mesh lies beyond GT3's far plane (model.frag
        // drops those fragments; the pre-pass's no_color.frag would write their depth).
        auto prepass_ok = [&](const DrawItem& it, const Placed& m) {
            if (!it.depth_prepass || !it.model_order || it.alpha < 1.0f || it.fade < 1.0f || it.wheel_blur ||
                it.half_samples || it.spin_turn != 0 || it.background || it.helper || (guard_on_ && it.guard_band) ||
                which == Items::SpinMask)
                return false;
            return no_clip_ok(it, m.center, m.radius);
        };
        const bool item_id = mat4_is_id(item.transform);
        for_each_mesh(item, [&](size_t mi) {
            const GpuModel::MeshInfo& mesh = model->meshes()[mi];
            if (lod >= 0 && mesh.lod != lod) return;
            const Placed m = place(item, mesh, eye, item_id);
            if (culled(item, m, opt, planes, view)) {
                ++stats_.meshes_culled;
                return;
            }
            // The off-screen particles' depth: only what may lie in front of them (DrawOptions::offscreen_far). Kept
            // whatever their distance: the backdrop, the depth resets and the models drawn at another depth scale.
            if (particle_depth && opt.offscreen_far >= 0 && !item.background && !item.depth_reset && clip_scale(item) == 1.0f &&
                m.dist - m.radius > opt.offscreen_far)
                return;
            ++stats_.meshes_drawn;
            if (item.spin_turn == 0 || !ctx_.spin_copies() || which == Items::ModDepth) {
                vis.push_back({&item, &mesh, m.world, m.dist, m.scale});
                vis.back().prepass = which != Items::ModDepth && prepass_ok(item, m);
                vis.back().no_clip = no_clip_ok(item, m.center, m.radius);
                vis.back().is_id = m.is_id || mat4_is_id(m.world);
                return;
            }
            // A spinning modelled rim: copies turned about the item's x axis, as many as its size on
            // screen asks (the mesh's bounding sphere, widened by its nearest depth). Views without
            // spin_resolve (VR eyes, offscreen buffers, the reflection cube) draw one a sample.
            const int samples = ctx_.gles() ? 1 : ctx_.msaa(); // (the OpenGL ES variant has no sample masks)
            const Vec3 c = m.center;
            const float r = m.radius;
            const float cw = view_proj.at(3, 0) * c.x + view_proj.at(3, 1) * c.y + view_proj.at(3, 2) * c.z +
                             view_proj.at(3, 3);
            const float sx = std::fabs(proj.at(0, 0)), sy = std::fabs(proj.at(1, 1));
            const bool in_front = cw - r > 1e-3f;
            const float radius_px = in_front ? r * sx / cw * spin_px_ : 0.0f;
            const float spread_px = radius_px * std::fabs(item.spin_turn);
            const float gap = item.spin_copy_gap > 0 ? item.spin_copy_gap : opt.spin_copy_gap;
            const int most = item.spin_copy_most > 0 ? std::max(item.spin_copy_most, samples) : 64;
            const int n = spin_px_ > 0 ? std::max(std::min(spin_copy_count(spread_px, radius_px, samples, gap), most),
                                                  item.spin_copy_least)
                                       : samples;
            const int cells = std::max(n / samples, 1);
            vis.push_back({&item, &mesh, m.world, m.dist, m.scale, n, cells});
            if (spin_px_ > 0 && in_front) { // (the SpinMask pass has no copies: only mask shapes)
                const Vec3 cc = view_proj.transform_point(c);
                const float rx = 1.1f * r * sx / (cw - r), ry = 1.1f * r * sy / (cw - r);
                SpinRect s{&item, cc.x / cw - rx, cc.y / cw - ry, cc.x / cw + rx, cc.y / cw + ry, spread_px,
                           spin_copy_period(cells)};
                if (!spin_rects_.empty() && spin_rects_.back().item == &item) {
                    SpinRect& u = spin_rects_.back(); // another mesh of the same rim
                    u.x0 = std::min(u.x0, s.x0), u.y0 = std::min(u.y0, s.y0);
                    u.x1 = std::max(u.x1, s.x1), u.y1 = std::max(u.y1, s.y1);
                    u.spread_px = std::max(u.spread_px, s.spread_px), u.period = std::max(u.period, s.period);
                } else {
                    spin_rects_.push_back(s);
                }
            }
        });
    }

    // A draw waits until the next one: while nothing changes in between (pipeline, buffers,
    // uniforms, textures) and the next primitive's indices continue its own in the same mesh,
    // the two are one draw. State is only set when it differs from what the pass has, and any
    // change sends the waiting draw first.
    struct PendingDraw {
        u32 first = 0, count = 0;
        s32 vertex_offset = 0;
        u32 instances = 1;
    } pending;
    auto flush = [&] {
        if (pending.count == 0) return;
        enc.draw(pending.count, pending.instances, pending.first, pending.vertex_offset);
        ++stats_.draw_calls;
        pending.count = 0;
    };
    // Counts the changes of what draw_prim_one sets for a primitive (the pipeline and stencil reference, the samplers,
    // the lighting and fragment blocks): while it stands, the pass has what the last primitive drawn set (last_prim).
    u32 state_serial = 1;
    SDL_GPUGraphicsPipeline* bound = nullptr;
    u64 bound_key_packed = 0;
    bool has_bound_key = false;
    u8 stencil_ref = 1; // (as set at the pass's start)
    bool covered = false; // a pass set the stencil's cover bit (PipelineKey::cover)
    auto bind = [&](const PipelineKey& in) {
        // The off-screen particles' passes take only their own one-sample pipelines (draw_prim_one): of the rest,
        // the depth reset after the backdrop in the depth pass, nothing else (the frame alpha's quads).
        PipelineKey key = in;
        if (osp_pass_ && !key.offscreen) {
            if (osp_pass_ != 1 || !key.depth_reset) return false;
            key.offscreen = 1;
        }
        // A one-sample pass in a multisampled view (one_sample_pass_): its own pipelines, the frame alpha's stencil
        // kept; no sample masks.
        if (one_sample_pass_ && !key.single && !key.offscreen) key.offscreen = 5, key.half_samples = false;
        if (hdr_active_) key.hdr = true;
        const u64 packed = key.pack();
        if (has_bound_key && packed == bound_key_packed) return true; // (bound, its stencil reference set)
        ++state_serial;
        SDL_GPUGraphicsPipeline* p = get_pipeline(key);
        if (!p) return false; // (not drawn; what is bound stays, under its own key)
        if (p != bound) flush(), enc.bind_pipeline(p);
        bound = p;
        bound_key_packed = packed;
        has_bound_key = true;
        const u8 ref = key.stencil == 4 ? 2 : key.stencil == 5 ? 0 : !key.cover ? 1 : key.stencil == 2 || key.stencil == 3 ? 3 : 2;
        if (ctx_.stencil() && (key.stencil || key.cover) && ref != stencil_ref)
            flush(), enc.set_stencil_reference(ref), stencil_ref = ref;
        covered = covered || key.cover;
        return true;
    };
    SDL_GPUTextureSamplerBinding bound_sbs[3]{};
    int sbs_bound_count = 0; // 0 = unbound, 1 = 1-sampler fast pipeline, 3 = 3-sampler pipeline
    auto bind_samplers = [&](const SDL_GPUTextureSamplerBinding (&sbs)[3]) {
        bool same = sbs_bound_count == 3;
        for (int i = 0; i < 3 && same; ++i)
            same = sbs[i].texture == bound_sbs[i].texture && sbs[i].sampler == bound_sbs[i].sampler;
        if (same) return;
        ++state_serial;
        flush();
        enc.bind_samplers(sbs, 3);
        std::copy(std::begin(sbs), std::end(sbs), bound_sbs);
        sbs_bound_count = 3;
    };
    auto bind_sampler0 = [&](const SDL_GPUTextureSamplerBinding& sb) {
        if (sbs_bound_count == 1 && sb.texture == bound_sbs[0].texture && sb.sampler == bound_sbs[0].sampler) return;
        ++state_serial;
        flush();
        enc.bind_samplers(&sb, 1);
        bound_sbs[0] = sb;
        sbs_bound_count = 1;
    };
    VertexLighting pushed_vl{};
    bool vl_pushed = false;
    auto push_lighting = [&](const VertexLighting& vl) {
        if (vl_pushed && std::memcmp(&vl, &pushed_vl, sizeof(vl)) == 0) return;
        ++state_serial;
        flush();
        enc.push_vertex_uniforms(1, &vl, sizeof(vl));
        pushed_vl = vl, vl_pushed = true;
    };
    FragmentUniforms pushed_fu{};
    FastFragmentUniforms pushed_ffu{};
    int fu_kind = 0; // 0 = none, 1 = fast, 2 = fast with uv_region, 3 = full
    auto push_fragment = [&](const FragmentUniforms& u) {
        if (fu_kind == 3 && std::memcmp(&u, &pushed_fu, sizeof(u)) == 0) return;
        ++state_serial;
        flush();
        enc.push_fragment_uniforms(0, &u, sizeof(u));
        pushed_fu = u, fu_kind = 3;
    };
    auto push_fast_fragment = [&](const FastFragmentUniforms& u, bool with_uvr) {
        const int kind = with_uvr ? 2 : 1;
        const size_t sz = with_uvr ? 80 : 48;
        if (fu_kind == kind && std::memcmp(&u, &pushed_ffu, sz) == 0) return;
        ++state_serial;
        flush();
        enc.push_fragment_uniforms(0, &u, u32(sz));
        std::memcpy(&pushed_ffu, &u, sz);
        fu_kind = kind;
    };
    const GpuModel* bound_model = nullptr;
    // The wet road over its mask alone (PassEncoder::wet_one_pass: the PS Vita unless GT3R_WET_ONE_PASS=0): with the
    // frame alpha's clear, the mask and the composite all there (race/wet_road.cpp's three items), neither quad over the
    // screen is drawn. The mask writes its weights into the frame alpha as it does, and in the composite's place its
    // triangles are drawn again (wet_prims), blending the composite's picture, read at the pixel, by the frame alpha
    // (set_wet around them: the encoder's program, its fragment block and samplers set anew on either side). Where the
    // mask did not draw, the frame alpha is then what the scenery left, not nothing, and on the mask nothing, not its
    // weight: no pass after the composite reads it before writing it.
    //   Why: the two screen quads are a blended screen each and the composite's texture reads on a tiler; on the device
    // about 1-2 ms of paris_rally's main view (18.2-20.7 against 20.4-21.4 ms; docs/VITA.md).
    const DrawItem* wet_comp = nullptr;
    struct WetPrim {
        const Visible* v;
        const scene::Primitive* p;
        int half;
        u8 pre_flags;
    };
    std::vector<WetPrim> wet_prims;
    bool wet_done = false;
    std::function<void(const WetPrim&)> wet_again;
    if (enc.wet_one_pass() && !osp_pass_ && which != Items::SpinMask && !opt.transmission && opt.clear[3] >= 1.0f) {
        bool clear = false, mask = false;
        for (const DrawItem& it : items) {
            clear = clear || it.wet_stencil == 1, mask = mask || it.wet_stencil == 2;
            if (it.wet_stencil == 3 && it.texture && it.dest_alpha_blend) wet_comp = &it;
        }
        if (!clear || !mask) wet_comp = nullptr;
    }
    bool wet_on = false;
    auto set_wet = [&](bool on) {
        if (on == wet_on) return;
        ++state_serial;
        flush();
        wet_on = on;
        enc.set_wet(on ? wet_comp->texture : nullptr, ctx_.sampler(true, true, true), wet_comp->wet_color, wet_comp->wet_uv);
        fu_kind = 0, sbs_bound_count = 0;
    };
    const Visible* pushed = nullptr;
    bool pushed_lines = false;
    VertexUniforms pushed_vu{};
    bool vu_pushed = false;
    bool vu_last_id = false;
    float vu_last_near = -1.0f, vu_last_far = -1.0f;
    Mat4 cached_world{};
    Mat4 cached_nm{};
    bool cached_world_valid = false;
    auto use_mesh = [&](const Visible& v, bool lines) {
        const GpuModel* model = v.item->model;
        if (model != bound_model) {
            flush();
            enc.bind_buffers(model->vertex_buffer(), model->index_buffer(), model->index_element_size());
            bound_model = model;
        }
        if (pushed == &v && pushed_lines == lines) return;
        const bool is_id = v.is_id;
        const float near_g = (guard_on_ && v.item->guard_band && !lines) ? opt.guard_near / clip_scale(*v.item) : 0.0f;
        const float far_c = !lines ? item_far(*v.item, opt) : 0.0f;
        if (is_id && !lines && v.copies == 0 && vu_pushed && vu_last_id && vu_last_near == near_g && vu_last_far == far_c) {
            pushed = &v;
            pushed_lines = false;
            return;
        }
        Mat4 mvp = is_id ? (lines ? line_view_proj : view_proj) : ((lines ? line_view_proj : view_proj) * v.world);
        Mat4 nm;
        if (is_id) {
            nm = Mat4::identity();
        } else if (cached_world_valid && std::memcmp(v.world.m.data(), cached_world.m.data(), sizeof(v.world.m)) == 0) {
            nm = cached_nm;
        } else {
            nm = normal_matrix_3x3(v.world);
            cached_world = v.world, cached_nm = nm, cached_world_valid = true;
        }
        VertexUniforms vu{};
        std::copy(mvp.m.begin(), mvp.m.end(), vu.mvp);
        std::copy(v.world.m.begin(), v.world.m.end(), vu.model);
        std::copy(nm.m.begin(), nm.m.end(), vu.normal_mat);
        for (int i = 0; i < 4; ++i) vu.view_z[i] = view.at(2, i);
        vu.fog[0] = opt.fog_start, vu.fog[1] = opt.fog_max, vu.fog[2] = opt.fog_gt3 ? 1.0f : 0.0f;
        if (v.copies > 0) { // the item's x axis through its origin, in the mesh's frame
            const Mat4 to_mesh = affine_inverse(v.mesh->transform);
            const Vec3 o = to_mesh.transform_point({0, 0, 0}), a = normalize(to_mesh.transform_point({1, 0, 0}) - o);
            vu.spin_axis[0] = a.x, vu.spin_axis[1] = a.y, vu.spin_axis[2] = a.z;
            vu.spin_axis[3] = v.item->spin_turn / float(v.copies);
            vu.spin_pivot[0] = o.x, vu.spin_pivot[1] = o.y, vu.spin_pivot[2] = o.z;
        }
        // GT3's near plane in the item's eye space (the backdrop's modelview scale: s x the depth).
        vu.fog[3] = near_g;
        vu.far_clip[0] = far_c; // (GT3's far plane)
        if (!vu_pushed || std::memcmp(&vu, &pushed_vu, sizeof(vu)) != 0) {
            flush();
            enc.push_vertex_uniforms(0, &vu, sizeof(vu));
            pushed_vu = vu, vu_pushed = true;
        }
        vu_last_id = is_id && !lines && v.copies == 0;
        vu_last_near = near_g;
        vu_last_far = far_c;
        pushed = &v;
        pushed_lines = lines;
    };
    // half: kAlphaFailBlend primitives are drawn in two halves: 1 = fragments passing the
    // alpha test (with depth write, in the opaque phase), 2 = the failing ones (blended,
    // no depth write, in the blended phase). 0 = whole primitive. Car reflections over a
    // cut-out (hole_split) too: 3 = the cut-out's hole, in the opaque phase, 4 = the rest.
    // Per-vertex lighting off until a primitive needs it (slot 1 of the vertex uniforms).
    sync_pipeline_cache();
    const Vec3 opt_light_dir = normalize(opt.light_dir);
    // The lights' directions (and the fills' on flags), once per encode: items without lights of their own take them.
    float def_light_dir[4] = {opt_light_dir.x, opt_light_dir.y, opt_light_dir.z, 0.0f};
    float def_fill_dir[3][4]{};
    for (int k = 0; k < 3; ++k) {
        for (int i = 0; i < 3; ++i) def_fill_dir[k][i] = opt.fill_dir[k][i];
        def_fill_dir[k][3] = (k < opt.fill_count) ? 1.0f : 0.0f;
    }
    push_lighting(VertexLighting{});
    bool vl_on = false;
    const bool spin_mask = which == Items::SpinMask;
    // half 6: the second draw of a scene::kFrameAlpha pass whose alpha reaches the full 0x80 on some of
    // its fragments: those set the stencil's full bit, nothing else (draw_prim). In a picture over a transparent
    // clear, a glass's (blended as coverage): its cover bit. 7 and 8: a glass's coverage again at the end
    // (PipelineKey::cover_alpha), where nothing covers the picture.
    // The alpha test of primitive pi (p) can never fail at `aref`: its texels' least alpha times its vertices' is above it.
    auto alpha_always_passes_of = [&](const Visible& v, int texture, size_t pi, float aref) {
        u8 tex_min = 255;
        if (texture >= 0) {
            const GpuModel::TextureInfo& ti = v.item->model->textures()[size_t(texture)];
            if (ti.has_texture())
                tex_min = (!ti.dynamic && pi < v.mesh->primitive_tex_min_alpha.size()) ? v.mesh->primitive_tex_min_alpha[pi]
                                                                                        : ti.min_alpha;
        }
        const u8 vert_min = pi < v.mesh->primitive_min_alpha.size() ? v.mesh->primitive_min_alpha[pi] : u8(0);
        // Every texel and vertex at the full 0x80: above any reference under it, whatever the margin below (GS AFAIL's
        // passes test against 0x80 less half a step). With GpuModel's tighter proof alone (the PS Vita).
        if (tex_min == 255 && vert_min == 255 && aref < 1.0f && tight_proof) return true;
        return (float(tex_min) * float(vert_min)) * (1.0f / 65025.0f) > aref + 0.004f;
    };
    auto alpha_always_passes = [&](const Visible& v, const scene::Primitive& p, size_t pi, float aref) {
        return alpha_always_passes_of(v, p.texture, pi, aref);
    };
    // Whether none of primitive pi's triangles is clipped at the guard band or GT3's far plane (PipelineKey::no_discard):
    // as the sort found it (pre_flags), the mesh's own answer, the guard band's listing (`clip_it`: its range there), or
    // its sphere before the far plane.
    auto prim_unclipped = [&](const Visible& v, size_t pi, u8 pre_flags, bool guard, const ClipRange*& clip_it) {
        if (pre_flags & 1u) return (pre_flags & 2u) != 0;
        if (v.no_clip) return true;
        if (guard && !v.item->late && v.item->model->geometry()) {
            clip_it = clipped(v.item, v.mesh, pi);
            return clip_it == nullptr;
        }
        if (!guard && pi < v.mesh->primitive_spheres.size()) {
            const float far = item_far(*v.item, opt);
            if (far <= 0) return true;
            if (clip_scale(*v.item) == 1.0f || tight_proof) { // (as no_clip_ok)
                const GpuModel::MeshInfo::Sphere& ps = v.mesh->primitive_spheres[pi];
                const Vec3 c = v.is_id ? ps.center : v.world.transform_point(ps.center);
                const float w = view_proj.at(3, 0) * c.x + view_proj.at(3, 1) * c.y +
                                view_proj.at(3, 2) * c.z + view_proj.at(3, 3);
                if (w + ps.radius * v.scale < far) return true;
            }
        }
        return false;
    };
    // The last primitive draw_prim_one drew, with what it found: a primitive of the same item, pass (half) and state
    // (GpuModel::MeshInfo::primitive_state: every field of scene::Primitive but its indices) whose own tests answer the
    // same, while the pass still has what that one set (state_serial), has nothing to work out or set: its indices and
    // its clipped pieces are drawn, as the whole of draw_prim_one would.
    struct LastPrim {
        const DrawItem* item = nullptr;
        u32 state = 0;  // 0: none
        u32 serial = 0; // state_serial once its state was set
        int half = 0;
        u8 pre_flags = 0;
        bool unclipped = false;  // prim_unclipped's answer
        bool alpha_test = false; // the alpha test left on
        bool elision = false;    // alpha_always_passes was asked (at aref): a primitive's own answer
        bool clips = false;      // its clipped pieces follow its draw (draw_clipped)
        bool guard = false;
        float aref = 0;
        PipelineKey key;
    } last_prim;
    bool prim_queued = false; // draw_prim_one drew its primitive (set there; the buckets ask)
    // The depth slice the draws are in (the backdrop's runs, below: PassEncoder::depth_slices), set on the pass when the
    // next draw unit is made: the viewport is the only state of the pass that outlasts a draw unit without belonging to
    // one, so a part of a scene (View3D::part_unit: the PS Vita's scenes in several lists) sets it with its first unit.
    int slice_now = view3d_internal::kBackdropSlices, slice_set = view3d_internal::kBackdropSlices;
    // A draw unit: whether it is drawn (always, but in a part of a scene: those of the part alone).
    auto draw_unit = [&] {
        if (!part_unit()) return false;
        if (slice_set != slice_now) flush(), enc.set_depth_slice(slice_now), slice_set = slice_now;
        return true;
    };
    auto draw_prim_one = [&](const Visible& v, const scene::Primitive& p, int half, u8 pre_flags = 0) {
        if (p.index_count == 0) return;
        if (wet_comp && v.item->wet_stencil) { // (the wet road over its mask alone: above)
            if (v.item->wet_stencil == 1) return;
            if (v.item->wet_stencil == 3) {
                if (wet_done) return;
                wet_done = true;
                if (!draw_unit()) return; // (one unit: the mask's triangles again, between set_wet's two)
                set_wet(true);
                for (size_t k = 0; k < wet_prims.size(); ++k) wet_again(wet_prims[k]);
                set_wet(false);
                return;
            }
            if (!wet_on) wet_prims.push_back({&v, &p, half, pre_flags});
        }
        if (!wet_on && !draw_unit()) return; // (wet_on: within the composite's unit)
        const size_t pi = size_t(&p - v.mesh->primitives.data());
        const GpuModel* model = v.item->model;
        PipelineKey key;
        bool guard = false;
        const ClipRange* clip_it = nullptr;
        // The primitive's indices: onto the pending draw when they follow its own, else a new one.
        auto queue = [&] {
            const u32 first = v.mesh->index_offset + p.first_index;
            const s32 voff = model->draw_vertex_offset(*v.mesh);
            const u32 instances = u32(std::max(v.copies, 1));
            if (pending.count > 0 && pending.first + pending.count == first &&
                pending.vertex_offset == voff && pending.instances == instances)
                pending.count += p.index_count;
            else {
                flush();
                pending = {first, p.index_count, voff, instances};
            }
            stats_.triangles += p.index_count / 3 * instances;
            prim_queued = true;
        };
        // The triangles GT3 clips at the guard band: their pieces (upload_clipped), in place of the
        // ones the draw leaves out (model.vert).
        auto draw_clipped = [&] {
            if (!guard || clip_meshes_.empty()) return;
            const ClipRange* const it = clip_it ? clip_it : clipped(v.item, v.mesh, pi);
            if (!it || it->count == 0) return;
            PipelineKey clip_key = key;
            clip_key.clipped = true;
            clip_key.no_discard = false;
            clip_key.env_refl = false;
            if (!bind(clip_key)) return;
            flush();
            enc.bind_buffers(clip_.vb, clip_.ib, SDL_GPU_INDEXELEMENTSIZE_32BIT);
            bound_model = nullptr; // the next mesh binds its own buffers again
            enc.draw(it->count, 1, it->first, 0);
            ++stats_.draw_calls;
        };
        // GS AFAIL RGB_ONLY's halves of a pass none of whose fragments pass the alpha test (scene::kAlphaNeverPasses,
        // GpuModel's proof from the texels and the vertices it was built with): no passing half, and the failing one
        // below without its test. Not with the item's own texture or alpha above 1, a wheel's blur or a texture changed
        // since (GpuModel::TextureInfo::dynamic): the two halves then, as without the proof.
        // GT3R_AFAIL_JOIN=1 (a trial, off by default): every such pair as one blended draw, unproven. The two halves
        // blend the same colour, so it is the same picture but for the depth the passing texels no longer write: what
        // is drawn later behind them shows over them.
        static const bool join_halves = [] { const char* e = std::getenv("GT3R_AFAIL_JOIN"); return e && *e == '1'; }();
        const bool never_passes = (half == 1 || half == 2) && !v.item->texture && !v.item->wheel_blur && v.item->alpha <= 1.0f &&
                                  ((join_halves && !(p.flags & scene::kFrameAlpha)) ||
                                   ((p.flags & scene::kAlphaNeverPasses) && p.texture >= 0 && !model->textures()[size_t(p.texture)].dynamic));
        if (never_passes && half == 1) return;
        const u32 prim_state = v.copies == 0 && pi < v.mesh->primitive_state.size() ? v.mesh->primitive_state[pi] : 0;
        if (prim_state && prim_state == last_prim.state && v.item == last_prim.item && half == last_prim.half &&
            pre_flags == last_prim.pre_flags && state_serial == last_prim.serial) {
            guard = last_prim.guard;
            const bool unclipped = prim_unclipped(v, pi, pre_flags, guard, clip_it);
            bool alpha_test = last_prim.alpha_test;
            if (last_prim.elision) {
                alpha_test = !alpha_always_passes(v, p, pi, last_prim.aref);
                if (!alpha_test && half == 2) return; // (as below)
            }
            if (unclipped == last_prim.unclipped && alpha_test == last_prim.alpha_test) {
                key = last_prim.key;
                use_mesh(v, false);
                queue();
                if (last_prim.clips) draw_clipped();
                return;
            }
            clip_it = nullptr;
        }
        bool elision = false;
        float elision_ref = 0;
        // Before the draw of a primitive whose state is set: kept for the next one (last_prim).
        auto keep = [&](bool unclipped, bool alpha_test, bool clips) {
            last_prim.item = v.item, last_prim.state = prim_state, last_prim.serial = state_serial, last_prim.half = half;
            last_prim.pre_flags = pre_flags, last_prim.unclipped = unclipped, last_prim.alpha_test = alpha_test;
            last_prim.elision = elision, last_prim.clips = clips, last_prim.guard = guard, last_prim.aref = elision_ref;
            last_prim.key = key;
        };
        if (v.item->hide_glass && (p.flags & scene::kGlass)) return;
        // The mask: what covers the picture (not the depth-only, alpha-only or added passes).
        if (spin_mask && (p.flags & (scene::kDepthOnly | scene::kAlphaOnly | scene::kAdditive | scene::kMultiplyDest)))
            return;
        bool background = v.item->background;
        key.blend = (p.flags & scene::kMultiplyDest) ? BlendMode::MultiplyDest
                    : (p.flags & scene::kAdditive)   ? BlendMode::Additive
                    : (p.flags & scene::kAlphaBlend) ? BlendMode::Alpha
                                                     : BlendMode::Opaque;
        key.cull = opt.cull                                                  ? *opt.cull
                   : (p.flags & scene::kDoubleSided) && !v.item->single_sided ? CullMode::None
                                                                               : CullMode::Back;
        if (opt.mirrored && key.cull != CullMode::None)
            key.cull = key.cull == CullMode::Back ? CullMode::Front : CullMode::Back;
        key.depth_write = !(p.flags & scene::kNoDepthWrite) && !background && half != 2;
        key.depth_bias = (p.flags & scene::kCoplanarOverlay) != 0;
        key.coverage = opt.clear[3] < 1.0f || opt.transmission;
        // A car on the frame alpha in a picture over a transparent clear or a transmission picture (a showroom's): its
        // passes on the frame alpha as in a race, its glass's alpha blended as coverage/transmission, and the stencil's
        // cover bit where it covers the picture (afterwards alpha 1, or 0 for transmission, there: View3D's cover pass).
        const bool cover_fa = (p.flags & scene::kFrameAlpha) && ctx_.stencil() &&
                              (opt.clear[3] < 1.0f || opt.transmission) && !spin_mask;
        if (cover_fa && !((p.flags & scene::kAlphaBlend) && !(p.flags & scene::kAdditive))) key.coverage = false;
        key.spin_copy = v.copies > 0;
        key.plain = !v.item->wheel_blur && !key.spin_copy && plain_pass(*v.item, p, opt);
        key.gs_filter = key.plain && v.item->texture && v.item->gs_bilinear;
        key.fx = v.item->wheel_blur != 0 || (v.item->gs_bilinear && !key.gs_filter);
        bool faded = v.item->alpha < 1.0f;
        if (faded && key.blend == BlendMode::Opaque) key.blend = BlendMode::Alpha;
        if (v.item->dest_alpha_blend && key.blend != BlendMode::Opaque)
            key.blend = v.item->dest_alpha_blend == 1 ? BlendMode::DestAlphaLerp : BlendMode::DestAlphaAdd;
        if (p.flags & scene::kDepthOnly) {
            key.blend = BlendMode::Opaque, key.depth_only = true;
        } else if (p.flags & scene::kAlphaOnly) {
            if (!v.item->frame_alpha && (!(p.flags & scene::kFrameAlpha) || key.coverage)) return;
            key.blend = BlendMode::Opaque, key.alpha = AlphaWrite::Only;
            frame_alpha_written_ = true;
        } else if ((v.item->frame_alpha || (p.flags & scene::kFrameAlpha)) && !key.coverage) {
            if ((p.flags & scene::kAdditive) && (p.flags & scene::kDestAlphaAdd)) {
                key.blend = BlendMode::DestAlphaAdd; // GS ALPHA 0x58: Cs * Ad + Cd
                // (a car's pass writes its own alpha: a reflection leaves 0x80; the road sheen keeps it)
                if ((p.flags & scene::kFrameAlpha) && !(p.flags & scene::kKeepAlpha) && !cover_fa) key.alpha = AlphaWrite::Write;
            } else if (!(p.flags & scene::kKeepAlpha)) key.alpha = AlphaWrite::Write;
            frame_alpha_written_ = frame_alpha_written_ || key.alpha != AlphaWrite::Keep;
        }
        // The failing fragments of a pass with GS TEST.AFAIL RGB_ONLY (half 2) leave the frame alpha. (A car's passes;
        // with the tighter proofs, the PS Vita, every item's, as the GS: the half is then one of the blended passes
        // Gpu3D draws without a discard.)
        if (half == 2 && ((p.flags & scene::kFrameAlpha) || tight_proof)) key.alpha = AlphaWrite::Keep;
        // The frame alpha's full 0x80 in the stencil (PipelineKey::stencil): set by the passes that write
        // it, cleared by those writing less, and tested by the passes with GS TEST.DATE (DATM 0).
        // (In a picture over a transparent clear a reflection keeps the alpha, the glass's coverage, but tests and
        // sets the stencil as one that writes it.)
        if ((p.flags & scene::kFrameAlpha) && ctx_.stencil() && (key.alpha != AlphaWrite::Keep || (cover_fa && (p.flags & scene::kDestAlphaAdd) && !(p.flags & scene::kKeepAlpha))))
            key.stencil = (p.flags & scene::kDestAlphaTest) ? 3 : (p.flags & scene::kFullAlphaAll) ? 2 : 1;
        // In a picture over a transparent clear the frame alpha weighs the reflections as in a race, and the stencil's
        // cover bit keeps where the car covers the picture: set by the opaque colour passes (their frame alpha masked
        // off, too) and by a glass's fragments at full alpha. Not by an alpha-only pass: that alpha is the reflections'
        // weight, not what covers (a glass's coverage is laid again at the end, halves 7 and 8).
        const bool glass = cover_fa && key.blend == BlendMode::Alpha && key.coverage && !key.depth_only;
        if (glass && opt.transmission && half == 0 && !(p.flags & scene::kKeepAlpha)) {
            key.alpha = AlphaWrite::Write;
            key.stencil = (p.flags & scene::kDestAlphaTest) ? 3 : (p.flags & scene::kFullAlphaAll) ? 2 : 1;
        }
        if (half == 6) {
            if (key.stencil != 1 && !glass) return;
            key.stencil = key.stencil == 1 ? 2 : 0, key.depth_only = true, key.depth_write = false, key.blend = BlendMode::Opaque;
            key.alpha = AlphaWrite::Keep, key.plain = key.gs_filter = false;
        }
        key.cover = half == 6 ? glass : glass ? (p.flags & scene::kFullAlphaAll) != 0 : cover_fa && key.blend == BlendMode::Opaque && !key.depth_only && key.alpha != AlphaWrite::Only;
        if (half == 7 || half == 8) {
            if (!glass) return;
            key.depth_write = false, key.stencil = 5, key.cover = false, key.cover_alpha = u8(half - 6);
        }
        key.transmission = opt.transmission && !key.depth_only && !(glass && (half == 0 || half == 2));
        // DrawItem::half_samples: every pass of the item (its depth-only ones too) in model.frag's HALF_SAMPLES
        // variant, which covers the plain and rare sampling paths; without sample masks the fade's dither instead.
        const bool half_samples = v.item->half_samples && !spin_mask && !key.spin_copy && !key.single && ctx_.half_samples();
        if (half_samples) key.half_samples = true, key.plain = key.gs_filter = key.fx = false;
        // The mask's shapes are no copies (one instance, spin_axis.w 0: model.vert turns them by
        // nothing), but take the copies' mask pipeline: no cells, so spin_copy_samples writes every
        // sample (gl_SampleMask -1) and the blend leaves black wherever a shape is.
        if (spin_mask) {
            const CullMode cull = key.cull;
            key = PipelineKey{};
            key.cull = cull, key.depth_write = false, key.spin_copy = key.spin_mask = true;
        }
        if (half == 5) { // the depth pre-pass (DrawItem::depth_prepass)
            const CullMode cull = key.cull;
            key = PipelineKey{};
            key.cull = cull, key.depth_write = true, key.depth_only = key.prepass = true;
        }
        // The off-screen particles' passes (encode_offscreen_particles): the scene's depth from every pass that writes it,
        // blended or not (the car glass writes its depth as the view's own pass does: what lies behind it stays hidden),
        // then the particles' colour and transmittance, tested against it. One sample, no frame alpha, stencil or coverage.
        // The late items' colour passes taken off screen: those alpha-blended or added; the view's own late pass
        // (osp_rest_) draws the rest.
        const bool own_pass = spin_mask || key.spin_copy || key.alpha == AlphaWrite::Only || half == 2 || half == 4 || half >= 6;
        const bool off_screen = !own_pass && (key.blend == BlendMode::Alpha || key.blend == BlendMode::Additive);
        if (osp_rest_ && off_screen) return;
        if (osp_pass_) {
            if (own_pass) return;
            if (osp_pass_ == 1 ? !key.depth_write : !off_screen || (osp_pass_ == 3 && key.blend == BlendMode::Additive))
                return;
            key.alpha = AlphaWrite::Keep, key.stencil = 0, key.cover = false, key.cover_alpha = 0;
            key.coverage = key.transmission = key.half_samples = false;
            if (osp_pass_ > 1) key.depth_write = false;
            if (osp_pass_ == 1) key.blend = BlendMode::Opaque; // (no colour written: one pipeline whatever the blend)
            key.offscreen = u8(osp_pass_);
        }
        // WetRoad stencil masking (1: alpha-zero clear + clear bit 0, 2: mask sets bit 0, 3: composite tests bit 0 == 1).
        if (v.item->wet_stencil && !osp_pass_ && !spin_mask && !opt.transmission && opt.clear[3] >= 1.0f) {
            if (v.item->wet_stencil == 1 && key.alpha == AlphaWrite::Only) key.alpha_zero = true, key.plain = false;
            if (ctx_.stencil())
                key.stencil = v.item->wet_stencil == 1 ? 1 : v.item->wet_stencil == 2 ? 2 : 6;
        }
        // (The wet road's composite over its mask: the mask's triangles blend by the frame alpha they wrote.)
        if (wet_on && key.alpha == AlphaWrite::Only)
            key.blend = wet_comp->dest_alpha_blend == 1 ? BlendMode::DestAlphaLerp : BlendMode::DestAlphaAdd, key.alpha = AlphaWrite::Keep;
        // HDR draws use the full model.frag so PLAIN stays free of the HDR lamp-glow path (and dead varyings).
        if (hdr_active_ && !key.gs_filter) key.plain = false;
        guard = guard_on_ && v.item->guard_band;
        // Per-primitive clip check: if the mesh touched the guard band, upload_clipped already marked
        // every primitive with any visible vertex outside the guard band (clipped()).
        const bool prim_no_clip = prim_unclipped(v, pi, pre_flags, guard, clip_it);
        const bool textured_p =
            v.item->texture || (p.texture >= 0 && model->textures()[size_t(p.texture)].has_texture());
        const bool blended_p = key.blend != BlendMode::Opaque;
        const bool vertex_env_p = v.item->sphere_map && (p.flags & scene::kEnvironmentMap) && textured_p && p.env_kind != 0;
        // Opaque-texture alpha-test elision: when min_tex_alpha * min_vert_alpha is guaranteed above
        // alpha_ref, the alpha test can never fail (restores Early-Z/LRZ and skips dead half==2 draws).
        bool alpha_test_active = (pre_flags & 1u) ? ((pre_flags & 4u) != 0) : ((p.flags & scene::kAlphaTest) != 0);
        if (never_passes) alpha_test_active = false; // (the failing half: every fragment)
        if (!(pre_flags & 1u) && alpha_test_active && v.item->alpha >= 1.0f && !v.item->wheel_blur && !v.item->texture && !vertex_env_p &&
            half != 6) {
            const float aref = p.alpha_ref >= 0 ? p.alpha_ref : blended_p ? opt.blend_alpha_ref : opt.alpha_ref;
            elision = true, elision_ref = aref;
            if (alpha_always_passes(v, p, pi, aref)) {
                if (half == 2) return; // kAlphaFailBlend failing pass can never draw a pixel
                alpha_test_active = false;
            }
        }
        // Off-screen particle depth pass (osp_pass_ == 1): non-discard draws use depth_only + no_discard
        // (vs_depth_ + fs_no_color_, zero samplers, zero fragment UBOs).
        if (osp_pass_ == 1 && !key.clipped && !key.spin_copy && !key.half_samples &&
            prim_no_clip && v.item->fade >= 1.0f && !alpha_test_active && half == 0) {
            key.depth_only = true;
            key.plain = key.fast_plain = key.fast_uvr = key.fx = key.gs_filter = false;
        }
        if (key.depth_only && !key.prepass && !key.clipped && !key.spin_copy && !key.half_samples &&
            prim_no_clip && v.item->fade >= 1.0f && !alpha_test_active && half == 0)
            key.no_discard = true;
        if (key.plain && !key.clipped && !key.fx && !key.gs_filter && !key.spin_copy && !key.half_samples &&
            !key.depth_only && !key.depth_reset && !hdr_active_ && key.alpha != AlphaWrite::Only && !key.alpha_fill &&
            !key.alpha_zero && prim_no_clip && v.item->fade >= 1.0f && !alpha_test_active && half <= 1)
            key.no_discard = true;
        // With the tighter proofs (the PS Vita) also: the failing half of a pass none of whose fragments pass
        // (never_passes: every fragment, untested). It has no pixel to drop, and is not one of the blended passes that
        // Gpu3D draws without a discard (it writes the alpha). (Not a pass that writes the frame alpha alone: the
        // opaque programs' alpha is not its texels'.)
        if (tight_proof && key.alpha != AlphaWrite::Only && key.plain && !key.clipped && !key.fx && !key.gs_filter && !key.spin_copy && !key.half_samples &&
            !key.depth_only && !key.depth_reset && !hdr_active_ && !key.alpha_fill && !key.alpha_zero && prim_no_clip &&
            v.item->fade >= 1.0f && !alpha_test_active && (half <= 1 || (half == 2 && never_passes)))
            key.no_discard = true;
        // kAdditive | kEnvironmentMap: car reflection pass when kUnlit is set or nothing is
        // bound (the PS2 binds the env map at run time; a bound texture only supplies the
        // per-pixel reflectivity in its alpha).
        const bool env_add = (p.flags & scene::kAdditive) && (p.flags & scene::kEnvironmentMap);
        const bool reflection = env_add && ((p.flags & scene::kUnlit) || !textured_p);
        // The course road sheen: GT3's specular-only VU program (scene::Material::specular_local).
        const bool sheen = p.material.valid && p.material.specular_local && !(p.flags & scene::kUnlit);
        // Transparent pictures (composited over the 2D frame): opaque primitives cover fully,
        // whatever their texel alpha (which is reflectivity there).
        // A cut-out on the frame alpha that writes 0x80 on every fragment (scene::kFullAlphaAll): 1, not its filtered
        // edges' lower alpha (a reflection after it would be weaker along them, a dark line round the cut).
        const bool full_cut = (p.flags & (scene::kFrameAlpha | scene::kAlphaTest | scene::kFullAlphaAll)) ==
                                  (scene::kFrameAlpha | scene::kAlphaTest | scene::kFullAlphaAll) &&
                              key.alpha == AlphaWrite::Write && !blended_p;
        const bool force_a1 = (((opt.clear[3] < 1.0f && !cover_fa) || full_cut) && !blended_p) ||
                              (key.cover_alpha == 1 && opt.transmission);
        if (!key.depth_only && !key.depth_reset && !key.spin_copy && !key.half_samples && !key.fx && !key.gs_filter &&
            !hdr_active_ && !key.alpha_fill && !key.alpha_zero) {
            if (key.plain) {
                const bool has_uv_region = textured_p && !v.item->texture && !v.item->wheel_blur &&
                                           (p.uv_region[2] > p.uv_region[0] || p.uv_region[3] > p.uv_region[1]);
                const bool tint_id = v.item->alpha == 1.0f && v.item->tint == 1.0f;
                if (!sheen && !force_a1 && tint_id && !opt.quantize_rgb5 && v.item->fade >= 1.0f && half <= 2) {
                    key.fast_plain = true;
                    key.fast_uvr = has_uv_region;
                }
            } else {
                if (reflection && v.item->fade >= 1.0f && !opt.quantize_rgb5 && (!opt.fog || opt.fog_gt3) &&
                    half != 6 && !key.clipped)
                    key.env_refl = true;
            }
        }
        // Alpha-to-coverage for the item's cut-outs (DrawItem::alpha_coverage): with MSAA, opaque, a whole pass (not a
        // split one's halves: GS AFAIL RGB_ONLY's two keep the hard test, each the other's complement), not an
        // accumulation's render (its renders smooth the edges themselves), and only in a multisampled pass (bind's
        // off-screen particles' and one-sample passes have one sample: there the hard test). A frame alpha written takes
        // the covered alpha. On the fast path, or the
        // plain one's slow draws (a node fading in or out of a visibility list, its dither then no coverage, a tint):
        // the same look either way, no step as a fade ends.
        const bool slow_plain = key.plain && !key.fast_plain && !key.clipped && !key.fx && !key.gs_filter && !key.spin_copy &&
                                !key.half_samples && !key.depth_only && !key.depth_reset && !hdr_active_ && !opt.quantize_rgb5 &&
                                !v.item->wheel_blur && !(opt.clear[3] < 1.0f && !cover_fa) &&
                                (p.flags & (scene::kFrameAlpha | scene::kAlphaTest | scene::kFullAlphaAll)) !=
                                    (scene::kFrameAlpha | scene::kAlphaTest | scene::kFullAlphaAll);
        key.alpha_coverage = v.item->alpha_coverage && (key.fast_plain || slow_plain) && alpha_test_active && !blended_p && half == 0 &&
                             key.alpha != AlphaWrite::Only && !key.accum && !key.single && !key.offscreen && !osp_pass_ &&
                             !one_sample_pass_ && ctx_.sample_count() != SDL_GPU_SAMPLECOUNT_1;
        if (!bind(key)) return;
        use_mesh(v, false);
        // Zero-sampler, zero-UBO fast path (no_color_frag / alpha_zero_frag): skips all uniform/sampler work.
        if (key.alpha_zero || key.prepass || (key.depth_only && key.no_discard)) {
            keep(prim_no_clip, alpha_test_active, false);
            queue();
            return;
        }
        SDL_GPUTextureSamplerBinding sb{ctx_.white_texture(), ctx_.sampler(false, false)};
        bool base_only = false; // (sampled without mips: GpuModel::TextureInfo::no_mips)
        u32 tex_w = 1, tex_h = 1;
        if (v.item->texture) {
            sb = {v.item->texture, ctx_.sampler(true, true)};
        } else if (p.texture >= 0) {
            const GpuModel::TextureInfo& t = model->textures()[size_t(p.texture)];
            if (SDL_GPUTexture* tex = model->sampled_texture(size_t(p.texture))) {
                sb = {tex, ctx_.sampler(t.clamp_u || (p.flags & scene::kClampU), t.clamp_v || (p.flags & scene::kClampV),
                                              t.no_mips)};
                tex_w = std::max(t.width, 1u), tex_h = std::max(t.height, 1u);
            }
            base_only = t.no_mips;
        }
        const float base_ref = !alpha_test_active ? -1.0f
                               : p.alpha_ref >= 0 ? p.alpha_ref
                               : blended_p        ? opt.blend_alpha_ref
                                                  : opt.alpha_ref;
        // The picture's scale, on the items before the late ones (picture_multiply_level).
        const bool multiplied = !v.item->late && !spin_mask;
        const int fix = opt.picture_scale != 1.0f && multiplied ? picture_fix(opt.picture_scale) : 128;
        const int pre = multiplied ? std::clamp(v.item->pre_fix, 0, 255) : 128;
        const bool adds = key.blend == BlendMode::Additive || key.blend == BlendMode::DestAlphaAdd;
        float pic_x = 0.0f, pic_y = 0.0f;
        picture_coefficients(pre, fix, adds, pic_x, pic_y);
        // Course environment passes (vertex_env_p): the VU's rows and weights.
        auto put_environment = [&](VertexLighting& vl) {
            // The VU's environment programs read the camera's position in object space
            // through a rigid inverse of the modelview (the backdrop: scale s, so s^2 x camera).
            const float s = v.item->modelview_scale;
            for (int i = 0; i < 3; ++i) vl.eye_dir[i] = s * s * fu.camera_pos[i];
            vl.eye_dir[3] = p.env_kind == 3 ? 4.0f : 3.0f;
            for (int i = 0; i < 3; ++i) vl.env_c0[i] = p.env_c0[i], vl.env_c1[i] = p.env_c1[i];
            vl.env_c0[3] = p.env_alpha[0], vl.env_c1[3] = p.env_alpha[1];
            if (p.env_kind == 2) {
                for (int r = 0; r < 3; ++r)
                    for (int i = 0; i < 3; ++i) vl.env_rows[r][i] = s * rview.at(r, i);
            } else {
                // Kind 3: yawed by 45 (g + 1) degrees about y, g from the sign of the summed
                // components of the op 0x31 point minus the camera, or of the camera's forward
                // (GT3 sums them instead of rotating them; 0 when the sum is positive, else 4).
                Vec3 d = p.env_point ? Vec3{p.env_point_pos[0] - fu.camera_pos[0], p.env_point_pos[1] - fu.camera_pos[1],
                                            p.env_point_pos[2] - fu.camera_pos[2]}
                                     : Vec3{-rview.at(2, 0), -rview.at(2, 1), -rview.at(2, 2)};
                const float g = d.x + d.y + d.z > 0 ? 0.0f : 4.0f;
                const float phi = 0.78539816f * (g + 1.0f), c = std::cos(phi), sn = std::sin(phi);
                const float rows[3][3] = {{c, 0, -sn}, {0, 1, 0}, {sn, 0, c}};
                for (int r = 0; r < 3; ++r)
                    for (int i = 0; i < 3; ++i) vl.env_rows[r][i] = rows[r][i];
                vl.env_pano[0] = 0.875f - (g + 1.0f) / 8.0f;
                vl.env_pano[1] = opt.panorama[0] / 6.0f;
                vl.env_pano[2] = 0.5f + opt.panorama[1];
            }
        };
        // A valid material's colors into `u`'s (FragmentUniforms or VertexLighting), `with_sheen` for the sheen's program.
        auto put_material = [&](auto& u, bool with_sheen) {
            const scene::Material& mt = p.material;
            for (int i = 0; i < 3; ++i) {
                u.mat_ambient[i] = mt.ambient[i], u.mat_diffuse[i] = mt.diffuse[i];
                u.mat_specular[i] = mt.specular[i], u.mat_emission[i] = mt.emission[i] + mt.lamp_emission[i] * v.item->lamp;
            }
            u.mat_ambient[3] = 1.0f;
            u.mat_diffuse[3] = mt.scale;
            // The GS uses the lit colour as is without a texture (255 = 1.0) and as a MODULATE
            // factor with one (0x80 = 1.0): untextured packets show it at 128/255.
            u.mat_emission[3] = textured_p ? 1.0f : 128.0f / 255.0f;
            // GT3's VU kernels quantise the exponent: shininess < 6 -> 4, < 12 -> 8, else 16. The
            // sheen's program is picked from the shininess alone (some course materials have
            // Ms = 0 and a shininess of ~0: p 4, adding nothing).
            const bool spec = mt.specular[0] > 0 || mt.specular[1] > 0 || mt.specular[2] > 0;
            u.mat_specular[3] = !spec && !with_sheen ? 0.0f : mt.shininess < 6 ? 4.0f : mt.shininess < 12 ? 8.0f : 16.0f;
        };
        // Hot fast_plain / fast_uvr path: 1 sampler + FastFragmentUniforms, skipping the FragmentUniforms fill.
        if (key.fast_plain) {
            bind_sampler0(sb);
            const bool unlit_p = (p.flags & scene::kUnlit) != 0;
            const bool vertex_lit = p.material.valid && !unlit_p && !vertex_env_p;
            const bool color_2x = (p.flags & scene::kVertexColor2x) != 0;
            if (vertex_lit || vertex_env_p || color_2x || vl_on) {
                VertexLighting vl{};
                vl.vertex_color[0] = color_2x ? 1.0f : 0.0f;
                if (vertex_env_p) {
                    put_environment(vl);
                } else if (vertex_lit) {
                    for (int i = 0; i < 3; ++i) vl.eye_dir[i] = rview.at(2, i);
                    vl.eye_dir[3] = 1.0f;
                    if (const ItemLights* il = v.item->lights) {
                        for (int k = 0; k < 4; ++k) {
                            const bool on = k < il->count;
                            for (int i = 0; i < 3; ++i) {
                                vl.light_dir[k][i] = on ? il->dir[k][i] : 0.0f;
                                vl.light_diffuse[k][i] = on ? il->diffuse[k][i] * v.item->light_scale[1] : 0.0f;
                                vl.light_specular[k][i] = on ? il->specular[k][i] * v.item->light_scale[2] : 0.0f;
                            }
                            if (k == 0 && !on) vl.light_dir[0][1] = 1.0f;
                            vl.light_dir[k][3] = k == 0 ? 1.0f : (on ? 1.0f : 0.0f);
                        }
                        for (int i = 0; i < 3; ++i) vl.light_ambient[i] = il->ambient[i] * v.item->light_scale[0];
                    } else {
                        const float ls0 = v.item->light_scale[0], ls1 = v.item->light_scale[1], ls2 = v.item->light_scale[2];
                        for (int i = 0; i < 3; ++i) {
                            vl.light_ambient[i] = opt.light_ambient[i] * ls0;
                            vl.light_dir[0][i] = def_light_dir[i];
                            vl.light_diffuse[0][i] = opt.light_diffuse[i] * ls1;
                            vl.light_specular[0][i] = opt.light_specular[i] * ls2;
                        }
                        vl.light_dir[0][3] = 1.0f;
                        for (int k = 0; k < 3; ++k) {
                            for (int i = 0; i < 3; ++i) {
                                vl.light_dir[k + 1][i] = def_fill_dir[k][i];
                                vl.light_diffuse[k + 1][i] = opt.fill_diffuse[k][i] * ls1;
                                vl.light_specular[k + 1][i] = opt.fill_specular[k][i] * ls2;
                            }
                            vl.light_dir[k + 1][3] = def_fill_dir[k][3];
                        }
                    }
                    put_material(vl, false);
                }
                push_lighting(vl);
                vl_on = vertex_lit || vertex_env_p || color_2x;
            }
            FastFragmentUniforms ffu{};
            ffu.params[0] = base_ref;
            if (half == 2 && ffu.params[0] >= 0) ffu.params[0] += 2.0f;
            if (key.alpha_coverage && ffu.params[0] >= 0) // (model.frag: no discard, the coverage by the alpha and the view's samples)
                ffu.params[0] += 4.0f, ffu.params[3] = float(1 << int(ctx_.sample_count()));
            ffu.params[1] = (unlit_p || vertex_env_p) ? 1.0f : 0.0f;
            ffu.params[2] = guard ? 1.0f : 0.0f;
            const bool fog_on = opt.fog && !background && !v.item->helper && !v.item->no_fog;
            ffu.fog_color[3] = fog_on ? 1.0f : 0.0f;
            if (fog_on)
                for (int i = 0; i < 3; ++i) ffu.fog_color[i] = (p.fog_own ? p.fog_rgb[i] : opt.fog_color[i]) * 255.0f;
            ffu.picture[0] = (1.0f + pic_x) * (1.0f / 255.0f);
            ffu.picture[1] = pic_y;
            if (key.fast_uvr) {
                ffu.picture[2] = base_only ? 0.0f : float(ctx_.sampler_anisotropy());
                for (int i = 0; i < 4; ++i) ffu.uv_region[i] = p.uv_region[i];
                const float fw = float(tex_w), fh = float(tex_h);
                ffu.tex_size[0] = fw, ffu.tex_size[1] = fh;
                ffu.tex_size[2] = 1.0f / fw, ffu.tex_size[3] = 1.0f / fh;
            }
            push_fast_fragment(ffu, key.fast_uvr);
            keep(prim_no_clip, alpha_test_active, true);
            queue();
            draw_clipped();
            return;
        }
        SDL_GPUTextureSamplerBinding sbs[3] = {sb, {env_tex, ctx_.sampler(true, true)}, sphere_sb};
        bind_samplers(sbs);
        fu.grade2[3] = force_a1 ? 1.0f : 0.0f;
        fu.params[0] = base_ref;
        if (textured_p && v.item->wheel_blur && v.item->wheel_blur_alpha_ref >= 0 && (p.flags & scene::kAlphaTest) &&
            p.alpha_ref < 0)
            fu.params[0] = v.item->wheel_blur_alpha_ref;
        if (half == 2 && fu.params[0] >= 0) fu.params[0] += 2.0f; // keep only the failing fragments
        if (half == 6) fu.params[0] = std::max(fu.params[0], 254.5f / 255.0f); // only the fragments at full alpha
        if (key.alpha_coverage && fu.params[0] >= 0 && fu.params[0] < 2) // (model.frag: no discard, ref + 4 / + 8 by the samples)
            fu.params[0] += ctx_.sample_count() >= SDL_GPU_SAMPLECOUNT_4 ? 8.0f : 4.0f;
        fu.params[1] = (p.flags & scene::kUnlit) ? 1.0f : 0.0f;
        fu.params[2] = reflection ? opt.reflection_strength
                       : (p.flags & scene::kEnvironmentMap) ? opt.env_strength
                                                            : 0.0f;
        fu.params[3] = reflection ? 3.0f : sheen ? 2.0f : 0.0f;
        // Prize scenes (.prm, DrawItem::sphere_map): a textured kEnvironmentMap primitive
        // carries its own sphere map, sampled from the view-space normal.
        // Course environment passes (kinds 2 and 3): UVs and colour weight per vertex
        // (model.vert), then texture x vertex colour like any unlit packet.
        if (vertex_env_p) {
            fu.params[1] = 1.0f, fu.params[2] = 0.0f, fu.params[3] = 0.0f;
        } else if (v.item->sphere_map && (p.flags & scene::kEnvironmentMap) && textured_p) {
            fu.params[3] = 4.0f;
            // Additive layers (GS ALPHA 0x58: Cs * Ad + Cd) are weighted by the frame
            // buffer alpha the base pass wrote (1.0 on these models), not by the texel alpha.
            fu.params[2] = (p.flags & scene::kAdditive) ? 1.0f : 0.0f;
        }
        if (const ItemLights* il = v.item->lights) {
            float* dirs[4] = {fu.light_dir, fu.light2_dir, fu.light3_dir, fu.light4_dir};
            float* difs[4] = {fu.light_diffuse, fu.light2_diffuse, fu.light3_diffuse, fu.light4_diffuse};
            float* spes[4] = {fu.light_specular, fu.light2_specular, fu.light3_specular, fu.light4_specular};
            for (int k = 0; k < 4; ++k) {
                bool on = k < il->count;
                for (int i = 0; i < 3; ++i) {
                    dirs[k][i] = on ? il->dir[k][i] : (k == 0 ? 0.0f : 0.0f);
                    difs[k][i] = on ? il->diffuse[k][i] * v.item->light_scale[1] : 0.0f;
                    spes[k][i] = on ? il->specular[k][i] * v.item->light_scale[2] : 0.0f;
                }
                if (k == 0 && !on) dirs[0][1] = 1; // keep a valid direction
                if (k > 0) dirs[k][3] = on ? 1.0f : 0.0f;
            }
            for (int i = 0; i < 3; ++i) fu.light_ambient[i] = il->ambient[i] * v.item->light_scale[0];
        } else if (v.item->light_scale[0] == 1.0f && v.item->light_scale[1] == 1.0f && v.item->light_scale[2] == 1.0f) {
            std::memcpy(fu.light_ambient, opt.light_ambient, 12);
            std::memcpy(fu.light_diffuse, opt.light_diffuse, 12);
            std::memcpy(fu.light_specular, opt.light_specular, 12);
            std::memcpy(fu.light_dir, def_light_dir, 12);
            std::memcpy(fu.light2_dir, def_fill_dir[0], 16);
            std::memcpy(fu.light3_dir, def_fill_dir[1], 16);
            std::memcpy(fu.light4_dir, def_fill_dir[2], 16);
            std::memcpy(fu.light2_diffuse, opt.fill_diffuse[0], 12);
            std::memcpy(fu.light3_diffuse, opt.fill_diffuse[1], 12);
            std::memcpy(fu.light4_diffuse, opt.fill_diffuse[2], 12);
            std::memcpy(fu.light2_specular, opt.fill_specular[0], 12);
            std::memcpy(fu.light3_specular, opt.fill_specular[1], 12);
            std::memcpy(fu.light4_specular, opt.fill_specular[2], 12);
        } else {
            for (int i = 0; i < 3; ++i) {
                fu.light_ambient[i] = opt.light_ambient[i] * v.item->light_scale[0];
                fu.light_diffuse[i] = opt.light_diffuse[i] * v.item->light_scale[1];
                fu.light_specular[i] = opt.light_specular[i] * v.item->light_scale[2];
            }
            std::memcpy(fu.light_dir, def_light_dir, 12);
            float* dirs[3] = {fu.light2_dir, fu.light3_dir, fu.light4_dir};
            float* difs[3] = {fu.light2_diffuse, fu.light3_diffuse, fu.light4_diffuse};
            float* spes[3] = {fu.light2_specular, fu.light3_specular, fu.light4_specular};
            for (int k = 0; k < 3; ++k) {
                std::memcpy(dirs[k], def_fill_dir[k], 16);
                for (int i = 0; i < 3; ++i) { // GT3 road shade scales every car light
                    difs[k][i] = opt.fill_diffuse[k][i] * v.item->light_scale[1];
                    spes[k][i] = opt.fill_specular[k][i] * v.item->light_scale[2];
                }
            }
        }
        if (reflection && !vertex_env_p) fu.params[2] *= v.item->reflection_scale;
        fu.env_c0[3] = p.env_rows ? 1.0f : 0.0f;
        for (int i = 0; i < 3; ++i) fu.env_c0[i] = p.env_c0[i], fu.env_c1[i] = p.env_c1[i];
        // Car reflections over an alpha-tested pass: its failing texels keep the alpha under it.
        fu.env_c1[3] = 0;
        if (reflection) {
            fu.params[0] = p.under_ref, fu.env_c1[3] = p.under_alpha;
            if (half == 3) fu.params[0] += 2.0f; // the failing texels only
            if (half == 4) fu.env_c1[3] = 0;     // the passing ones only (the failing ones add nothing)
        }
        const scene::Material& mt = p.material;
        fu.mat_ambient[3] = mt.valid ? 1.0f : 0.0f;
        if (mt.valid) put_material(fu, sheen);
        fu.fog_color[3] = opt.fog && !background && !v.item->helper && !v.item->no_fog ? 1.0f : 0.0f;
        for (int i = 0; i < 3; ++i) fu.fog_color[i] = p.fog_own ? p.fog_rgb[i] : opt.fog_color[i];
        // GT3's wheel spin blurs: the item's textured primitives only.
        fu.wheel_blur[0] = textured_p ? float(v.item->wheel_blur) : 0.0f;
        fu.wheel_blur[1] = v.item->wheel_blur_lod;
        for (int i = 0; i < 4; ++i) fu.wheel_steps[i] = v.item->wheel_steps[size_t(i)];
        fu.wheel_blur[3] = key.spin_copy && !spin_mask ? float(v.cells) : 0.0f; // (the mask: every copy everywhere)
        fu.wheel_blur[2] = v.item->fade < 1.0f && !half_samples ? std::max(v.item->fade, 1e-3f) * (v.item->fade_leaving ? -1.0f : 1.0f) : 0.0f; // (DrawItem::fade)
        if (half_samples) { // the even samples (0x5 at 4x) or the odd ones (0xA)
            const u32 all = (1u << ctx_.msaa()) - 1u, even = all & 0x55555555u;
            fu.wheel_blur[3] = float(v.item->half_samples == 1 ? even : all & ~even);
        }
        fu.tint[3] = std::max(v.item->alpha, 0.0f); // > 1 (blended items): the blend clamps
        fu.tint[0] = fu.tint[1] = fu.tint[2] = v.item->tint;
        fu.output[1] = guard ? 1.0f : 0.0f; // model.vert sends the colour times w
        fu.output[2] = v.item->texture && v.item->gs_bilinear ? 1.0f : 0.0f;
        fu.output[3] = (p.flags & scene::kDestAlphaTest) && key.stencil != 3 ? 1.0f : 0.0f;
        fu.picture[0] = pic_x, fu.picture[1] = pic_y;
        const bool region = textured_p && !v.item->texture && !v.item->wheel_blur; // (the spin blurs sample around the wheel)
        for (int i = 0; i < 4; ++i) fu.uv_region[i] = region ? p.uv_region[i] : 0.0f;
        // region_uv's sampler: its anisotropic taps at most (1: none), 0 when it reads the base level only.
        fu.picture[2] = base_only ? 0.0f : float(ctx_.sampler_anisotropy());
        // The HDR target (hdr_active_): 1 the color unclamped and emissive car lamps lifted above 1, 2 also the cars'
        // additive glows (brake rotors, exhaust flames) brightened. (encode_screen's lamp bulbs and sun disc: 3.)
        fu.picture[3] = hdr_active_
                            ? ((key.blend == BlendMode::Additive && (v.item->cinema_class == 1 || v.item->cinema_class == 3) && !reflection) ? 2.0f : 1.0f)
                            : 0.0f;
        // GT3's lighting runs per vertex (the VU), with the infinite viewer: the lights and
        // material go to the vertex shader. The sheen's program has a local viewer instead:
        // GT3's light model viewer (0, 2, 0) in eye space, 2 m along the camera's up axis.
        const bool vertex_lit = mt.valid && fu.params[1] < 0.5f && (fu.params[3] < 0.5f || sheen);
        const bool color_2x = (p.flags & scene::kVertexColor2x) != 0;
        if (vertex_lit || vertex_env_p || color_2x || vl_on) {
            VertexLighting vl{};
            vl.vertex_color[0] = color_2x ? 1.0f : 0.0f;
            if (vertex_env_p) {
                put_environment(vl);
            } else if (vertex_lit) {
                for (int i = 0; i < 3; ++i) vl.eye_dir[i] = rview.at(2, i);
                vl.eye_dir[3] = 1;
                if (sheen) {
                    const float up = opt.sheen_viewer_up; // the light model's viewer (0, up, 0) in eye space
                    const float s = v.item->modelview_scale;
                    for (int i = 0; i < 3; ++i) vl.eye_dir[i] = s * s * fu.camera_pos[i] + up * s * rview.at(1, i);
                    vl.eye_dir[3] = 2;
                }
                const float* dirs[4] = {fu.light_dir, fu.light2_dir, fu.light3_dir, fu.light4_dir};
                const float* difs[4] = {fu.light_diffuse, fu.light2_diffuse, fu.light3_diffuse, fu.light4_diffuse};
                const float* spes[4] = {fu.light_specular, fu.light2_specular, fu.light3_specular, fu.light4_specular};
                for (int k = 0; k < 4; ++k) {
                    for (int i = 0; i < 3; ++i) {
                        vl.light_dir[k][i] = dirs[k][i];
                        vl.light_diffuse[k][i] = difs[k][i];
                        vl.light_specular[k][i] = spes[k][i];
                    }
                    vl.light_dir[k][3] = k == 0 ? 1.0f : dirs[k][3]; // light 0 is always on
                }
                std::copy(std::begin(fu.light_ambient), std::end(fu.light_ambient), vl.light_ambient);
                std::copy(std::begin(fu.mat_ambient), std::end(fu.mat_ambient), vl.mat_ambient);
                std::copy(std::begin(fu.mat_diffuse), std::end(fu.mat_diffuse), vl.mat_diffuse);
                std::copy(std::begin(fu.mat_specular), std::end(fu.mat_specular), vl.mat_specular);
                std::copy(std::begin(fu.mat_emission), std::end(fu.mat_emission), vl.mat_emission);
            }
            push_lighting(vl);
            vl_on = vertex_lit || vertex_env_p || color_2x;
        }
        push_fragment(fu);
        keep(prim_no_clip, alpha_test_active, true);
        queue();
        draw_clipped();
    };
    wet_again = [&](const WetPrim& w) { draw_prim_one(*w.v, *w.p, w.half, w.pre_flags); };
    // GT4 sets the frame alpha to 0x80 over the whole picture before its cars (the course's last full-screen
    // blend writes its source alpha 0x80): a car's reflection adds in full over what its windows show of
    // the course. Here: before the first scene::kFrameAlpha pass, the alpha 1 and the stencil's full bit set.
    bool alpha_filled = false;
    auto& glass_drawn = glass_drawn_; // (draw_prim_one's halves 7 and 8)
    glass_drawn.clear();
    // The quad over the viewport with the pipeline bound (alpha_quad, reset_depth).
    auto draw_quad = [&] {
        ++state_serial;
        flush();
        enc.bind_buffers(quad_vb_, quad_ib_, SDL_GPU_INDEXELEMENTSIZE_32BIT);
        bound_model = nullptr; // the next mesh binds its own buffers again
        VertexUniforms vu{};
        const Mat4 id;
        std::copy(id.m.begin(), id.m.end(), vu.mvp);
        std::copy(id.m.begin(), id.m.end(), vu.model);
        std::copy(id.m.begin(), id.m.end(), vu.normal_mat);
        enc.push_vertex_uniforms(0, &vu, sizeof(vu));
        pushed = nullptr; // (the next mesh pushes its own)
        vu_pushed = false;
        vu_last_id = false;
        enc.draw(6, 1, 0, 0);
        ++stats_.draw_calls;
    };
    // The alpha 1 (or 0 when `zero`, for transmission pictures) over the viewport, the colour untouched, with
    // PipelineKey::stencil `stencil` (2: the full bit set; 4: only where the cover bit is set).
    auto alpha_quad = [&](u8 stencil, bool zero = false) {
        if (!ensure_quad() || !draw_unit()) return;
        PipelineKey key;
        key.cull = CullMode::None, key.depth_write = false;
        key.alpha = AlphaWrite::Only, key.stencil = stencil;
        if (zero) key.alpha_zero = true;
        else key.alpha_fill = true;
        if (bind(key)) draw_quad();
    };
    // DrawOptions::sample_cull: the picture's size, its pixels per unit of the frustum's half width or height at most.
    constexpr float kSampleCullPixels = 3;
    const int sampled_w = opt.sample_cull ? offscreen_w_ : 0, sampled_h = offscreen_h_;
    const float px_most = 0.5f * std::max(float(sampled_w) * std::fabs(proj.at(0, 0)), float(sampled_h) * std::fabs(proj.at(1, 1)));
    const Visible* sampled_v = nullptr;
    Mat4 sampled_mvp;
    // Primitive pi's sphere where the item puts it lies outside the frustum (in a mesh of more than one primitive) or
    // beyond `far_w` (when above 0), or its box between the picture's samples (DrawOptions::sample_cull).
    auto prim_culled = [&](const Visible& v, size_t pi, float far_w) {
        const GpuModel::MeshInfo::Sphere& ps = v.mesh->primitive_spheres[pi];
        const Vec3 c = v.is_id ? ps.center : v.world.transform_point(ps.center);
        const float r = ps.radius * v.scale;
        if (opt.frustum_cull && v.mesh->primitives.size() > 1 && sphere_outside_frustum(planes, c, r)) return true;
        if (far_w > 0 && eye_depth(view, c) - r > far_w) return true;
        if (!sampled_w) return false;
        // (Only what is a few pixels wide: the larger ones take a sample, the test for nothing.)
        const float w = view_proj.at(3, 0) * c.x + view_proj.at(3, 1) * c.y + view_proj.at(3, 2) * c.z + view_proj.at(3, 3);
        if (r * px_most > kSampleCullPixels * w) return false;
        if (!v.is_id && sampled_v != &v) sampled_v = &v, sampled_mvp = view_proj * v.world;
        return box_between_samples(v.is_id ? view_proj : sampled_mvp, ps.center, ps.half, sampled_w, sampled_h, ctx_.msaa());
    };
    auto draw_prim = [&](const Visible& v, const scene::Primitive& p, int half = 0) {
        if (!v.item->background && !v.item->helper && v.copies == 0) {
            const size_t pi = size_t(&p - v.mesh->primitives.data());
            if (pi < v.mesh->primitive_spheres.size() &&
                prim_culled(v, pi, guard_on_ && v.item->guard_band ? item_far(*v.item, opt) : 0.0f))
                return;
        }
        // (Not in a picture over a transparent clear: its alpha is the coverage, scene::kFrameAlpha passes leave it. Not at
        // the depth pre-pass (half 5), which comes before the last of the course's passes: they write their alpha first.)
        if (!alpha_filled && half != 5 && ctx_.stencil() && (p.flags & scene::kFrameAlpha) && !spin_mask &&
            opt.clear[3] >= 1.0f && !opt.transmission)
            alpha_filled = true, alpha_quad(2);
        draw_prim_one(v, p, half);
        if ((half == 0 || half == 2) && (p.flags & scene::kFrameAlpha) && (p.flags & scene::kAlphaBlend) &&
            !(p.flags & (scene::kAdditive | scene::kAlphaOnly | scene::kDepthOnly)) && ctx_.stencil() &&
            (opt.clear[3] < 1.0f || opt.transmission) && !spin_mask)
            glass_drawn.push_back({&v, &p});
        constexpr u32 kSome = scene::kFrameAlpha | scene::kFullAlphaSome;
        if ((half == 0 || half == 1) && ctx_.stencil() && (p.flags & (kSome | scene::kFullAlphaAll)) == kSome)
            draw_prim_one(v, p, 6);
    };
    // (Depth-only passes too: they follow the blended passes before them in model order.)
    // (render/gpu_model.h has the three: GpuModel::MeshInfo::Plan keeps their answers.)
    auto prim_blended = [](const scene::Primitive& p) { return render::prim_blended(p); };
    auto split = [](const scene::Primitive& p) { return prim_split(p); };
    // A car reflection over an alpha-tested pass, weighted where that pass's texels failed (a
    // wheel arch cut out of a side panel). GT3 draws the body's passes before the wheels: the
    // hole wrote no depth, so the wheels behind it cover what the reflection put there (public
    // issue 364). The hole is drawn with the item's opaque passes, before the items after it.
    auto hole_split = [](const scene::Primitive& p) { return prim_hole_split(p); };
    // DrawItem::model_order: every pass of the item in model order, at its place in the list.
    auto model_order = [](const Visible& v) { return v.item->model_order && v.item->alpha >= 1.0f; };
    bool solid = opt.wire != WireMode::Only;

    // Background (sky, backdrop): everything in model order, no depth writes.
    for (const Visible& v : vis)
        if (v.item->background && solid)
            for (const scene::Primitive& p : v.mesh->primitives) draw_prim(v, p);
    const bool buckets_on = scenery_buckets();
    auto draw_blended = [&](const Visible& v) {
        // (With the mesh's plan: only its blended primitives are read, the same ones in the same order.)
        if (buckets_on && v.item->alpha >= 1.0f && v.mesh->plan.size() == v.mesh->primitives.size()) {
            using Plan = GpuModel::MeshInfo::Plan;
            if (!v.mesh->plan_blended || model_order(v)) return;
            const auto& plan = v.mesh->plan;
            for (size_t pi = 0; pi < plan.size(); ++pi)
                if (plan[pi].kind >= Plan::Split)
                    draw_prim(v, v.mesh->primitives[pi], plan[pi].kind == Plan::Split ? 2 : plan[pi].kind == Plan::Hole ? 4 : 0);
            return;
        }
        for (const scene::Primitive& p : v.mesh->primitives)
            if ((prim_blended(p) || v.item->alpha < 1.0f) && !model_order(v))
                draw_prim(v, p, v.item->alpha < 1.0f ? 0 : split(p) ? 2 : hole_split(p) ? 4 : 0);
    };
    // Opaque and alpha-tested, item by item; an in-order item's blended primitives follow its
    // opaque ones, in model order, before the next item's opaque ones (DrawItem::in_order_join
    // items count as part of the in-order item before them).
    // DrawItem::depth_reset: the far plane's depth over the viewport (GT3's Z-only sprite after
    // its backdrop), the colour and alpha untouched.
    bool in_slice = false; // drawing the backdrop's runs in their own depth slices (below): no depth reset after them
    auto reset_depth = [&] {
        if (in_slice || !quad_vb_ || !quad_ib_ || !draw_unit()) return;
        PipelineKey key;
        key.cull = CullMode::None;
        key.depth_write = false;
        key.depth_reset = true;
        if (bind(key)) draw_quad();
    };
    auto same_run = [&](size_t i) { // vis[i] belongs to the run of vis[i - 1]
        const DrawItem* a = vis[i - 1].item;
        const DrawItem* b = vis[i].item;
        return a == b || (a->in_order && b->in_order && b->in_order_join);
    };
    // DrawItem::depth_prepass: the items' opaque passes, depth only, nearest item first (the list
    // has them far to near), before the first model_order item.
    auto depth_prepass = [&] {
        constexpr u32 kSkip = scene::kAlphaTest | scene::kDestAlphaTest | scene::kNoDepthWrite | scene::kCoplanarOverlay |
                              scene::kGlass | scene::kAlphaFailBlend;
        // With GpuModel's tighter proof (GpuModel::tight_alpha_proof: the PS Vita), a cut-out whose alpha test
        // no fragment can fail is an opaque pass here too, as its colour draw will find it (draw_prim_one's elision).
        const bool proven = GpuModel::tight_alpha_proof();
        for (size_t i = vis.size(); i-- > 0;) {
            const Visible& v = vis[i];
            if (!v.prepass || v.copies > 0 || !model_order(v)) continue;
            for (const scene::Primitive& p : v.mesh->primitives) {
                if (prim_blended(p) || hole_split(p)) continue;
                if (p.flags & kSkip) {
                    if (!proven || (p.flags & (kSkip & ~u32(scene::kAlphaTest))) || (p.flags & scene::kEnvironmentMap) || v.item->texture ||
                        !alpha_always_passes(v, p, size_t(&p - v.mesh->primitives.data()), p.alpha_ref >= 0 ? p.alpha_ref : opt.alpha_ref))
                        continue;
                }
                draw_prim(v, p, 5);
            }
        }
    };
    bool prepassed = !solid;
    size_t prepass_at = vis.size(); // (DrawOptions::prepass_first: the entry it comes before)
    if (opt.prepass_first) {
        prepass_at = 0;
        for (size_t i = 0; i < vis.size(); ++i)
            if (vis[i].item->depth_reset && vis[i].item->in_order && !vis[i].item->background) prepass_at = i + 1;
    }
    size_t run = 0; // first entry of the current item (or joined items)
    // The backdrop last (PassEncoder::depth_slices: the PS Vita unless GT3R_BACKDROP_LAST=0; elsewhere a trial with =1): the runs before the scenery that
    // end in a depth reset (the sky and its moving planes, the backdrop) are drawn after the scenery's solid draws, each
    // in a slice of the depth range of its own below everything else's, in place of the resets. The picture is the same:
    // a solid draw of the scenery covers what is behind it whichever of the two is drawn first, and each run still lies
    // behind whatever follows it. Where the scenery covers the sky, a tiler then shades neither the sky's pixels (which
    // a blended layer over them or the reset otherwise forces it to) nor its blended layers'.
    //   Why: paris_rally's main view shaded 5.5-7 screens of pixels for the one shown, the sky dome whole under its clouds
    // and the reset; on the device this took the view from 20.4-21.4 to 17.3-18.4 ms of GPU time (docs/VITA.md).
    // [slice_begin, slice_end): those runs' entries (none: as the list has them).
    size_t slice_begin = 0, slice_end = 0;
    bool slices_drawn = true;
    if (enc.depth_slices() && solid && opt.wire == WireMode::Off && !spin_mask && !osp_pass_ && which != Items::ModDepth) {
        auto plain_entry = [&](const Visible& e) {
            return e.item->in_order && !e.item->background && !e.item->helper && !model_order(e) && e.item->alpha >= 1.0f;
        };
        size_t i = 0;
        while (i < vis.size() && vis[i].item->background) ++i;
        slice_begin = i;
        for (int runs = 0; runs < PassEncoder::kBackdropSlices && i < vis.size(); ++runs) {
            size_t e = i;
            while (e + 1 < vis.size() && same_run(e + 1)) ++e;
            bool ok = vis[e].item->depth_reset;
            for (size_t k = i; k <= e && ok; ++k) ok = plain_entry(vis[k]);
            if (!ok) break;
            i = e + 1;
        }
        slice_end = i;
        // (What follows them: a run of scenery that sorts its solid draws, below.)
        if (slice_end > slice_begin && i + 1 < vis.size() && plain_entry(vis[i]) && same_run(i + 1)) slices_drawn = false;
        else slice_end = slice_begin;
    }
    std::function<size_t(size_t)> run_step;
    auto draw_slices = [&] {
        slices_drawn = true, in_slice = true;
        const size_t saved_run = run;
        int slice = 0;
        for (size_t k = slice_begin; k < slice_end; ++k) {
            if (k == slice_begin || !same_run(k)) run = k, slice_now = slice++; // (set with its first draw: draw_unit)
            k = run_step(k);
        }
        slice_now = PassEncoder::kBackdropSlices;
        run = saved_run, in_slice = false;
    };
    // Entry i of the list and what is drawn with it (the rest of its run, for a sorted run). Returns the last entry drawn.
    run_step = [&](size_t i) -> size_t {
        const Visible& v = vis[i];
        if (i > 0 && !same_run(i)) run = i;
        if (!prepassed && i >= prepass_at) prepassed = true, depth_prepass();
        if (v.item->background || !(solid || v.item->helper)) return i;
        if (model_order(v)) {
            if (!prepassed) prepassed = true, depth_prepass();
            for (const scene::Primitive& p : v.mesh->primitives) {
                if (!prim_blended(p)) draw_prim(v, p);
                else if (split(p)) draw_prim(v, p, 1), draw_prim(v, p, 2);
                else if (hole_split(p)) draw_prim(v, p, 3), draw_prim(v, p, 4);
                else draw_prim(v, p);
            }
            return i;
        }
        // State-sort depth-writing opaque primitives across multi-mesh in_order scenery runs:
        // draws all no_discard opaque solids first (maximizing Early-Z/LRZ), grouped by
        // (model, pipeline, texture, lighting), then discard opaques grouped the same way,
        // then coplanar overlays / non-depth-writing / split passes in exact original order.
        if (v.item->in_order && i == run && !spin_mask && opt.wire == WireMode::Off) {
            size_t run_end = i;
            while (run_end + 1 < vis.size() && same_run(run_end + 1)) ++run_end;
            if (run_end > run) {
                auto& sorted = opaque_sort_;
                auto& ordered = opaque_order_;
                sorted.clear();
                ordered.clear();
                // Grouping the solid draws cuts the driver's work between draws and keeps a tiler's
                // early depth test (Adreno's LRZ) working; the model's own order keeps distant
                // surfaces at equal depth resolving as the game draws them. [video] scenery_sort
                // chooses (GpuContext::scenery_sort; automatic: phones and tablets). Depth-only
                // passes (osp_pass_ == 1) write no color, so their order never shows.
                const bool do_sort = (osp_pass_ == 1) || ctx_.scenery_sort();
                const GpuModel* models[8]{};
                int nmodels = 0;
                auto model_rank = [&](const GpuModel* m) -> u64 {
                    for (int r = 0; r < nmodels; ++r)
                        if (models[r] == m) return u64(r);
                    if (nmodels < 8) {
                        models[nmodels] = m;
                        return u64(nmodels++);
                    }
                    return 7;
                };
                constexpr u32 kUnsortable = kPrimUnsortable;
                auto prepare = [&](size_t k) {
                    const Visible& vk = vis[k];
                    if (vk.item->background || vk.item->alpha < 1.0f || model_order(vk)) return;
                    const GpuModel* mdl = vk.item->model;
                    const u64 mr = do_sort ? model_rank(mdl) : 0ull;
                    const bool item_sortable = !vk.item->wheel_blur && !vk.item->gs_bilinear && !vk.item->half_samples &&
                                               vk.copies == 0 && vk.item->fade >= 1.0f && !vk.item->wet_stencil &&
                                               !vk.item->texture;
                    const bool guard = guard_on_ && vk.item->guard_band;
                    const float far_w = guard ? item_far(*vk.item, opt) : 0.0f;
                    const auto& prims = vk.mesh->primitives;
                    for (size_t pi = 0; pi < prims.size(); ++pi) {
                        const scene::Primitive& p = prims[pi];
                        if (prim_blended(p)) {
                            if (split(p)) ordered.push_back({0, u32(k), u16(pi), 1});
                            else if (hole_split(p)) ordered.push_back({0, u32(k), u16(pi), 3});
                            continue;
                        }
                        if (!vk.item->helper && vk.copies == 0 && pi < vk.mesh->primitive_spheres.size() &&
                            prim_culled(vk, pi, far_w))
                            continue;
                        if (!item_sortable || (p.flags & kUnsortable)) {
                            ordered.push_back({0, u32(k), u16(pi), 0});
                            continue;
                        }
                        bool p_no_clip = vk.no_clip;
                        if (!p_no_clip && guard && !vk.item->late && mdl->geometry()) {
                            if (!clipped(vk.item, vk.mesh, pi)) p_no_clip = true;
                        }
                        bool atest = (p.flags & scene::kAlphaTest) != 0;
                        if (atest && alpha_always_passes(vk, p, pi, p.alpha_ref >= 0 ? p.alpha_ref : opt.alpha_ref))
                            atest = false;
                        u64 sk = 0;
                        if (do_sort) {
                            const u64 disc_bit = (p_no_clip && !atest) ? 0ull : 1ull;
                            const CullMode cm = opt.cull ? *opt.cull
                                                : (p.flags & scene::kDoubleSided) && !vk.item->single_sided ? CullMode::None
                                                                                                             : CullMode::Back;
                            const u64 cull_bits = u64(cm);
                            if (osp_pass_ == 1 && disc_bit == 0) {
                                // Depth-only no_discard pass: zero samplers, zero UBOs — group by model & cull only.
                                sk = (mr << 59) | (cull_bits << 57);
                            } else {
                                const u64 aw_bit = (vk.item->frame_alpha && !(p.flags & scene::kKeepAlpha)) ? 1ull : 0ull;
                                const u64 uvr_bit = (p.texture >= 0 && (p.uv_region[2] > p.uv_region[0] || p.uv_region[3] > p.uv_region[1])) ? 1ull : 0ull;
                                const u64 lit_bit = (p.flags & scene::kUnlit) ? 0ull : (p.material.valid ? 1ull : 2ull);
                                const u64 c2x_bit = (p.flags & scene::kVertexColor2x) ? 1ull : 0ull;
                                const u64 fog_bit = p.fog_own ? 1ull : 0ull;
                                const u64 tex_bits = u64(u16(p.texture + 1));
                                const u64 world_bit = vk.is_id ? 0ull : 1ull;
                                sk = (disc_bit << 63) | (mr << 59) | (world_bit << 58) | (cull_bits << 56) |
                                     (aw_bit << 55) | (uvr_bit << 54) | (lit_bit << 52) | (c2x_bit << 51) |
                                     (fog_bit << 50) | (tex_bits << 34) | u64(k & 0xFFFFu);
                            }
                        }
                        const u8 pf = u8(1u | (p_no_clip ? 2u : 0u) | (atest ? 4u : 0u));
                        sorted.push_back({sk, u32(k), u16(pi), 0, pf});
                    }
                };
                // The buckets (scenery_buckets): a mesh's solid primitives by its plan, each into the bucket of its
                // item, state and the two answers that choose among a state's pipelines (unclipped, alpha test on): every
                // primitive of a bucket draws with the state of its first. What `prepare` would send to `sorted`, in
                // another order; the rest of the plan as `prepare` has it. Not the meshes whose draws differ by more
                // than their state (a transform, the guard band's pieces) or without a plan: those through `prepare`.
                const bool buckets = buckets_on && ctx_.scenery_sort() && !osp_pass_;
                constexpr u32 kNone = ~0u;
                constexpr int kBucketItems = 8;
                const DrawItem* bucket_items[kBucketItems]{};
                u32 bucket_slots[kBucketItems]{}, bucket_slot_end = 0;
                int bucket_item_count = 0, bucket_item = -1;
                auto& segs = bucket_segs_;
                auto& bucket_list = buckets_;
                auto& heads = bucket_heads_;
                auto to_buckets = [&](size_t k) {
                    using Plan = GpuModel::MeshInfo::Plan;
                    const Visible& vk = vis[k];
                    const DrawItem& it = *vk.item;
                    const GpuModel::MeshInfo& mesh = *vk.mesh;
                    const auto& plan = mesh.plan;
                    if (it.background || it.alpha < 1.0f || model_order(vk) || plan.empty() || plan.size() != mesh.primitives.size() ||
                        !vk.is_id || vk.copies != 0 || it.helper || (guard_on_ && it.guard_band) || it.wheel_blur ||
                        it.gs_bilinear || it.half_samples || it.fade < 1.0f || it.wet_stencil || it.texture ||
                        mesh.plan_states == 0 || mesh.plan_states >= (1u << 24) || plan.size() > 0xFFFFu)
                        return false;
                    if (bucket_item < 0 || bucket_items[bucket_item] != &it) {
                        int found = -1;
                        for (int r = 0; r < bucket_item_count && found < 0; ++r)
                            if (bucket_items[r] == &it) found = r;
                        if (found < 0) {
                            if (bucket_item_count == kBucketItems) return false;
                            found = bucket_item_count++;
                            bucket_items[found] = &it, bucket_slots[found] = bucket_slot_end;
                            bucket_slot_end += mesh.plan_states * 4;
                            if (heads.size() < bucket_slot_end) heads.resize(bucket_slot_end, kNone);
                        }
                        bucket_item = found;
                    }
                    const u32 slots = bucket_slots[bucket_item];
                    const u32 index_base = mesh.index_offset;
                    const s32 voff = it.model->draw_vertex_offset(mesh);
                    const size_t spheres = mesh.primitive_spheres.size();
                    const u32 variant_clip = vk.no_clip ? 1u : 0u;
                    // prim_culled's answer (no far plane of the guard band's here), from the planes the mesh's own sphere
                    // reaches across alone: a primitive's sphere cannot lie beyond one the whole mesh is inside of. With
                    // DrawOptions::sample_cull: prim_culled itself.
                    int cull_planes[6], cull_count = 0;
                    if (!sampled_w && opt.frustum_cull && plan.size() > 1) {
                        const Vec3 c = mesh.center; // (the mesh is where the model has it: vk.is_id)
                        const float r = mesh.radius * vk.scale;
                        for (int q = 0; q < 6; ++q)
                            if (planes[q][0] * c.x + planes[q][1] * c.y + planes[q][2] * c.z + planes[q][3] < r) cull_planes[cull_count++] = q;
                    }
                    auto culled_here = [&](size_t pi) {
                        if (sampled_w) return prim_culled(vk, pi, 0.0f);
                        if (cull_count == 0) return false;
                        const GpuModel::MeshInfo::Sphere& ps = mesh.primitive_spheres[pi];
                        const float nr = -(ps.radius * vk.scale + 1e-3f); // (sphere_outside_frustum's margin)
                        for (int q = 0; q < cull_count; ++q) {
                            const float* p = planes[cull_planes[q]];
                            if (p[0] * ps.center.x + p[1] * ps.center.y + p[2] * ps.center.z + p[3] < nr) return true;
                        }
                        return false;
                    };
                    for (size_t pi = 0; pi < plan.size(); ++pi) {
                        const Plan& r = plan[pi];
                        if (r.kind >= Plan::Split) {
                            if (r.kind == Plan::Split) ordered.push_back({0, u32(k), u16(pi), 1});
                            else if (r.kind == Plan::Hole) ordered.push_back({0, u32(k), u16(pi), 3});
                            continue;
                        }
                        if (pi < spheres && culled_here(pi)) continue;
                        if (r.kind == Plan::Ordered) {
                            ordered.push_back({0, u32(k), u16(pi), 0});
                            continue;
                        }
                        if (r.count == 0) continue;
                        const bool atest = r.alpha_test &&
                                           !alpha_always_passes_of(vk, r.texture, pi, r.alpha_ref >= 0 ? r.alpha_ref : opt.alpha_ref);
                        const u32 variant = variant_clip | (atest ? 2u : 0u);
                        const u32 slot = slots + (r.state - 1) * 4 + variant;
                        const u32 first = index_base + r.first;
                        if (heads[slot] == kNone) {
                            // (Its key: the draws that discard nothing first, then by item and state.)
                            const u32 key = (variant == 1 ? 0u : 1u << 31) | u32(bucket_item) << 28 | (r.state - 1) << 2 | variant;
                            heads[slot] = u32(bucket_list.size());
                            bucket_list.push_back({key, slot, u32(segs.size()), u32(segs.size()), u32(k), r.count, u16(pi),
                                                   u8(1u | (variant_clip ? 2u : 0u) | (atest ? 4u : 0u))});
                            segs.push_back({first, r.count, voff, kNone});
                            continue;
                        }
                        Bucket& b = bucket_list[heads[slot]];
                        BucketSeg& last = segs[b.last];
                        if (last.first + last.count == first && last.vertex_offset == voff) {
                            last.count += r.count;
                            continue;
                        }
                        last.next = u32(segs.size());
                        b.last = u32(segs.size());
                        segs.push_back({first, r.count, voff, kNone});
                    }
                    return true;
                };
                // A bucket: its first primitive as any other (draw_prim_one sets the state), then the rest of its indices.
                auto draw_buckets = [&] {
                    auto& order = bucket_order_;
                    order.clear();
                    for (size_t b = 0; b < bucket_list.size(); ++b) order.push_back(u64(bucket_list[b].key) << 32 | b);
                    std::sort(order.begin(), order.end());
                    for (const u64 o : order) {
                        if (part_past()) break;
                        const Bucket& b = bucket_list[u32(o)];
                        const Visible& vb = vis[b.vis_i];
                        prim_queued = false;
                        draw_prim_one(vb, vb.mesh->primitives[b.prim_i], 0, b.flags);
                        if (!prim_queued) continue; // (no pipeline for it yet: nothing of the bucket is drawn)
                        u32 skip = b.first_count;
                        for (u32 s = b.first; s != kNone; s = segs[s].next) {
                            const BucketSeg& seg = segs[s];
                            const u32 first = seg.first + skip, count = seg.count - skip;
                            skip = 0;
                            if (count == 0) continue;
                            if (pending.count > 0 && pending.first + pending.count == first &&
                                pending.vertex_offset == seg.vertex_offset && pending.instances == 1)
                                pending.count += count;
                            else {
                                flush();
                                pending = {first, count, seg.vertex_offset, 1};
                            }
                            stats_.triangles += count / 3;
                        }
                    }
                    for (const Bucket& b : bucket_list) heads[b.slot] = kNone;
                    bucket_list.clear();
                    segs.clear();
                };
                for (size_t k = run; k <= run_end; ++k)
                    if (!buckets || !to_buckets(k)) prepare(k);
                if (buckets) draw_buckets();
                if (do_sort) {
                    // By (key, mesh, primitive). The list is made in mesh and primitive order, and a key's low 16
                    // bits are its mesh's place, so a stable sort by the keys' bits 34 and up gives that order: three
                    // counting passes of ten bits, a sixth of std::sort's work on a city course's 1,500 primitives.
                    // Short lists, and keys that use other bits or meshes past 65,535, take std::sort.
                    u64 used = 0;
                    for (const SortPrim& s : sorted) used |= s.key;
                    if (sorted.size() >= 64 && run_end < 0x10000 && !(used & 0x3FFFF0000ull)) {
                        auto& other = opaque_scratch_;
                        other.resize(sorted.size());
                        SortPrim* from = sorted.data();
                        SortPrim* to = other.data();
                        const size_t n = sorted.size();
                        for (int shift = 34; shift < 64; shift += 10) {
                            if (!((used >> shift) & 0x3FF)) continue; // (all zero there)
                            u32 at[1024] = {};
                            for (size_t q = 0; q < n; ++q) ++at[(from[q].key >> shift) & 0x3FF];
                            u32 sum = 0;
                            for (u32& a : at) {
                                const u32 c = a;
                                a = sum, sum += c;
                            }
                            for (size_t q = 0; q < n; ++q) to[at[(from[q].key >> shift) & 0x3FF]++] = from[q];
                            std::swap(from, to);
                        }
                        if (from != sorted.data()) sorted.swap(other);
                    } else {
                        std::sort(sorted.begin(), sorted.end(), [](const SortPrim& a, const SortPrim& b) {
                            if (a.key != b.key) return a.key < b.key;
                            return a.vis_i != b.vis_i ? a.vis_i < b.vis_i : a.prim_i < b.prim_i;
                        });
                    }
                }
                for (const SortPrim& s : sorted) {
                    if (part_past()) break;
                    draw_prim_one(vis[s.vis_i], vis[s.vis_i].mesh->primitives[s.prim_i], 0, s.flags);
                }
                if (!slices_drawn && run == slice_end) {
                    // (The lists are the run's own: the backdrop's runs use them too.)
                    std::vector<SortPrim> kept_sorted, kept_ordered;
                    kept_sorted.swap(sorted), kept_ordered.swap(ordered);
                    draw_slices();
                    kept_sorted.swap(sorted), kept_ordered.swap(ordered);
                }
                for (const SortPrim& s : ordered) {
                    if (part_past()) break;
                    draw_prim(vis[s.vis_i], vis[s.vis_i].mesh->primitives[s.prim_i], s.half);
                }
                for (size_t k = run; k <= run_end && !part_past(); ++k) draw_blended(vis[k]);
                if (vis[run_end].item->depth_reset) reset_depth();
                return run_end;
            }
        }
        for (const scene::Primitive& p : v.mesh->primitives) {
            if (v.item->alpha < 1.0f) continue;
            if (!prim_blended(p)) draw_prim(v, p);
            else if (split(p)) draw_prim(v, p, 1);
            else if (hole_split(p)) draw_prim(v, p, 3);
        }
        if (v.item->in_order && (i + 1 == vis.size() || !same_run(i + 1))) {
            for (size_t k = run; k <= i; ++k) draw_blended(vis[k]);
            if (v.item->depth_reset) reset_depth();
        }
        return i;
    };
    for (size_t i = 0; i < vis.size() && !part_past(); ++i) {
        if (i >= slice_begin && i < slice_end) { // (drawn after the scenery's solid draws: draw_slices)
            if (!prepassed && i >= prepass_at) prepassed = true, depth_prepass();
            continue;
        }
        i = run_step(i);
    }
    if (!slices_drawn) draw_slices(); // (never: the run after them sorts)
    // The other blended primitives: model order, or back to front by mesh distance.
    std::vector<const Visible*> blended;
    for (const Visible& v : vis)
        if (!v.item->background && !v.item->in_order && !model_order(v) && (solid || v.item->helper))
            for (const scene::Primitive& p : v.mesh->primitives)
                if (prim_blended(p) || v.item->alpha < 1.0f) {
                    blended.push_back(&v);
                    break;
                }
    if (opt.sort_blended)
        std::stable_sort(blended.begin(), blended.end(),
                         [](const Visible* a, const Visible* b) { return a->dist > b->dist; });
    for (const Visible* v : blended) {
        if (part_past()) break;
        draw_blended(*v);
    }
    // The glasses' coverage where nothing covers the picture (the frame alpha the reflections were weighed by
    // there: what is behind shows through the glass), then the cover pass: the alpha 1 (or 0 in transmission
    // pictures) where a car on the frame alpha covers the picture (PipelineKey::cover).
    for (int half : {7, 8})
        for (const auto& [v, p] : glass_drawn) draw_prim_one(*v, *p, half);
    if (covered) alpha_quad(4, opt.transmission);
    flush();
    if (wet_comp) set_wet(false);
    // (The pass as it began, for what draws in it next: the late items' encode.)
    if (slice_set != PassEncoder::kBackdropSlices) enc.set_depth_slice(PassEncoder::kBackdropSlices);
    // Wireframe.
    if (opt.wire != WireMode::Off)
        for (const Visible& v : vis) {
            if (v.item->helper || v.item->background || !v.mesh->line_count) continue;
            if (!bind({BlendMode::Opaque, CullMode::None, true, true})) continue;
            use_mesh(v, true);
            SDL_GPUTextureSamplerBinding sbs[3] = {{ctx_.white_texture(), ctx_.sampler(false, false)},
                                                   {env_tex, ctx_.sampler(true, true)}, sphere_sb};
            bind_samplers(sbs);
            fu.params[0] = -1, fu.params[1] = 1, fu.params[2] = 0, fu.params[3] = 1;
            fu.fog_color[3] = 0;
            fu.wheel_blur[2] = 0; // (no fade)
            push_fragment(fu);
            const s32 voff = v.item->model->draw_vertex_offset(*v.mesh);
            enc.draw(v.mesh->line_count, 1, v.mesh->index_offset + v.mesh->line_first, voff);
            ++stats_.draw_calls;
        }
}

} // namespace gt3r::render
