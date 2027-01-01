#pragma once

// View3D's own helpers, shared by its files: view3d.cpp (the passes and their targets) and view3d_encode.cpp (the draws).
// Not for other code.
#include "render/view3d.h"
#include "render/guard_band.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace gt3r::render::view3d_internal {


// The depth targets' clear: the far plane (the depth is reversed, see render::perspective).
inline constexpr float kFarDepth = 0.0f;

// Uniform blocks; layouts match model.vert / model.frag (std140).
struct VertexUniforms {
    float mvp[16];
    float model[16];
    float normal_mat[16];
    float view_z[4]; // the view matrix's z row (eye-space z of a world point)
    float fog[4];    // GT3 fog: x distance A, y 1 - minimum visibility, z = 1 on; w > 0: GT3's
                     // guard band (DrawItem::guard_band), its near plane in the item's eye space
    float far_clip[4]; // x > 0: GT3's far plane in the item's eye space (DrawOptions::far_clip)
    float spin_axis[4];  // DrawItem::spin_turn's copies (model space): the axle, w the turn between copies
    float spin_pivot[4]; // a point on the axle
};
// model.vert's VertexLighting (slot 1): GT3's VU lighting per vertex.
struct VertexLighting {
    float eye_dir[4]; // towards the viewer (world), w = 1: on; w = 2: the viewer's position (local
                      // viewer); w = 3 / 4: environment pass kind 2 / 3, xyz = the camera's position
    float light_dir[4][4];
    float light_diffuse[4][4];
    float light_specular[4][4];
    float light_ambient[4];
    float mat_ambient[4];
    float mat_diffuse[4];
    float mat_specular[4];
    float mat_emission[4];
    // Environment passes: the VU's rows (kind 2: the view rotation, x the modelview scale; kind 3:
    // the panorama's yaw), the weight rows C0 / C1, and kind 3's constants (x = 0.875 - (g + 1) / 8,
    // y = EC0 / 6, z = 0.5 + EC4).
    float env_rows[3][4];
    float env_c0[4];
    float env_c1[4];
    float env_pano[4];
    float vertex_color[4]; // x = 1: the RGB are GS bytes, scaled by 255/128 (scene::kVertexColor2x)
};
struct FragmentUniforms {
    float light_dir[4];
    float camera_pos[4];
    float params[4]; // alpha ref, unlit, env strength, flat colour
    float flat_color[4]; // wireframe colour; mode 6: the taps' Gaussian spreads; mode 5: w = 1 the haze at the field's size
    float fog_color[4];  // rgb, w = enabled
    float fog_params[4]; // start, 1 / (end - start), max amount
    float tint[4];       // final colour multiplier
    float view_row0[4];  // rows 0 and 1 of the view matrix (sphere-mapped primitives)
    float view_row1[4];
    float grade[4];      // color-grade curve g (rgb), saturation (w, applied after the curve)
    float light_ambient[4]; // rgb, w: 1 = GT3 car lighting
    float light_diffuse[4]; // rgb
    float env_sky[4];       // rgb, w: reflection Fresnel C1
    float env_horizon[4];
    float env_ground[4];
    float light_specular[4]; // rgb
    float mat_ambient[4];    // rgb, w: 1 = material valid
    float mat_diffuse[4];    // rgb, w: scale
    float mat_specular[4];   // rgb, w: exponent (0 = none)
    float mat_emission[4];
    float light2_dir[4]; // w: 1 = enabled
    float light2_diffuse[4];
    float light2_specular[4];
    float light3_dir[4];
    float light3_diffuse[4];
    float light3_specular[4];
    float light4_dir[4];
    float light4_diffuse[4];
    float light4_specular[4];
    float grade2[4]; // x black, y white, z the grade: 0 off, 1 the curve, 2 the app's table; w 1 = alpha = coverage
    float env_c0[4]; // reflection weight rows (scene::Primitive::env_c0/c1); c0.w = 1: valid
    float env_c1[4]; // car reflection passes: w = scene::Primitive::under_alpha (params x: under_ref)
    float output[4]; // x = 1: quantise the colour to 5 bits per channel (DrawOptions::quantize_rgb5);
                     // y = 1: the vertex colour is linear in screen space (DrawItem::guard_band);
                     // z = 1: the bound texture filtered as the GS does (DrawItem::gs_bilinear);
                     // w = 1: a car reflection drawn only below full reflectivity (kDestAlphaTest)
    float wheel_blur[4];  // DrawItem::wheel_blur: x mode, y the rim's mip level; z DrawItem::fade (0 = none, < 0 fade_leaving's); w spin copies' cells
    float wheel_steps[4]; // DrawItem::wheel_steps
    float uv_region[4];   // scene::Primitive::uv_region (the model's textures; zero: none)
    float picture[4];     // DrawOptions::picture_scale: the colour c leaves as c + c x - y (0, 0: as it is)
};
struct FastFragmentUniforms {
    float params[4];    // x: alpha ref (<0 off, >=2 inverted), y: unlit, z: guard_band
    float fog_color[4]; // rgb: fog colour * 255, w: fog enabled
    float picture[4];   // x: (1 + picture_x) / 255, y: picture_y, z: sampler anisotropy (FAST_UVR)
    float uv_region[4]; // FAST_UVR only
    float tex_size[4];  // FAST_UVR only: xy size in texels, zw 1 / size (first 48B for FAST, 80B for FAST_UVR)
};

// Frustum planes of `vp` (clip depth 0..w, far..near): w+x, w-x, w+y, w-y, z, w-z, normalised.
inline void frustum_planes(const Mat4& vp, float planes[6][4]) {
    for (int i = 0; i < 4; ++i) {
        float r0 = vp.at(0, i), r1 = vp.at(1, i), r2 = vp.at(2, i), r3 = vp.at(3, i);
        planes[0][i] = r3 + r0, planes[1][i] = r3 - r0, planes[2][i] = r3 + r1;
        planes[3][i] = r3 - r1, planes[4][i] = r2, planes[5][i] = r3 - r2;
    }
    for (int k = 0; k < 6; ++k) {
        float* p = planes[k];
        float l = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
        if (l > 0)
            for (int i = 0; i < 4; ++i) p[i] /= l;
    }
}

// `a` is the identity (as most items' and meshes' transforms are): place() then skips the products.
inline bool mat4_is_id(const Mat4& a) {
    return a.m[0] == 1.0f && a.m[5] == 1.0f && a.m[10] == 1.0f && a.m[15] == 1.0f &&
           a.m[1] == 0.0f && a.m[2] == 0.0f && a.m[3] == 0.0f && a.m[4] == 0.0f &&
           a.m[6] == 0.0f && a.m[7] == 0.0f && a.m[8] == 0.0f && a.m[9] == 0.0f &&
           a.m[11] == 0.0f && a.m[12] == 0.0f && a.m[13] == 0.0f && a.m[14] == 0.0f;
}

// The sphere lies wholly beyond one of the planes (frustum_planes), by more than `margin`.
inline bool sphere_outside_frustum(const float planes[6][4], const Vec3& c, float r, float margin = 1e-3f) {
    const float nr = -(r + margin);
    for (int k = 0; k < 6; ++k) {
        const float* p = planes[k];
        if (p[0] * c.x + p[1] * c.y + p[2] * c.z + p[3] < nr) return true;
    }
    return false;
}

// A mesh where an item puts it: its world transform, bounding sphere and distance from the eye.
struct Placed {
    Mat4 world;
    Vec3 center;
    float radius = 0, dist = 0;
    float scale = 1; // the world transform's largest axis scale
};
inline Placed place(const DrawItem& item, const GpuModel::MeshInfo& mesh, const Vec3& eye) {
    Placed m;
    const bool mesh_id = mat4_is_id(mesh.transform);
    const bool item_id = mat4_is_id(item.transform);
    m.world = mesh_id ? item.transform : (item_id ? mesh.transform : (item.transform * mesh.transform));
    m.center = (mesh_id && item_id) ? mesh.center : m.world.transform_point(mesh.center);
    if (!mesh_id || !item_id) {
        float sc2 = 0.0f;
        for (int col = 0; col < 3; ++col) {
            const float x = m.world.at(0, col), y = m.world.at(1, col), z = m.world.at(2, col);
            sc2 = std::max(sc2, x * x + y * y + z * z);
        }
        m.scale = std::sqrt(sc2);
    }
    m.radius = mesh.radius * m.scale;
    m.dist = length(m.center - eye);
    return m;
}



inline int item_lod(const DrawItem& item, const DrawOptions& opt) { return item.lod == -2 ? opt.lod : item.lod; }

// A point's depth in front of the eye (the view's -z).
inline float eye_depth(const Mat4& view, const Vec3& p) {
    return -(view.at(2, 0) * p.x + view.at(2, 1) * p.y + view.at(2, 2) * p.z + view.at(2, 3));
}

// Whether model.frag's PLAIN variant draws a primitive (PipelineKey::plain): no per-fragment fog,
// no environment but a course's per-vertex one, GT3's lighting per vertex or none.
inline bool plain_pass(const DrawItem& item, const scene::Primitive& p, const DrawOptions& opt) {
    if ((opt.fog && !opt.fog_gt3) || (p.flags & scene::kDepthOnly)) return false;
    if (p.flags & scene::kEnvironmentMap) {
        const bool textured =
            item.texture || (p.texture >= 0 && item.model->textures()[size_t(p.texture)].has_texture());
        if (!item.sphere_map || !textured || p.env_kind == 0) return false;
    }
    return (p.flags & scene::kUnlit) || p.material.valid;
}

// Whether an item resets the depth after it (DrawItem::depth_reset: the pass needs the quad).
inline bool has_depth_reset(const std::vector<DrawItem>& items) {
    return std::any_of(items.begin(), items.end(), [](const DrawItem& i) { return i.depth_reset; });
}

// How much nearer an item's depth is than its distance for the clip planes (DrawItem::modelview_scale
// x DrawItem::depth_scale).
inline float clip_scale(const DrawItem& item) { return std::max(item.modelview_scale * item.depth_scale, 1e-6f); }

// The draw distance and frustum culling of encode, and GT3's far plane: its VU culls what lies
// wholly beyond.
inline bool culled(const DrawItem& item, const Placed& m, const DrawOptions& opt, const float planes[6][4], const Mat4& view) {
    if (item.background || item.helper) return false;
    const float max_dist = item.draw_distance >= 0 ? item.draw_distance : opt.draw_distance;
    if (max_dist > 0 && m.dist - m.radius > max_dist) return true;
    const float far = item_far(item, opt);
    if (far > 0 && eye_depth(view, m.center) - m.radius > far) return true;
    return opt.frustum_cull && sphere_outside_frustum(planes, m.center, m.radius, 0.0f);
}

// Calls f(i) for the item's meshes (indices into its model's meshes()) in draw order: the meshes
// of DrawItem::nodes in the list's order, or every mesh in model order.
template <class F>
inline void for_each_mesh(const DrawItem& item, F&& f) {
    if (!item.nodes) {
        for (size_t i = 0; i < item.model->meshes().size(); ++i) f(i);
        return;
    }
    for (u16 n : *item.nodes)
        for (u32 i : item.model->node_meshes(n)) f(size_t(i));
}

// DrawItem::far_whole: whether any of the item's meshes reaches past GT3's far plane.
inline bool reaches_past_far(const DrawItem& item, const DrawOptions& opt, const Mat4& view, const Vec3& eye) {
    const float far = item_far(item, opt);
    if (!item.far_whole || far <= 0) return false;
    const int lod = item_lod(item, opt);
    bool past = false;
    for_each_mesh(item, [&](size_t i) {
        const GpuModel::MeshInfo& mesh = item.model->meshes()[i];
        if (past || (lod >= 0 && mesh.lod != lod)) return;
        const Placed m = place(item, mesh, eye);
        past = eye_depth(view, m.center) + m.radius > far;
    });
    return past;
}

// inside_guard_band's planes, made once for one view and pair of planes (upload_clipped tests many
// spheres against them): the same values, the same test.
struct GuardBand {
    float p[6][4];
    float l[6];
    int n = 0;
    GuardBand(const Mat4& vp, float near_w, float far_w) {
        // The planes w - near, 2 w - x, 2 w + x, 2 w - y, 2 w + y, far - w (positive inside).
        const float kw[6] = {1, 2, 2, 2, 2, -1}, kx[6] = {0, -1, 1, 0, 0, 0}, ky[6] = {0, 0, 0, -1, 1, 0};
        n = far_w > 0 ? 6 : 5;
        for (int k = 0; k < n; ++k) {
            float* q = p[k];
            for (int i = 0; i < 4; ++i) q[i] = kw[k] * vp.at(3, i) + kx[k] * vp.at(0, i) + ky[k] * vp.at(1, i);
            if (k == 0) q[3] -= near_w;
            if (k == 5) q[3] += far_w;
            l[k] = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
        }
    }
    bool inside(const Vec3& c, float r) const {
        for (int k = 0; k < n; ++k) {
            const float* q = p[k];
            if (q[0] * c.x + q[1] * c.y + q[2] * c.z + q[3] < r * l[k]) return false;
        }
        return true;
    }
};
// Whether a sphere is past the near plane, before the far plane (far_w > 0) and inside the guard
// band (|x|, |y| <= 2 w) of `vp`: none of its triangles is clipped.
inline bool inside_guard_band(const Mat4& vp, const Vec3& c, float r, float near_w, float far_w) {
    return GuardBand(vp, near_w, far_w).inside(c, r);
}

// upload_clipped's vertices in clip space (x, y, w) and GT3's VU flags for them: 0x40 outside the
// guard band (with a margin), then bits 0-5 the planes the vertex is beyond (+x, -x, +y, -y, far,
// near); 0 inside. Over vertices [lo, end) of positions in runs (px, py, pz), written in runs too,
// without branches so the compiler makes it a vector loop. Each vertex's arithmetic is the same
// expression as ever (the same rounding, and the same FMA contraction where the compiler makes one).
struct ClipXform {
    float m00, m01, m02, m03, m10, m11, m12, m13, m30, m31, m32, m33;
    float near_w, far_w, near_guard, far_guard;
};
inline void clip_transform(const ClipXform& x, const float* __restrict px, const float* __restrict py,
                    const float* __restrict pz, float* __restrict cxs, float* __restrict cys, float* __restrict cws,
                    u8* __restrict flags, size_t lo, size_t end) {
    const float m00 = x.m00, m01 = x.m01, m02 = x.m02, m03 = x.m03;
    const float m10 = x.m10, m11 = x.m11, m12 = x.m12, m13 = x.m13;
    const float m30 = x.m30, m31 = x.m31, m32 = x.m32, m33 = x.m33;
    const float near_w = x.near_w, far_w = x.far_w, near_guard = x.near_guard, far_guard = x.far_guard;
    const u32 far_on = far_w > 0 ? 1 : 0;
    for (size_t k = lo; k < end; ++k) {
        const float q0 = px[k], q1 = py[k], q2 = pz[k];
        const float cx = m00 * q0 + m01 * q1 + m02 * q2 + m03;
        const float cy = m10 * q0 + m11 * q1 + m12 * q2 + m13;
        const float cw = m30 * q0 + m31 * q1 + m32 * q2 + m33;
        cxs[k] = cx, cys[k] = cy, cws[k] = cw;
        const float w2 = 2.0f * cw * (1.0f - 1e-4f);
        const float aw = std::fabs(cw);
        const u32 out = u32(cw < near_guard) | u32(std::fabs(cx) > w2) | u32(std::fabs(cy) > w2) |
                        (far_on & u32(cw > far_guard));
        const u32 bits = u32(cx > aw) | u32(cx < -aw) << 1 | u32(cy > aw) << 2 | u32(cy < -aw) << 3 |
                         (far_on & u32(cw > far_w)) << 4 | u32(cw < near_w) << 5;
        flags[k] = u8((0x40 | bits) & (0u - out));
    }
}


// The FIX of DrawOptions::picture_scale's multiply: min(255, 128 x scale); 128 (none) below 1.
inline int picture_fix(float scale) { return std::clamp(int(std::floor(128.0f * scale)), 128, 255); }

// The two multiplies on a pixel as model.frag does them, c + c x - y (c and y in 0..1): the item's own (Cd x pre) >> 7, then the
// picture's (Cd x fix) >> 7. Exact where the GS's results lie on a line: fix 255 alone, 2 c - 1; pre 127 alone, c - 1; both,
// 2 c - 3 (levels 0..128, all a half-strength frame holds). A pass that adds to the frame adds its share at the line's slope
// (x 255 / 128 for a slope of 2: the rounded sum is the GS's for shares below 64). Otherwise the product, rounded where it is
// stored.
inline void picture_coefficients(int pre, int fix, bool adds, float& x, float& y) {
    if (pre == 127 && fix == 255) x = adds ? 127.0f / 128.0f : 1.0f, y = adds ? 0.0f : 3.0f / 255.0f;
    else if (pre == 127 && fix == 128) x = 0, y = adds ? 0.0f : 1.0f / 255.0f;
    else if (!adds && pre == 128 && fix == 255) x = 1, y = 1.0f / 255.0f;
    else x = float(pre) * float(fix) / 16384.0f - 1.0f, y = 0;
}

} // namespace gt3r::render::view3d_internal
