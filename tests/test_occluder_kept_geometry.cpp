// Optional, no disc. Run with GT3R_TEST_GPU=1 (or debug for SDL's GPU checks, gles for OpenGL ES).
#include "race/occluder.h"
#include "render/gpu_model.h"
#include "test_framework.h"

#include <cmath>
#include <memory>
#include <vector>

using namespace gt3r;
using namespace gt3r::render;

// An occluder filled from an uploaded model's kept geometry (Occluder::add of a GpuModel, the model itself let go: the
// GpuModel made of an rvalue) blocks the segments the one filled from the scene::Model blocks: moved meshes, a cut-out
// with its texture's alpha, glows left out, a second level of detail left out.
TEST(race_occluder_from_kept_geometry) {
    const char* mode = SDL_getenv("GT3R_TEST_GPU");
    const bool debug = mode && SDL_strcmp(mode, "debug") == 0;
    const bool gles = mode && SDL_strcmp(mode, "gles") == 0;
    if (!debug && !gles && (!mode || SDL_strcmp(mode, "1") != 0))
        SKIP("needs GT3R_TEST_GPU and a Vulkan, Metal or OpenGL ES device");
    const bool video = SDL_InitSubSystem(SDL_INIT_VIDEO);
    CHECK(video);
    if (!video) return;
    struct QuitVideo {
        ~QuitVideo() { SDL_QuitSubSystem(SDL_INIT_VIDEO); }
    } quit;
    std::unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)> window(
        SDL_CreateWindow("Render test", 320, 180, SDL_WINDOW_HIDDEN | SDL_WINDOW_NOT_FOCUSABLE), SDL_DestroyWindow);
    CHECK(window);
    if (!window) return;
    GpuOptions gpu;
    gpu.debug = debug;
    gpu.gles = gles;
    gpu.msaa = 1;
    gpu.vsync = false;
    auto ctx = GpuContext::create(window.get(), gpu);
    CHECK(ctx);
    if (!ctx) return;

    u32 seed = 2468;
    auto rnd = [&] { return float((seed = seed * 1664525u + 1013904223u) >> 8) / float(1u << 24); };
    scene::Model m;
    { // a texture with holes: a checker of alpha 0 and 255
        scene::Texture t;
        t.width = t.height = 16;
        std::vector<u32> px(16 * 16);
        for (u32 i = 0; i < px.size(); ++i) px[i] = ((i % 16 / 4 + i / 16 / 4) % 2 ? 0xFF000000u : 0u) | 0x808080u;
        t.rgba = px;
        m.textures.push_back(std::move(t));
    }
    for (int k = 0; k < 6; ++k) {
        scene::Mesh& mesh = m.meshes.emplace_back();
        mesh.lod = k == 5 ? 1 : 0; // (the last: another level of detail, not added)
        mesh.transform[12] = 30.0f * float(k), mesh.transform[13] = float(k), mesh.transform[0] = 1.0f + 0.1f * float(k);
        for (int i = 0; i < 200; ++i) {
            const float c[3] = {rnd() * 40 - 20, rnd() * 20, rnd() * 40 - 20};
            for (int v = 0; v < 3; ++v) {
                scene::Vertex q{};
                for (int a = 0; a < 3; ++a) q.pos[a] = c[a] + (rnd() - 0.5f) * 8;
                q.uv[0] = rnd() * 2, q.uv[1] = rnd() * 2, q.color = 0xFFFFFFFFu;
                q.normal[1] = 1;
                mesh.vertices.push_back(q);
                mesh.indices.push_back(u32(mesh.indices.size()));
            }
        }
        scene::Primitive solid, cut, glow;
        solid.first_index = 0, solid.index_count = 300;
        cut.first_index = 300, cut.index_count = 150, cut.texture = 0, cut.flags = scene::kAlphaTest | scene::kDoubleSided;
        glow.first_index = 450, glow.index_count = 150, glow.flags = scene::kAdditive;
        mesh.primitives = {solid, cut, glow};
    }
    race::Occluder from_model, from_kept;
    from_model.add(m);
    from_model.build();
    const std::vector<scene::Texture> textures = m.textures;
    GpuModel kept(*ctx, std::move(m), true);
    CHECK(kept.valid() && kept.geometry());
    if (!kept.valid() || !kept.geometry()) return;
    from_kept.add(kept, 0, &textures);
    from_kept.build();
    CHECK(from_model.triangles() == 5 * 150);
    CHECK(from_kept.triangles() == from_model.triangles());
    int differ = 0, hits = 0;
    for (int i = 0; i < 20000; ++i) {
        const Vec3 a{rnd() * 220 - 40, rnd() * 40 - 5, rnd() * 80 - 40}, b{rnd() * 220 - 40, rnd() * 40 - 5, rnd() * 80 - 40};
        const bool want = from_model.segment_blocked(a, b);
        hits += want;
        differ += from_kept.segment_blocked(a, b) != want;
    }
    CHECK(differ == 0);
    CHECK(hits > 2000 && hits < 18000);
    CHECK(SDL_WaitForGPUIdle(ctx->device()));
}
