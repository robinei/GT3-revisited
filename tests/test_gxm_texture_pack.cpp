// render/gxm/texture_pack.h (the Vita's texture memory, tested on any platform): palettes found losslessly or refused,
// a level's means quantized to the nearest colour, GXM's swizzle order and the levels' offsets, P4's nibble order.

#include "render/gxm/texture_pack.h"
#include "test_framework.h"

#include <vector>

using namespace gt3r;
using namespace gt3r::render::gxm;

TEST(gxm_palette_keeps_the_colours_or_refuses) {
    std::vector<u32> px;
    for (u32 i = 0; i < 1000; ++i) px.push_back(0xFF000000u | (i % 200) * 0x010203u);
    Palette p;
    CHECK(p.build(px.data(), px.size(), 256));
    CHECK(p.size() == 200);
    for (u32 c : px) CHECK(p.colors()[p.index(c)] == c);
    CHECK(!p.build(px.data(), px.size(), 16));
    const u32 two[] = {0xFF0000FFu, 0xFFFF0000u};
    CHECK(p.build(two, 2, 16));
    CHECK(p.index(0xF00000F0u) == 0); // nearest: the red-ish mean to red
    CHECK(p.index(0xFFF00010u) == 1);
    const u32 cut[] = {0xFF000000u, 0x00FFFFFFu}; // opaque black, transparent white
    CHECK(p.build(cut, 2, 16));
    CHECK(p.index(0x70404040u) == 1); // a mean at the edge, less than half covered: transparent, not opaque black
}

TEST(gxm_swizzle_follows_morton_order_over_squares) {
    // 4 x 4: y in bit 0, x in bit 1, then bits 2, 3 likewise.
    CHECK(swizzled_index(0, 1, 4, 4) == 1);
    CHECK(swizzled_index(1, 0, 4, 4) == 2);
    CHECK(swizzled_index(1, 1, 4, 4) == 3);
    CHECK(swizzled_index(2, 0, 4, 4) == 8);
    CHECK(swizzled_index(3, 3, 4, 4) == 15);
    // 8 x 2: four 2 x 2 squares, left to right.
    CHECK(swizzled_index(2, 0, 8, 2) == 4);
    CHECK(swizzled_index(7, 1, 8, 2) == 15);
    // 2 x 8: four squares, top to bottom.
    CHECK(swizzled_index(0, 2, 2, 8) == 4);
}

TEST(gxm_texture_layout_packs_levels) {
    const TextureLayout l = texture_layout(64, 32, 4, 7); // P4 64 x 32, down to 1 x 1
    CHECK(l.swizzled && l.levels == 7);
    CHECK(l.offsets[1] == 64 * 32 / 2);
    CHECK(l.offsets[2] == l.offsets[1] + 32 * 16 / 2);
    CHECK(l.offsets[6] == l.offsets[5] + 1); // 2 x 1: one byte
    CHECK(l.bytes == ((l.offsets[6] + 1 + 3) & ~size_t(3)));
    const TextureLayout n = texture_layout(100, 60, 32, 7); // not a power of two: linear, one level
    CHECK(!n.swizzled && n.levels == 1 && n.stride == 104 && n.bytes == 104 * 60 * 4);
}

TEST(gxm_p4_puts_the_first_texel_in_the_low_nibble) {
    const u32 px[4] = {0xFF000000u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFF000000u}; // 2 x 2
    Palette p;
    CHECK(p.build(px, 4, 16));
    const TextureLayout l = texture_layout(2, 2, 4, 1);
    u8 out[2] = {0xAA, 0xAA};
    pack_level(l, px, 2, 2, &p, out);
    // Swizzled order: (0,0), (0,1), (1,0), (1,1) = black, white, white, black.
    CHECK(out[0] == 0x10);
    CHECK(out[1] == 0x01);
}

TEST(gxm_levels_take_each_texels_nearest_colour) {
    // A level of means (few of them the palette's own, many repeated, some sharing a slot of the kept indices) packed as each
    // texel's own nearest entry would be, in both layouts.
    std::vector<u32> base, level;
    for (u32 i = 0; i < 200; ++i) base.push_back(0xFF000000u | (i * 0x01030507u & 0x00FFFFFFu));
    Palette p;
    CHECK(p.build(base.data(), base.size(), 256));
    u32 seed = 1;
    for (u32 i = 0; i < 64 * 64; ++i) {
        seed = seed * 1103515245u + 12345u;
        level.push_back(i % 3 == 0 ? base[(seed >> 16) % 200] : ((seed >> 8) % 50) * 0x01010101u);
    }
    for (const u32 w : {64u, 60u}) {
        const TextureLayout l = texture_layout(w, 64, 8, 1);
        std::vector<u8> out(l.bytes, 0);
        pack_level(l, level.data(), w, 64, &p, out.data());
        bool same = true;
        for (u32 y = 0; y < 64; ++y)
            for (u32 x = 0; x < w; ++x) {
                const size_t at = l.swizzled ? swizzled_index(x, y, w, 64) : size_t(y) * l.stride + x;
                same = same && out[at] == p.index(level[size_t(y) * w + x]);
            }
        CHECK(same);
    }
}
