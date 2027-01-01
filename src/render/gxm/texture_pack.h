#pragma once
// The Vita's texture memory (render/gxm/gpu3d.cpp), worked out on any platform: RGBA8 pictures packed as GXM samples them.
// A texture of 16 or 256 colours at most (the GS's CLUT textures, decoded) becomes P4 or P8 again, losslessly, its mip
// levels quantized to the same palette; power-of-two sizes are swizzled (Morton order, GXM's SCE_GXM_TEXTURE_SWIZZLED:
// x in the odd bits, y in the even, over squares of the smaller side), their levels packed one after another.

#include "base/bytes.h"

#include <cstddef>
#include <vector>

namespace gt3r::render::gxm {

// Up to 256 colours and their indices, found by an open-addressed hash.
class Palette {
public:
    // The distinct colours of `n` texels, in order of first appearance: false when there are more than `cap` (<= 256).
    bool build(const u32* rgba, size_t n, unsigned cap);
    unsigned size() const { return count_; }
    const u32* colors() const { return colors_; }
    // The colour's index: its own when in the palette, else the nearest (RGBA distance, alpha weighing most; for a
    // level's means).
    u8 index(u32 rgba) const;

private:
    int find(u32 rgba) const;
    u32 colors_[256] = {};
    unsigned count_ = 0;
    u32 keys_[1024] = {};
    u16 slots_[1024] = {}; // index + 1; 0: empty
};

// Where texel (x, y) of a w x h level sits in a swizzled texture (both powers of two).
inline u32 swizzled_index(u32 x, u32 y, u32 w, u32 h) {
    auto spread = [](u32 v) { // bit i to bit 2i (v < 65536)
        v = (v | (v << 8)) & 0x00FF00FFu;
        v = (v | (v << 4)) & 0x0F0F0F0Fu;
        v = (v | (v << 2)) & 0x33333333u;
        v = (v | (v << 1)) & 0x55555555u;
        return v;
    };
    const u32 side = w < h ? w : h;
    u32 bits = 0;
    while ((1u << bits) < side) ++bits;
    const u32 square = (x >> bits) | (y >> bits);
    return (square << (2 * bits)) | (spread(x & (side - 1)) << 1) | spread(y & (side - 1));
}

inline bool power_of_two(u32 v) { return v && (v & (v - 1)) == 0; }

// The layout of a texture's levels: byte offsets from its start, and the total.
struct TextureLayout {
    bool swizzled = false;
    unsigned bits = 32; // a texel's: 4, 8 or 32
    unsigned levels = 1;
    u32 stride = 0;     // texels a row (linear: level 0 only)
    size_t offsets[16] = {};
    size_t bytes = 0;
};
// Power-of-two sizes swizzled with `levels` levels; other sizes linear, one level (rows of align(w, 8) texels).
TextureLayout texture_layout(u32 w, u32 h, unsigned bits, unsigned levels);

// One level (lw x lh, `rgba`) written at `dst` in the layout: texels, or the palette's indices (P4: the first of two
// texels in the low nibble).
void pack_level(const TextureLayout& layout, const u32* rgba, u32 lw, u32 lh, const Palette* palette, u8* dst);

} // namespace gt3r::render::gxm
