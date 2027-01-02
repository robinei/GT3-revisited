#include "render/gxm/texture_pack.h"

#include <algorithm>
#include <cstring>

namespace gt3r::render::gxm {

namespace {
u32 hash(u32 v) { return (v * 0x9E3779B1u) >> 22; } // 10 bits: keys_'s slots
} // namespace

int Palette::find(u32 rgba) const {
    for (u32 s = hash(rgba);; s = (s + 1) & 1023u) {
        if (!slots_[s]) return -1;
        if (keys_[s] == rgba) return slots_[s] - 1;
    }
}

bool Palette::build(const u32* rgba, size_t n, unsigned cap) {
    count_ = 0;
    std::memset(slots_, 0, sizeof slots_);
    u32 last = 0;
    bool have_last = false;
    for (size_t i = 0; i < n; ++i) {
        const u32 c = rgba[i];
        if (have_last && c == last) continue; // (runs of one colour: most texels)
        last = c, have_last = true;
        u32 s = hash(c);
        while (slots_[s] && keys_[s] != c) s = (s + 1) & 1023u;
        if (slots_[s]) continue;
        if (count_ == cap) return false;
        keys_[s] = c;
        slots_[s] = u16(count_ + 1);
        colors_[count_++] = c;
    }
    return true;
}

u8 Palette::index(u32 rgba) const {
    const int own = find(rgba);
    if (own >= 0) return u8(own);
    unsigned best = 0;
    u32 best_d = ~0u;
    const int r = int(rgba & 0xFF), g = int((rgba >> 8) & 0xFF), b = int((rgba >> 16) & 0xFF), a = int(rgba >> 24);
    for (unsigned i = 0; i < count_; ++i) {
        const u32 p = colors_[i];
        // Alpha weighs 16 times a colour channel: a mean at a cut-out's edge keeps the side of the alpha test it is on
        // (an opaque entry for a half-covered texel drew a dark fringe round alpha-tested tyres).
        const int er = r - int(p & 0xFF), eg = g - int((p >> 8) & 0xFF), eb = b - int((p >> 16) & 0xFF), ea = a - int(p >> 24);
        const u32 d = u32(er * er + eg * eg + eb * eb) + u32(ea * ea) * 16u;
        if (d < best_d) best_d = d, best = i;
    }
    return u8(best);
}

TextureLayout texture_layout(u32 w, u32 h, unsigned bits, unsigned levels) {
    TextureLayout l;
    l.bits = bits;
    l.swizzled = power_of_two(w) && power_of_two(h);
    if (!l.swizzled) {
        l.levels = 1;
        l.stride = (w + 7u) & ~7u;
        l.bytes = (size_t(l.stride) * h * bits + 7) / 8;
        return l;
    }
    l.levels = std::clamp(levels, 1u, 16u);
    l.stride = w;
    size_t at = 0;
    for (unsigned k = 0; k < l.levels; ++k) {
        l.offsets[k] = at;
        at += (size_t(std::max(w >> k, 1u)) * std::max(h >> k, 1u) * bits + 7) / 8;
    }
    l.bytes = (at + 3) & ~size_t(3);
    return l;
}

namespace {
// The palette's indices of a level's colours, kept by colour: a level's means (often not the palette's own, each then
// measured against every entry) repeat across it.
class Indices {
public:
    explicit Indices(const Palette* p) : palette_(p) {}
    u8 operator()(u32 c) {
        const u32 s = (c * 0x9E3779B1u) >> (32 - kBits);
        if (index_[s] && keys_[s] == c) return u8(index_[s] - 1);
        const u8 i = palette_->index(c);
        keys_[s] = c, index_[s] = u16(i + 1);
        return i;
    }

private:
    static constexpr unsigned kBits = 11;
    const Palette* palette_;
    u32 keys_[1u << kBits];
    u16 index_[1u << kBits] = {}; // index + 1; 0: empty
};
} // namespace

void pack_level(const TextureLayout& layout, const u32* rgba, u32 lw, u32 lh, const Palette* palette, u8* dst) {
    const unsigned bits = layout.bits;
    Indices index(palette); // (the palette's own index of each colour, kept)
    if (!layout.swizzled) {
        const size_t row = (size_t(layout.stride) * bits + 7) / 8;
        for (u32 y = 0; y < lh; ++y) {
            u8* out = dst + row * y;
            const u32* in = rgba + size_t(y) * lw;
            if (bits == 32) std::memcpy(out, in, size_t(lw) * 4);
            else if (bits == 8) for (u32 x = 0; x < lw; ++x) out[x] = index(in[x]);
            else {
                std::memset(out, 0, row);
                for (u32 x = 0; x < lw; ++x) out[x / 2] |= u8(index(in[x]) << (x % 2 * 4));
            }
        }
        return;
    }
    if (bits == 4) std::memset(dst, 0, (size_t(lw) * lh + 1) / 2);
    for (u32 y = 0; y < lh; ++y)
        for (u32 x = 0; x < lw; ++x) {
            const u32 at = swizzled_index(x, y, lw, lh), c = rgba[size_t(y) * lw + x];
            if (bits == 32) std::memcpy(dst + size_t(at) * 4, &c, 4);
            else if (bits == 8) dst[at] = index(c);
            else dst[at / 2] |= u8(index(c) << (at % 2 * 4));
        }
}

} // namespace gt3r::render::gxm
