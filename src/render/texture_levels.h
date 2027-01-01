#pragma once
// A texture's smaller levels as GpuContext makes them, for the devices' uploads (gpu_context_prepare.cpp). Not for other code.
#include "base/bytes.h"

#include <cstddef>
#include <vector>

namespace gt3r::render {

struct CutCoverage {
    bool on = false;
    u32 ref = 0;
    size_t pass = 0, count = 0; // level 0's texels that pass, of all
};
CutCoverage cut_coverage(const u32* rgba, size_t n, u8 ref);
// `level` (n texels) scaled in alpha towards level 0's share of its texels reaching the threshold.
void keep_coverage(std::vector<u32>& level, const CutCoverage& c);
// The level under `rgba` (w x h): each texel the mean of four.
void half_size_into(const u32* rgba, u32 w, u32 h, std::vector<u32>& out);

} // namespace gt3r::render
