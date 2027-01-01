// render/gxm/range_allocator.h (the Vita's GPU memory pools, tested on any platform): first fit, alignment, a full pool,
// and freed ranges merging back into one whatever the order of release.

#include "render/gxm/range_allocator.h"
#include "test_framework.h"

#include <algorithm>
#include <random>
#include <vector>

using gt3r::render::gxm::RangeAllocator;

TEST(gxm_range_allocator_aligns_and_fills) {
    RangeAllocator a(1024);
    const auto x = a.allocate(10, 1);
    const auto y = a.allocate(100, 64);
    CHECK(x && *x == 0);
    CHECK(y && *y == 64);
    CHECK(a.in_use() == 110);
    const auto gap = a.allocate(50, 1); // the hole before y
    CHECK(gap && *gap == 10);
    CHECK(!a.allocate(2000));
    CHECK(!a.allocate(16, 3)); // not a power of two
    CHECK(!a.allocate(0));
    CHECK(!a.release(5)); // not an allocation
}

TEST(gxm_range_allocator_merges_in_any_order) {
    RangeAllocator a(1 << 20);
    std::mt19937 rng(7);
    for (int round = 0; round < 20; ++round) {
        std::vector<size_t> held;
        for (int i = 0; i < 200; ++i)
            if (auto at = a.allocate(1 + rng() % 4000, size_t(1) << (rng() % 9))) held.push_back(*at);
        CHECK(!held.empty());
        std::shuffle(held.begin(), held.end(), rng);
        for (size_t at : held) CHECK(a.release(at));
        CHECK(a.in_use() == 0);
        CHECK(a.free_ranges() == 1);
        CHECK(a.largest_free() == a.size());
    }
}
