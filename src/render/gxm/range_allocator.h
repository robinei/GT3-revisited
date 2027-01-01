#pragma once

// Offsets in a fixed range, handed out first-fit and given back in any order (render/gxm: the GPU's memory pools, which
// are allocated once at start-up so that nothing allocates from the system in a frame). Only bookkeeping: the caller
// adds the offset to the pool's base. Neighbouring free ranges merge. Not thread-safe.

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>

namespace gt3r::render::gxm {

class RangeAllocator {
public:
    explicit RangeAllocator(size_t size = 0) { reset(size); }

    void reset(size_t size) {
        free_.clear(), used_.clear();
        size_ = size, in_use_ = 0;
        if (size) free_.emplace(0, size);
    }

    // `align` a power of two. Nothing when no free range holds it.
    std::optional<size_t> allocate(size_t bytes, size_t align = 16) {
        if (!bytes || align == 0 || (align & (align - 1))) return std::nullopt;
        for (auto it = free_.begin(); it != free_.end(); ++it) {
            const size_t start = it->first, end = start + it->second;
            const size_t at = (start + align - 1) & ~(align - 1);
            if (at + bytes > end || at + bytes < at) continue;
            free_.erase(it);
            if (at > start) free_.emplace(start, at - start);
            if (at + bytes < end) free_.emplace(at + bytes, end - (at + bytes));
            used_.emplace(at, bytes);
            in_use_ += bytes;
            return at;
        }
        return std::nullopt;
    }

    // An offset allocate() returned; anything else is ignored (false).
    bool release(size_t offset) {
        const auto u = used_.find(offset);
        if (u == used_.end()) return false;
        size_t start = offset, bytes = u->second;
        used_.erase(u);
        in_use_ -= bytes;
        auto next = free_.lower_bound(start);
        if (next != free_.end() && next->first == start + bytes) bytes += next->second, next = free_.erase(next);
        if (next != free_.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == start) start = prev->first, bytes += prev->second, free_.erase(prev);
        }
        free_.emplace(start, bytes);
        return true;
    }

    size_t size() const { return size_; }
    size_t in_use() const { return in_use_; }
    size_t largest_free() const {
        size_t best = 0;
        for (const auto& [at, bytes] : free_) best = bytes > best ? bytes : best;
        return best;
    }
    size_t free_ranges() const { return free_.size(); }

private:
    std::map<size_t, size_t> free_; // offset -> bytes
    std::map<size_t, size_t> used_;
    size_t size_ = 0, in_use_ = 0;
};

} // namespace gt3r::render::gxm
