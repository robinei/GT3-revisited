// PlayStation Vita: the heap's bytes in use and the most in use since asked (memory::heap_peak), for the memory log's
// loads. newlib's heap never gives its room back and nothing pages, so the most a load holds at once is what has to fit.
// The linker sends every allocation and release of newlib's heap here (--wrap, cmake/Vita.cmake): malloc, free, operator
// new and the rest come through these two. (A realloc that grows a block where it lies is not seen; C++ does not.)

#if defined(__vita__)

#include "platform/memory_usage.h"

#include <atomic>
#include <malloc.h>
#include <reent.h>

namespace {

std::atomic<long> g_in_use{0}, g_most{0};

} // namespace

extern "C" void* __real__malloc_r(struct _reent* r, size_t n);
extern "C" void __real__free_r(struct _reent* r, void* p);

extern "C" void* __wrap__malloc_r(struct _reent* r, size_t n) {
    void* p = __real__malloc_r(r, n);
    if (p) {
        const long size = long(malloc_usable_size(p));
        const long now = g_in_use.fetch_add(size, std::memory_order_relaxed) + size;
        long most = g_most.load(std::memory_order_relaxed);
        while (now > most && !g_most.compare_exchange_weak(most, now, std::memory_order_relaxed)) {
        }
    }
    return p;
}

extern "C" void __wrap__free_r(struct _reent* r, void* p) {
    if (p) g_in_use.fetch_sub(long(malloc_usable_size(p)), std::memory_order_relaxed);
    __real__free_r(r, p);
}

namespace gt3r::memory {

std::uint64_t heap_peak(bool restart) {
    const long most = restart ? g_most.exchange(g_in_use.load(std::memory_order_relaxed)) : g_most.load();
    return most > 0 ? std::uint64_t(most) : 0;
}

} // namespace gt3r::memory

#endif
