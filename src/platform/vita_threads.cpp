// PlayStation Vita: a thread made without attributes (every std::thread and std::async) gets a stack the engine's work
// fits, not pthread's 32 KiB: half of one exact-race frame, and an overflow there corrupts whatever lies below the stack,
// to surface elsewhere, later. The linker sends every pthread_create here (--wrap, cmake/Vita.cmake).

#if defined(__vita__)

#include <pthread.h>

namespace {

// As macOS gives a secondary thread (desktop Linux gives 8 MiB): the largest frames, the exact race's, are about 64 KiB.
constexpr size_t kStackBytes = 1024 * 1024;

} // namespace

extern "C" int __real_pthread_create(pthread_t* thread, const pthread_attr_t* attr, void* (*start)(void*), void* arg);

extern "C" int __wrap_pthread_create(pthread_t* thread, const pthread_attr_t* attr, void* (*start)(void*), void* arg) {
    if (attr) return __real_pthread_create(thread, attr, start, arg);
    pthread_attr_t sized;
    pthread_attr_init(&sized);
    pthread_attr_setstacksize(&sized, kStackBytes);
    const int result = __real_pthread_create(thread, &sized, start, arg);
    pthread_attr_destroy(&sized);
    return result;
}

#endif
