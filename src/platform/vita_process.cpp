// PlayStation Vita: no child processes. newlib declares popen and pclose but the Vita's C library has neither; these
// fail the way a missing program does, so callers' existing failure paths run (the video recorder's ffmpeg, for one)
// without platform checks of their own.

#if defined(__vita__)

#include <cerrno>
#include <cstdio>

extern "C" {

FILE* popen(const char*, const char*) {
    errno = ENOSYS;
    return nullptr;
}

int pclose(FILE*) {
    errno = ECHILD;
    return -1;
}

} // extern "C"

#endif
