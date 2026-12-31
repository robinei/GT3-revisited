// PlayStation Vita: the printf family, complete. vitasdk's newlib is built without C99's formats: no z, j, t or hh length
// and no %a, and each one it skips shifts the arguments after it, so LOG_INFO("%s: %zu files (%s)", ...) reads a count as
// a string. The engine and its libraries use those formats throughout, so the linker sends every caller here (--wrap,
// cmake/Vita.cmake), to stb_sprintf.

#if defined(__vita__)

#include <cstdarg>
#include <cstdio>
#include <cstdlib>

#define STB_SPRINTF_IMPLEMENTATION
#define STB_SPRINTF_STATIC
#include <stb_sprintf.h>

namespace {

struct FileSink {
    std::FILE* file;
    char* chunk;
    bool failed = false;
};

char* write_chunk(const char* buf, void* user, int len) {
    auto* sink = static_cast<FileSink*>(user);
    if (std::fwrite(buf, 1, size_t(len), sink->file) != size_t(len)) return sink->failed = true, nullptr;
    return sink->chunk;
}

int format_to(std::FILE* file, const char* fmt, va_list va) {
    char chunk[STB_SPRINTF_MIN];
    FileSink sink{file, chunk};
    const int n = stbsp_vsprintfcb(write_chunk, &sink, chunk, fmt, va);
    return sink.failed ? -1 : n;
}

} // namespace

extern "C" {

int __wrap_vsnprintf(char* buf, size_t count, const char* fmt, va_list va) { return stbsp_vsnprintf(buf, count, fmt, va); }
int __wrap_vsprintf(char* buf, const char* fmt, va_list va) { return stbsp_vsprintf(buf, fmt, va); }
int __wrap_vfprintf(std::FILE* file, const char* fmt, va_list va) { return format_to(file, fmt, va); }
int __wrap_vprintf(const char* fmt, va_list va) { return format_to(stdout, fmt, va); }

int __wrap_snprintf(char* buf, size_t count, const char* fmt, ...) {
    va_list va;
    va_start(va, fmt);
    const int n = stbsp_vsnprintf(buf, count, fmt, va);
    va_end(va);
    return n;
}

int __wrap_sprintf(char* buf, const char* fmt, ...) {
    va_list va;
    va_start(va, fmt);
    const int n = stbsp_vsprintf(buf, fmt, va);
    va_end(va);
    return n;
}

int __wrap_fprintf(std::FILE* file, const char* fmt, ...) {
    va_list va;
    va_start(va, fmt);
    const int n = format_to(file, fmt, va);
    va_end(va);
    return n;
}

int __wrap_printf(const char* fmt, ...) {
    va_list va;
    va_start(va, fmt);
    const int n = format_to(stdout, fmt, va);
    va_end(va);
    return n;
}

int __wrap_vasprintf(char** out, const char* fmt, va_list va) {
    va_list measure;
    va_copy(measure, va);
    const int n = stbsp_vsnprintf(nullptr, 0, fmt, measure);
    va_end(measure);
    if (n < 0 || !(*out = static_cast<char*>(std::malloc(size_t(n) + 1)))) return -1;
    return stbsp_vsnprintf(*out, size_t(n) + 1, fmt, va);
}

int __wrap_asprintf(char** out, const char* fmt, ...) {
    va_list va;
    va_start(va, fmt);
    const int n = __wrap_vasprintf(out, fmt, va);
    va_end(va);
    return n;
}

} // extern "C"

#endif
