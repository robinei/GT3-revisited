#include "platform/vita_io.h"

#if defined(__vita__)

#include <SDL3/SDL_error.h>
#include <SDL3/SDL_iostream.h>
#include <psp2/io/fcntl.h>
#include <psp2/io/stat.h>

namespace gt3r::platform {

namespace {

struct VitaFile {
    SceUID fd;
    Sint64 size;
};

Sint64 SDLCALL file_size(void* p) { return static_cast<VitaFile*>(p)->size; }

Sint64 SDLCALL file_seek(void* p, Sint64 offset, SDL_IOWhence whence) {
    const int how = whence == SDL_IO_SEEK_SET ? SCE_SEEK_SET : whence == SDL_IO_SEEK_CUR ? SCE_SEEK_CUR : SCE_SEEK_END;
    const SceOff at = sceIoLseek(static_cast<VitaFile*>(p)->fd, offset, how);
    if (at < 0) return SDL_SetError("sceIoLseek: 0x%08x", unsigned(at)), -1;
    return at;
}

size_t SDLCALL file_read(void* p, void* out, size_t size, SDL_IOStatus* status) {
    const SceSSize n = sceIoRead(static_cast<VitaFile*>(p)->fd, out, SceSize(size));
    if (n < 0) {
        *status = SDL_IO_STATUS_ERROR;
        SDL_SetError("sceIoRead: 0x%08x", unsigned(n));
        return 0;
    }
    if (n == 0 && size) *status = SDL_IO_STATUS_EOF;
    return size_t(n);
}

bool SDLCALL file_close(void* p) {
    auto* f = static_cast<VitaFile*>(p);
    const bool ok = sceIoClose(f->fd) >= 0;
    delete f;
    return ok;
}

} // namespace

SDL_IOStream* vita_open_read(const std::string& path) {
    const SceUID fd = sceIoOpen(path.c_str(), SCE_O_RDONLY, 0);
    if (fd < 0) return SDL_SetError("sceIoOpen %s: 0x%08x", path.c_str(), unsigned(fd)), nullptr;
    const SceOff size = sceIoLseek(fd, 0, SCE_SEEK_END);
    if (size < 0 || sceIoLseek(fd, 0, SCE_SEEK_SET) < 0) {
        sceIoClose(fd);
        return SDL_SetError("sceIoLseek %s: 0x%08x", path.c_str(), unsigned(size)), nullptr;
    }
    SDL_IOStreamInterface io;
    SDL_INIT_INTERFACE(&io);
    io.size = file_size;
    io.seek = file_seek;
    io.read = file_read;
    io.close = file_close;
    auto* f = new VitaFile{fd, size};
    SDL_IOStream* s = SDL_OpenIO(&io, f);
    if (!s) sceIoClose(fd), delete f;
    return s;
}

bool vita_make_dirs(const std::string& dir) {
    std::string path = dir;
    while (path.size() > 1 && path.back() == '/') path.pop_back();
    const size_t colon = path.find(':');
    size_t at = colon == std::string::npos ? 0 : colon + 1; // after the drive
    while (at < path.size() && path[at] == '/') ++at;
    SceIoStat st{};
    for (;;) {
        const size_t slash = path.find('/', at);
        const std::string part = path.substr(0, slash);
        if (sceIoGetstat(part.c_str(), &st) < 0) {
            if (sceIoMkdir(part.c_str(), 0777) < 0 && sceIoGetstat(part.c_str(), &st) < 0) {
                SDL_SetError("Could not make the folder %s", part.c_str());
                return false;
            }
        } else if (!SCE_S_ISDIR(st.st_mode)) {
            SDL_SetError("%s is not a folder", part.c_str());
            return false;
        }
        if (slash == std::string::npos) return true;
        at = slash + 1;
    }
}

} // namespace gt3r::platform

#endif
