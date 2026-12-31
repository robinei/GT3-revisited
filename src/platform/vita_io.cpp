#include "platform/vita_io.h"

#if defined(__vita__)

#include <SDL3/SDL_error.h>
#include <SDL3/SDL_iostream.h>
#include <psp2/io/fcntl.h>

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

} // namespace gt3r::platform

#endif
