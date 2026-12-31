#pragma once

// PlayStation Vita: files over 2 GB. vitasdk's newlib has a 32-bit off_t and SDL reads files there through fseeko, so
// SDL_IOFromFile cannot seek past 2 GB (a disc image is up to 8 GB); this stream reads through sceIo's 64-bit offsets.

#include <string>

struct SDL_IOStream;

namespace gt3r::platform {

#if defined(__vita__)
// A read-only stream of the file at `path` (an SDL_IOStream like SDL_IOFromFile's), or nullptr with SDL's error set.
SDL_IOStream* vita_open_read(const std::string& path);
#endif

} // namespace gt3r::platform
