# PlayStation Vita builds (vitasdk: -DCMAKE_TOOLCHAIN_FILE=$VITASDK/share/vita.toolchain.cmake, which sets VITA). Included
# before Dependencies.cmake, by this tree's CMakeLists.txt and by games that build the engine themselves.

# newlib hides POSIX and C99 declarations under -std=c++20 (strnlen, popen, timespec fields); g++ predefines _GNU_SOURCE on
# Linux, which is what the code is written against.
add_compile_definitions(_GNU_SOURCE)
# vitasdk's GCC limits.h defines LLONG_MAX only for C99 C, not C++, and luaconf.h takes a missing LLONG_MAX for a compiler
# without long long. libstdc++'s <climits> defines it.
string(APPEND CMAKE_CXX_FLAGS " -include climits")
# sqrt and the like as single instructions: with errno kept, GCC follows each vsqrt with a check and a library call for
# negative arguments. Nothing reads errno after maths. (vitasdk's GCC already targets the Cortex-A9 with NEON.)
string(APPEND CMAKE_C_FLAGS " -fno-math-errno")
string(APPEND CMAKE_CXX_FLAGS " -fno-math-errno")

# A Vita executable takes no GOT-relative relocations (vita-elf-create: "Invalid relocation type 25"), and libraries ask for
# position-independent code for Android's shared library (rcheevos, Lua, zstd, miniz): no PIC flag for any target.
set(CMAKE_C_COMPILE_OPTIONS_PIC "")
set(CMAKE_CXX_COMPILE_OPTIONS_PIC "")
set(CMAKE_C_COMPILE_OPTIONS_PIE "")
set(CMAKE_CXX_COMPILE_OPTIONS_PIE "")

# Threads, for every executable:
# - libstdc++ takes threads as present only when libpthread's symbols are in the program, which a static link brings in
#   only whole ("Enable multithreading to use std::thread" otherwise);
# - a thread made without attributes gets a stack of 32 KiB, which the engine overflows: src/platform/vita_threads.cpp
#   wraps pthread_create, and --undefined brings that wrapper out of the engine's archive, as nothing else names it
#   before libstdc++ (linked last) does.
string(APPEND CMAKE_EXE_LINKER_FLAGS
       " -Wl,--whole-archive -lpthread -Wl,--no-whole-archive -Wl,--wrap=pthread_create -Wl,--undefined=__wrap_pthread_create")

# The heap's bytes in use, for every executable: src/platform/vita_heap.cpp counts newlib's allocations and releases (the
# memory log's most in use while a race loads), brought out of the engine's archive as the pthread wrapper is.
string(APPEND CMAKE_EXE_LINKER_FLAGS " -Wl,--wrap=_malloc_r -Wl,--wrap=_free_r -Wl,--undefined=__wrap__malloc_r")

# The printf family, for every executable: newlib's lacks C99's formats (%zu, %jd, %td, %hhu, %a), which the engine and
# its libraries use. src/platform/vita_printf.cpp wraps them with stb_sprintf, brought out of the engine's archive as the
# pthread wrapper is.
include(FetchContent)
FetchContent_Declare(stb_sprintf
  URL https://github.com/nothings/stb_sprintf/archive/e48c7f2be8e7fc037291273fc1b80f83b722d7b1.tar.gz
  URL_HASH SHA256=0387ac9e703a39124fde2bfdf534e12fbee3727545b91e628b6e821217685f86)
FetchContent_MakeAvailable(stb_sprintf)
include_directories(SYSTEM ${stb_sprintf_SOURCE_DIR})
foreach(_fn IN ITEMS printf fprintf sprintf snprintf vprintf vfprintf vsprintf vsnprintf asprintf vasprintf)
  string(APPEND CMAKE_EXE_LINKER_FLAGS " -Wl,--wrap=${_fn}")
endforeach()
string(APPEND CMAKE_EXE_LINKER_FLAGS " -Wl,--undefined=__wrap_vsnprintf")

# SDL_Renderer's calls, for every executable: src/platform/vita_sdl_render.cpp draws them with the engine's GXM renderer
# (render/gxm/renderer2d.h), which owns GXM and the display, and passes calls for other renderers on to SDL. SDL's own
# objects name some of them, after the engine's archive on the link line: --undefined brings the wrappers out first.
foreach(_fn IN ITEMS
    SDL_ConvertEventToRenderCoordinates SDL_CreateRenderer SDL_CreateTexture SDL_CreateTextureWithProperties
    SDL_DestroyRenderer SDL_DestroyTexture SDL_FlushRenderer SDL_GetCurrentRenderOutputSize SDL_GetRenderClipRect
    SDL_GetRenderDrawBlendMode SDL_GetRenderDrawColor SDL_GetRenderDrawColorFloat SDL_GetRendererName
    SDL_GetRendererProperties SDL_GetRenderLogicalPresentation SDL_GetRenderLogicalPresentationRect
    SDL_GetRenderOutputSize SDL_GetRenderScale SDL_GetRenderTarget SDL_GetRenderViewport SDL_GetRenderVSync
    SDL_GetRenderWindow SDL_GetTextureAlphaModFloat SDL_GetTextureBlendMode SDL_GetTextureProperties
    SDL_GetTextureScaleMode SDL_GetTextureSize SDL_RenderClear SDL_RenderClipEnabled
    SDL_RenderCoordinatesFromWindow SDL_RenderCoordinatesToWindow SDL_RenderDebugText SDL_RenderFillRect
    SDL_RenderFillRects SDL_RenderGeometry SDL_RenderLine SDL_RenderLines SDL_RenderPresent SDL_RenderReadPixels
    SDL_RenderRect SDL_RenderTexture SDL_RenderTextureRotated SDL_SetRenderClipRect SDL_SetRenderDrawBlendMode
    SDL_SetRenderDrawColor SDL_SetRenderDrawColorFloat SDL_SetRenderLogicalPresentation SDL_SetRenderScale
    SDL_SetRenderTarget SDL_SetRenderTextureAddressMode SDL_SetRenderVSync SDL_SetTextureAlphaMod
    SDL_SetTextureAlphaModFloat SDL_SetTextureBlendMode SDL_SetTextureColorMod SDL_SetTextureColorModFloat
    SDL_SetTextureScaleMode SDL_UpdateTexture SDL_UpdateYUVTexture
    )
  string(APPEND CMAKE_EXE_LINKER_FLAGS " -Wl,--wrap=${_fn}")
endforeach()
string(APPEND CMAKE_EXE_LINKER_FLAGS " -Wl,--undefined=__wrap_SDL_CreateRenderer")

# The system's libraries the engine calls directly (render/gxm: libgxm and the display), after everything else on the
# link line.
string(APPEND CMAKE_CXX_STANDARD_LIBRARIES " -lSceGxm_stub -lSceDisplay_stub -lSceSysmem_stub")

# Defaults for what the Vita has no use or no library for (still overridable on the command line).
set(GT3R_HTTP OFF CACHE BOOL "HTTP for RetroAchievements and the GameBanana mod browser")
set(GT3R_SHADER_MODS OFF CACHE BOOL "Compile shader mods' GLSL at runtime (glslang, SPIRV-Cross)")

# The renderer's SDL_GPU device, which has no Vita backend: its classes' GPU halves are the Vita's own, in src/render/gxm
# (docs/VITA.md in GT4 Revisited, "The native 3D"). A regex of the sources the CMakeLists leave out of the engine.
set(GT3R_VITA_DESKTOP_GPU_SOURCES
    "/src/render/(gpu_context|view3d|gamma_pass|cinema_pass|mod_shaders|gpu_gles)\\.cpp$")
