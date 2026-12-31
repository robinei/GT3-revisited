# PlayStation Vita builds (vitasdk: -DCMAKE_TOOLCHAIN_FILE=$VITASDK/share/vita.toolchain.cmake, which sets VITA). Included
# before Dependencies.cmake, by this tree's CMakeLists.txt and by games that build the engine themselves.

# newlib hides POSIX and C99 declarations under -std=c++20 (strnlen, popen, timespec fields); g++ predefines _GNU_SOURCE on
# Linux, which is what the code is written against.
add_compile_definitions(_GNU_SOURCE)
# vitasdk's GCC limits.h defines LLONG_MAX only for C99 C, not C++, and luaconf.h takes a missing LLONG_MAX for a compiler
# without long long. libstdc++'s <climits> defines it.
string(APPEND CMAKE_CXX_FLAGS " -include climits")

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

# Defaults for what the Vita has no use or no library for (still overridable on the command line).
set(GT3R_HTTP OFF CACHE BOOL "HTTP for RetroAchievements and the GameBanana mod browser")
set(GT3R_SHADER_MODS OFF CACHE BOOL "Compile shader mods' GLSL at runtime (glslang, SPIRV-Cross)")
