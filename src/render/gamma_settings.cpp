#include "render/gamma_pass.h"

#include <SDL3/SDL.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>

// GammaPass's settings and where the 2D renderer draws, which need no GPU. (gamma_pass.cpp: the pass.)

namespace gt3r::render {

float parse_gamma(std::string_view text) {
    const std::string s(text);
    char* end = nullptr;
    const float g = std::strtof(s.c_str(), &end);
    if (end == s.c_str() || !std::isfinite(g)) return 1.0f;
    return std::clamp(g, kGammaMin, kGammaMax);
}

bool drawing_to_window(SDL_Renderer* r) {
    SDL_Texture* t = SDL_GetRenderTarget(r);
    return !t || t == SDL_GetPointerProperty(SDL_GetRendererProperties(r), kWindowTargetProperty, nullptr);
}

} // namespace gt3r::render
