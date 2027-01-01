#include "render/mod_shaders.h"

#include <cctype>
#include <string>

// What a mod shader's parameter may be called, which needs no GPU. (mod_shaders.cpp: the passes.)

namespace gt3r::render {

bool mod_shader_param_name_ok(std::string_view name) {
    if (name.empty() || name.size() > 64) return false;
    if (std::isdigit(static_cast<unsigned char>(name[0]))) return false;
    for (char c : name)
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_') return false;
    const std::string lower = [&] {
        std::string s(name.substr(0, 3));
        for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
        return s;
    }();
    return lower != "gl_" && lower != "gt_";
}

} // namespace gt3r::render
