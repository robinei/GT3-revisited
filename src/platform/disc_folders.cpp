#include "platform/disc_folders.h"

#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_stdinc.h>

#include <algorithm>

namespace gt3r::platform {

bool file_windows() {
#if defined(__vita__)
    return false;
#else
    return true;
#endif
}

std::vector<std::string> disc_folders(std::string_view app_folder, std::string_view data_dir) {
#if defined(__vita__)
    std::vector<std::string> folders{"ux0:data/" + std::string(app_folder) + "/"};
    if (!data_dir.empty()) folders.emplace_back(data_dir);
    return folders;
#else
    (void)app_folder, (void)data_dir;
    return {};
#endif
}

std::vector<std::string> disc_images_in(const std::vector<std::string>& folders) {
    std::vector<std::string> found;
    for (const std::string& folder : folders) {
        int n = 0;
        char** names = SDL_GlobDirectory(folder.c_str(), "*", SDL_GLOB_CASEINSENSITIVE, &n);
        std::vector<std::string> here;
        for (int i = 0; i < n; ++i) {
            std::string name = names[i];
            std::string lower = name;
            std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return char(SDL_tolower(c)); });
            const auto ends = [&](std::string_view ext) { return lower.size() > ext.size() && lower.ends_with(ext); };
            if (ends(".iso") || ends(".chd")) here.push_back(folder + (folder.ends_with('/') ? "" : "/") + name);
        }
        SDL_free(names);
        std::sort(here.begin(), here.end());
        found.insert(found.end(), here.begin(), here.end());
    }
    return found;
}

} // namespace gt3r::platform
