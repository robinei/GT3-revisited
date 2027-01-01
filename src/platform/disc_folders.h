#pragma once

// Disc images on a platform without file windows (the PlayStation Vita): the player copies their image into a folder the
// game looks in, and the disc chooser lists what is there beside the recent discs.

#include <string>
#include <string_view>
#include <vector>

namespace gt3r::platform {

// False where SDL has no file windows to choose a disc with.
bool file_windows();

// The folders a game looks in for disc images when there are no file windows, the first one to name to the player
// ("ux0:data/gt4r/" on the Vita for `app_folder` "gt4r", then the app's data folder). Empty where there are file windows.
std::vector<std::string> disc_folders(std::string_view app_folder, std::string_view data_dir);

// The .iso and .chd files in `folders` (any case), each folder's by name.
std::vector<std::string> disc_images_in(const std::vector<std::string>& folders);

} // namespace gt3r::platform
