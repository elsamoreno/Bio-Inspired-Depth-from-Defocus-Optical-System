#include "read_data.h"
#include <filesystem>

namespace fs = std::filesystem;

std::vector<std::string> getImagePaths(const std::string& folderPath)
{
    std::vector<std::string> imagePaths;

    for (const auto& entry : fs::directory_iterator(folderPath))
    {
        if (entry.is_regular_file())
        {
            std::string extension = entry.path().extension().string();

            if (extension == ".jpg" ||
                extension == ".JPG" ||
                extension == ".png" ||
                extension == ".PNG")
            {
                imagePaths.push_back(entry.path().string());
            }
        }
    }

    std::sort(imagePaths.begin(), imagePaths.end());

    return imagePaths;
}