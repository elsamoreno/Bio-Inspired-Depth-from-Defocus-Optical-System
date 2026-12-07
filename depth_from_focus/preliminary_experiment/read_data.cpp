#include "read_data.h"
#include <filesystem>
#include <algorithm>

namespace fs = std::filesystem;

std::vector<std::string> getImagePaths(const std::string& folderPath)
{
    std::vector<std::string> imagePaths;

    // Iterate through the contents of the input folder.
    for (const auto& entry : fs::directory_iterator(folderPath))
    {
        // Ignore subdirectories and other non-regular files.
        if (entry.is_regular_file())
        {
            std::string extension = entry.path().extension().string();

            // Only include images in the supported JPG and PNG formats.
            if (extension == ".jpg" ||
                extension == ".JPG" ||
                extension == ".png" ||
                extension == ".PNG")
            {
                imagePaths.push_back(entry.path().string());
            }
        }
    }

    // Sort image paths lexicographically to recover the acquisition order.
    // The filenames must follow a consistent naming convention.
    // This is essential because each image index represents a
    // different focus position within the focal stack.
    std::sort(imagePaths.begin(), imagePaths.end());

    return imagePaths;
}
