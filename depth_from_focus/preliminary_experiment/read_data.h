#pragma once
#include <vector>
#include <iostream>

// Retrieve the paths of all supported images in a folder,
// sorted alphabetically to preserve the focal stack order.

std::vector<std::string> getImagePaths(const std::string& folderPath);