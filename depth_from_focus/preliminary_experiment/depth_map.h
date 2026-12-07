#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <string>

// Generate integer and refined relative-depth maps from an ordered focal stack.
// Export confidence masks, focus curves and object-level statistics.
// The outputPath specifies the integer relative-depth visualization.

void generateDepthMap(
    const std::vector<std::string>& imagePaths,
    int blockSize,
    const std::string& outputPath,
    const std::string& method
);