#pragma once

#include <string>

// Apply spatial filtering to an integer relative depth map
// using region growing and a minimum region size criterion.
//
// indicesPath: path to the raw integer focus indices.
// maskPath: path to the validity mask after confidence filtering.
// outputPath: path to the filtered depth visualization.
// blockSize: size of each image block in pixels.
// minRegionSize: minimum number of blocks required to retain a region.
// depthTolerance: maximum allowed difference between focus indices.

void filterDepthMap(
    const std::string& indicesPath,
    const std::string& maskPath,
    const std::string& outputPath,
    int blockSize,
    int minRegionSize,
    int depthTolerance
);
