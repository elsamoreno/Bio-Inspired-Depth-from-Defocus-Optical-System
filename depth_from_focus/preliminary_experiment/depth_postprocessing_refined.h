#pragma once
#include <string>

// Apply spatial region growing to refined, floating-point focus indices.
// Small regions of connected blocks with similar depth estimates are removed.
//
// refinedCsvPath: CSV containing the numerical refined focus indices.
// maskPath: validity mask obtained after confidence filtering.
// outputPath: path to the filtered relative depth visualization.
// blockSize: size of each image block in pixels.
// minRegionSize: minimum number of blocks required to retain a region.
// depthTolerance: maximum allowed difference between refined focus indices.

void filterRefinedDepthMap(
    const std::string& refinedCsvPath,
    const std::string& maskPath,
    const std::string& outputPath,
    int blockSize,
    int minRegionSize,
    double depthTolerance);
