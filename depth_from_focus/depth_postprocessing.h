
#pragma once

#include <string>


void filterDepthMap(
    const std::string& indicesPath,
    const std::string& maskPath,
    const std::string& outputPath,
    int blockSize,
    int minRegionSize,
    int depthTolerance
);
