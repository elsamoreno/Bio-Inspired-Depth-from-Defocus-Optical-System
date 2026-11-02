#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <string>

#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <string>

void generateDepthMap(
    const std::vector<std::string>& imagePaths,
    int blockSize,
    const std::string& outputPath,
    const std::string& method
);



