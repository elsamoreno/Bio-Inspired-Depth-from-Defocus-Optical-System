#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <string>

void plotFocusComparison(
    const std::vector<double>& laplacianScores,
    const std::vector<double>& tenengradScores,
    const std::vector<double>& modifiedLaplacianScores,
    const std::vector<double>& waveletScores,
    const std::string& outputPath
);
