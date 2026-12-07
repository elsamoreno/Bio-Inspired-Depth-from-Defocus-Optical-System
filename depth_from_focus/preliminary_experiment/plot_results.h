#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include <string>

// Generate and save a comparison plot of the four focus measures.
// Each focus curve is normalized by its own maximum value.
// The input vectors must follow the same focal stack order.

void plotFocusComparison(
    const std::vector<double>& laplacianScores,
    const std::vector<double>& tenengradScores,
    const std::vector<double>& modifiedLaplacianScores,
    const std::vector<double>& waveletScores,
    const std::string& outputPath
);
