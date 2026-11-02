// dfdd.h

#pragma once
#include <opencv2/opencv.hpp>

struct DfDDResult
{
    cv::Mat meanImage;
    cv::Mat deltaI;
    cv::Mat laplacian;
    cv::Mat filteredDeltaI;
    cv::Mat filteredLaplacian;
    cv::Mat r;
    cv::Mat validMask;
};

DfDDResult computeR(
    const cv::Mat& imagePlus,
    const cv::Mat& imageMinus,
    int gaussianKernelSize = 25,
    float laplacianThreshold = 1e-4f
);
