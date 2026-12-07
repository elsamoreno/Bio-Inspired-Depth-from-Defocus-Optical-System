#pragma once

#include <opencv2/opencv.hpp>

cv::Mat createDepthMapPlot(
    const cv::Mat& depthMap,
    double minDepth,
    double maxDepth);
