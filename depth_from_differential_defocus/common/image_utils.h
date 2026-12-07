#pragma once

#include <filesystem>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

std::vector<std::filesystem::path> getSortedImages(
    const std::filesystem::path& folder);

cv::Rect createCentralROI(
    const cv::Size& imageSize,
    double widthFraction,
    double heightFraction);

cv::Rect selectAnalysisROI(
    const cv::Mat& image,
    const std::string& windowName);
