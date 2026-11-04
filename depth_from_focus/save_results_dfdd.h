#pragma once

#include <iostream>
#include <filesystem>
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <fstream>
namespace fs = std::filesystem;

struct NoiseStats
{
    double medianLaplacian;
    double madLaplacian;
    double sigmaLaplacian;
    double threshold;
    double kSigma;
};

struct RStats
{
    double mean;
    double median;
    double mad;
    double q1;
    double q3;
    double min;
    double max;
    int validPixels;
    double validPercentage;
};

std::string getImageStem(const std::string& path);

cv::Mat createSignedHeatmap(
    const cv::Mat& image,
    float& minValue,
    float& maxValue);

cv::Mat addColorBar(
    const cv::Mat& heatmap,
    float minValue,
    float maxValue);


void saveMetrics(
    const std::string& outputPath,
    const std::string& imagePlus,
    const std::string& imageMinus,
    int gaussianKernelSize,
    const cv::Rect& noiseROI,
    const cv::Rect& analysisROI,
    const NoiseStats& noiseStats,
    const RStats& rStats);

cv::Mat normalizeForDisplay(const cv::Mat& image);

void saveRMatrix(
    const std::string& path,
    const cv::Mat& r,
    const cv::Mat& validMask);

cv::Mat createSignedHeatmap(
    const cv::Mat& image,
    float rLimit);