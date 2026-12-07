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

    // Numerical guard used when forming r. This is separate from the
    // noise-based validity mask used for depth estimation.
    cv::Mat numericalMask;
};

struct NoiseStats
{
    double median = 0.0;
    double mad = 0.0;
    double sigma = 0.0;
    double threshold = 0.0;
    double kSigma = 0.0;
};

struct CalibrationModel
{
    double a = 0.0;
    double b = 0.0;
    double minDepth = 0.0;
    double maxDepth = 0.0;
};

// Core differential-defocus calculation:
// r = (F * delta g) / (F * Laplacian(g_bar)).
DfDDResult computeR(
    const cv::Mat& imagePlus,
    const cv::Mat& imageMinus,
    int gaussianKernelSize,
    float numericalLaplacianThreshold);

// Selects the lowest-gradient fraction of pixels inside roi.
cv::Mat createFlatPixelMask(
    const cv::Mat& meanImage,
    const cv::Rect& roi,
    double flatFraction);

// Robust noise statistics computed from pixels selected by flatMask.
NoiseStats computeNoiseStatsFromMask(
    const cv::Mat& signal,
    const cv::Mat& flatMask,
    const cv::Rect& roi,
    double kSigma);

// Combines the Laplacian and differential-signal noise criteria used by the
// final validity mask.
cv::Mat createValidityMask(
    const DfDDResult& result,
    const NoiseStats& laplacianNoise,
    const NoiseStats& differentialNoise);

// Representative r value and spatial support inside an ROI.
double maskedMedian(
    const cv::Mat& values,
    const cv::Mat& mask);

double maskCoveragePercent(
    const cv::Mat& mask,
    const cv::Rect& roi);

// Metric conversion using z = a / (b + r).
double estimateDepth(
    double r,
    const CalibrationModel& model);

cv::Mat createDepthMap(
    const cv::Mat& r,
    const cv::Mat& validityMask,
    const CalibrationModel& model);
