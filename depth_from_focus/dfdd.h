// dfdd.h

#pragma once
#include <opencv2/opencv.hpp>
#include "save_results_dfdd.h"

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


double vectorMedian(std::vector<float> values);

double computeMAD(const std::vector<float>& values);

NoiseStats computeNoiseStats(
    const cv::Mat& filteredLaplacian,
    const cv::Rect& noiseROI,
    double kSigma);


double maskedMedian(
    const cv::Mat& values,
    const cv::Mat& mask);

std::vector<float> getMaskedValues(
    const cv::Mat& values,
    const cv::Mat& mask);


double percentile(
    std::vector<float> values,
    double p);

RStats computeRStats(
    const cv::Mat& rROI,
    const cv::Mat& maskROI);