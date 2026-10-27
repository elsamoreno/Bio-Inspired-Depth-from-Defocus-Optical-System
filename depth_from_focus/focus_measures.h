#pragma once

#include <opencv2/opencv.hpp>

double laplacianFocusMeasure(const cv::Mat& image);
double tenengradFocusMeasure(const cv::Mat& image);
double modifiedLaplacianFocusMeasure(const cv::Mat& image);
double waveletFocusMeasure(const cv::Mat& image);