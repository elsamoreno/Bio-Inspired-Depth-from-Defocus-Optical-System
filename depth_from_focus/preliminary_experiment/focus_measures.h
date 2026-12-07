
#pragma once

#include <opencv2/opencv.hpp>

// Focus measures used to quantify local image sharpness.
// Higher scores generally indicate sharper image structures.

// Variance of the Laplacian response.
double laplacianFocusMeasure(const cv::Mat& image);

// Mean squared gradient magnitude using Sobel operators.
double tenengradFocusMeasure(const cv::Mat& image);

// Mean absolute horizontal and vertical second-derivative response.
double modifiedLaplacianFocusMeasure(const cv::Mat& image);

// Mean absolute response of Haar-based detail filters.
double waveletFocusMeasure(const cv::Mat& image);
