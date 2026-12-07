#pragma once
#include <opencv2/opencv.hpp>

// Computes the variance of the Laplacian.
double laplacianFocusMeasure(const cv::Mat& image);

// Computes the mean squared gradient magnitude using Sobel operators.
double tenengradFocusMeasure(const cv::Mat& image);

// Computes the mean absolute response of the horizontal
// and vertical second derivatives.
double modifiedLaplacianFocusMeasure(const cv::Mat& image);

// Computes the mean absolute response of Haar wavelet detail filters.
double waveletFocusMeasure(const cv::Mat& image);