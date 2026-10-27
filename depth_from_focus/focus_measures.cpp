#include "focus_measures.h"



double laplacianFocusMeasure(const cv::Mat& image)
{
    cv::Mat gray;

    // Convert to grayscale if necessary
    if (image.channels() == 3)
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else
        gray = image.clone();

    // Compute Laplacian
    cv::Mat laplacian;
    cv::Laplacian(gray, laplacian, CV_64F);

    // Compute variance of Laplacian
    cv::Scalar mean, stddev;
    cv::meanStdDev(laplacian, mean, stddev);

    double variance = stddev[0] * stddev[0];

    return variance;
}