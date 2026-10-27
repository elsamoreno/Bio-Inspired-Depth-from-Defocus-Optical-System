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


double tenengradFocusMeasure(const cv::Mat& image)
{
    cv::Mat gray;

    // Convert image to grayscale
    if (image.channels() == 3)
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else
        gray = image.clone();

    // Compute gradients in X and Y directions
    cv::Mat gradX, gradY;

    cv::Sobel(gray, gradX, CV_64F, 1, 0, 3);
    cv::Sobel(gray, gradY, CV_64F, 0, 1, 3);

    // Compute squared gradient magnitude
    cv::Mat magnitudeSquared =
        gradX.mul(gradX) + gradY.mul(gradY);

    // Mean squared gradient magnitude
    double focusScore = cv::mean(magnitudeSquared)[0];

    return focusScore;
}


double modifiedLaplacianFocusMeasure(const cv::Mat& image)
{
    cv::Mat gray;

    // Convert to grayscale
    if (image.channels() == 3)
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else
        gray = image.clone();

    // Second derivative kernels
    cv::Mat kernelX = (cv::Mat_<double>({ -1, 2, -1 })).reshape(1, 1);
    cv::Mat kernelY = (cv::Mat_<double>({ -1, 2, -1 })).reshape(1, 3);

    // Compute horizontal and vertical second derivatives
    cv::Mat lapX, lapY;

    cv::filter2D(gray, lapX, CV_64F, kernelX);
    cv::filter2D(gray, lapY, CV_64F, kernelY);

    // Modified Laplacian
    cv::Mat modifiedLap = cv::abs(lapX) + cv::abs(lapY);

    // Average focus measure
    double focusScore = cv::mean(modifiedLap)[0];

    return focusScore;
}


double waveletFocusMeasure(const cv::Mat& image)
{
    cv::Mat gray;

    if (image.channels() == 3)
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else
        gray = image.clone();

    gray.convertTo(gray, CV_64F);

    // Haar wavelet decomposition
    cv::Mat kernelLH = (cv::Mat_<double>({
         1,  1,
        -1, -1
        })).reshape(1, 2) / 2.0;

    cv::Mat kernelHL = (cv::Mat_<double>({
         1, -1,
         1, -1
        })).reshape(1, 2) / 2.0;

    cv::Mat kernelHH = (cv::Mat_<double>({
         1, -1,
        -1,  1
        })).reshape(1, 2) / 2.0;

    cv::Mat LH, HL, HH;

    cv::filter2D(gray, LH, CV_64F, kernelLH);
    cv::filter2D(gray, HL, CV_64F, kernelHL);
    cv::filter2D(gray, HH, CV_64F, kernelHH);

    // Sum of absolute detail coefficients
    cv::Mat waveletEnergy =
        cv::abs(LH) + cv::abs(HL) + cv::abs(HH);

    double focusScore = cv::mean(waveletEnergy)[0];

    return focusScore;
}
