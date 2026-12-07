#include "focus_measures.h"


// Laplacian variance focus measure
double laplacianFocusMeasure(const cv::Mat& image)
{
    cv::Mat gray;

    // Convert to grayscale if necessary.
    if (image.channels() == 3)
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else
        gray = image.clone();

    // Compute the Laplacian response.
    cv::Mat laplacian;
    cv::Laplacian(gray, laplacian, CV_64F);

    // Calculate the variance of the Laplacian response.
    cv::Scalar mean, stddev;
    cv::meanStdDev(laplacian, mean, stddev);

    double variance = stddev[0] * stddev[0];

    return variance;
}


// Tenengrad focus measure
double tenengradFocusMeasure(const cv::Mat& image)
{
    cv::Mat gray;

    // Convert to grayscale if necessary.
    if (image.channels() == 3)
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else
        gray = image.clone();

    // Compute horizontal and vertical gradients using Sobel operators.
    cv::Mat gradX, gradY;

    cv::Sobel(gray, gradX, CV_64F, 1, 0, 3);
    cv::Sobel(gray, gradY, CV_64F, 0, 1, 3);

    // Compute the squared gradient magnitude.
    cv::Mat magnitudeSquared =
        gradX.mul(gradX) + gradY.mul(gradY);

    // Use the mean squared gradient magnitude as the focus score.
    double focusScore = cv::mean(magnitudeSquared)[0];

    return focusScore;
}


// Modified Laplacian focus measure
double modifiedLaplacianFocusMeasure(const cv::Mat& image)
{
    cv::Mat gray;

    // Convert to grayscale if necessary.
    if (image.channels() == 3)
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else
        gray = image.clone();

    // Define horizontal and vertical second-derivative kernels.
    cv::Mat kernelX = (cv::Mat_<double>({ -1, 2, -1 })).reshape(1, 1);
    cv::Mat kernelY = (cv::Mat_<double>({ -1, 2, -1 })).reshape(1, 3);

    // Apply the second-derivative filters.
    cv::Mat lapX, lapY;

    cv::filter2D(gray, lapX, CV_64F, kernelX);
    cv::filter2D(gray, lapY, CV_64F, kernelY);

    // Sum the absolute horizontal and vertical responses.
    cv::Mat modifiedLap = cv::abs(lapX) + cv::abs(lapY);

    // Use the mean modified Laplacian response as the focus score.
    double focusScore = cv::mean(modifiedLap)[0];

    return focusScore;
}


// Haar wavelet-based focus measure
double waveletFocusMeasure(const cv::Mat& image)
{
    cv::Mat gray;

    // Convert to grayscale if necessary.
    if (image.channels() == 3)
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else
        gray = image.clone();

    // Convert to double precision before filtering.
    gray.convertTo(gray, CV_64F);

    // Define the Haar wavelet detail filters.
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

    // Compute the detail responses without spatial downsampling.
    cv::filter2D(gray, LH, CV_64F, kernelLH);
    cv::filter2D(gray, HL, CV_64F, kernelHL);
    cv::filter2D(gray, HH, CV_64F, kernelHH);

    // Sum the absolute detail responses.
    cv::Mat waveletEnergy =
        cv::abs(LH) + cv::abs(HL) + cv::abs(HH);

    // Use the mean absolute detail response as the focus score.
    double focusScore = cv::mean(waveletEnergy)[0];

    return focusScore;
}