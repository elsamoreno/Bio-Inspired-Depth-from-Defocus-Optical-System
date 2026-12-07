#include "focus_measures.h"


// LAPLACIAN FOCUS MEASURE
// Sharp image structures produce strong second-derivative responses.
// The variance of the Laplacian is used as an indicator of sharpness.

double laplacianFocusMeasure(const cv::Mat& image)
{
    cv::Mat gray;

    // Convert BGR images to grayscale.
    // If already grayscale, create a local copy.
    if (image.channels() == 3)
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else
        gray = image.clone();

    // Apply the Laplacian operator to obtain the second-derivative response.
    // Use double precision to preserve positive and negative values.
    cv::Mat laplacian;
    cv::Laplacian(gray, laplacian, CV_64F);

    // Calculate the variance of the Laplacian response.
    cv::Scalar mean, stddev;
    cv::meanStdDev(laplacian, mean, stddev);

    double variance = stddev[0] * stddev[0];

    return variance;
}


// TENENGRAD FOCUS MEASURE
// Estimates sharpness from the strength of local image gradients.
// This is the focus measure selected for the final DfF pipeline.

double tenengradFocusMeasure(const cv::Mat& image)
{
    cv::Mat gray;

    // Ensure that the focus measure operates on grayscale intensities.
    if (image.channels() == 3)
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else
        gray = image.clone();

    // Compute horizontal and vertical gradients using 3x3 Sobel operators.
    cv::Mat gradX, gradY;

    cv::Sobel(gray, gradX, CV_64F, 1, 0, 3);
    cv::Sobel(gray, gradY, CV_64F, 0, 1, 3);

    // Calculate the squared gradient magnitude:
    // G^2 = Gx^2 + Gy^2.
    cv::Mat magnitudeSquared =
        gradX.mul(gradX) + gradY.mul(gradY);

    // Average the squared gradient magnitude over all pixels.
    // Using the mean instead of the sum reduces direct dependence
    // on the number of pixels in the input block.
    double focusScore = cv::mean(magnitudeSquared)[0];

    return focusScore;
}


// MODIFIED LAPLACIAN FOCUS MEASURE
// Evaluates horizontal and vertical second derivatives separately.
// Absolute responses are combined to avoid cancellation between directions.

double modifiedLaplacianFocusMeasure(const cv::Mat& image)
{
    cv::Mat gray;

    // Ensure that the input is a grayscale image.
    if (image.channels() == 3)
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else
        gray = image.clone();

    // Define horizontal (1x3) and vertical (3x1)
    // discrete second-derivative kernels.
    cv::Mat kernelX = (cv::Mat_<double>({ -1, 2, -1 })).reshape(1, 1);
    cv::Mat kernelY = (cv::Mat_<double>({ -1, 2, -1 })).reshape(1, 3);

    // Apply the two directional filters independently.
    cv::Mat lapX, lapY;

    cv::filter2D(gray, lapX, CV_64F, kernelX);
    cv::filter2D(gray, lapY, CV_64F, kernelY);

    // Combine the absolute second-derivative responses.
    cv::Mat modifiedLap = cv::abs(lapX) + cv::abs(lapY);

    // Calculate the mean response over the input image or block.
    double focusScore = cv::mean(modifiedLap)[0];

    return focusScore;
}


// HAAR WAVELET-BASED FOCUS MEASURE
// Estimates sharpness from high-frequency image details in three directions.
// The implementation uses Haar-based filters without downsampling.

double waveletFocusMeasure(const cv::Mat& image)
{
    cv::Mat gray;

    // Ensure that the input is a grayscale image.
    if (image.channels() == 3)
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else
        gray = image.clone();

    // Convert to double precision before applying the detail filters.
    gray.convertTo(gray, CV_64F);

    // Define three normalized 2x2 Haar-based detail kernels.
    // LH: intensity variations along the vertical direction.
    // HL: intensity variations along the horizontal direction.
    // HH: diagonal high-frequency details.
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

    // Apply the detail filters without spatial downsampling.
    // Each response retains the spatial dimensions of the input.
    cv::Mat LH, HL, HH;

    cv::filter2D(gray, LH, CV_64F, kernelLH);
    cv::filter2D(gray, HL, CV_64F, kernelHL);
    cv::filter2D(gray, HH, CV_64F, kernelHH);

    // Combine the absolute detail responses from all three filters.
    cv::Mat waveletEnergy =
        cv::abs(LH) + cv::abs(HL) + cv::abs(HH);

    // Average the combined response to obtain a scalar focus score.
    double focusScore = cv::mean(waveletEnergy)[0];

    return focusScore;
}
