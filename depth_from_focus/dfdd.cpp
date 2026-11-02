// dfdd.cpp

#include "dfdd.h"

DfDDResult computeR(
    const cv::Mat& imagePlus,
    const cv::Mat& imageMinus,
    int gaussianKernelSize,
    float laplacianThreshold)
{
    DfDDResult result;

    // -------------------------------------------------
    // 1. Check that both images have the same dimensions
    // -------------------------------------------------
    CV_Assert(!imagePlus.empty());
    CV_Assert(!imageMinus.empty());
    CV_Assert(imagePlus.size() == imageMinus.size());

    // -------------------------------------------------
    // 2. Convert to grayscale
    // -------------------------------------------------
    cv::Mat grayPlus, grayMinus;

    if (imagePlus.channels() == 3)
        cv::cvtColor(imagePlus, grayPlus, cv::COLOR_BGR2GRAY);
    else
        grayPlus = imagePlus.clone();

    if (imageMinus.channels() == 3)
        cv::cvtColor(imageMinus, grayMinus, cv::COLOR_BGR2GRAY);
    else
        grayMinus = imageMinus.clone();

    // -------------------------------------------------
    // 3. Convert to float in range [0,1]
    // -------------------------------------------------
    cv::Mat plusFloat, minusFloat;

    grayPlus.convertTo(plusFloat, CV_32F, 1.0 / 255.0);
    grayMinus.convertTo(minusFloat, CV_32F, 1.0 / 255.0);

    // -------------------------------------------------
    // 4. Mean image
    //
    // I = 0.5 * (I+ + I-)
    // -------------------------------------------------
    result.meanImage =
        0.5f * (plusFloat + minusFloat);

    // -------------------------------------------------
    // 5. Differential image
    //
    // deltaI = I+ - I-
    // -------------------------------------------------
    result.deltaI =
        plusFloat - minusFloat;

    // -------------------------------------------------
    // 6. Laplacian of the mean image
    // -------------------------------------------------
    cv::Laplacian(
        result.meanImage,
        result.laplacian,
        CV_32F,
        3
    );

    // -------------------------------------------------
    // 7. Spatial filtering
    //
    // First approximation of Guo's filter F:
    // Gaussian averaging
    // -------------------------------------------------
    if (gaussianKernelSize % 2 == 0)
        gaussianKernelSize++;

    cv::GaussianBlur(
        result.deltaI,
        result.filteredDeltaI,
        cv::Size(gaussianKernelSize, gaussianKernelSize),
        0
    );

    cv::GaussianBlur(
        result.laplacian,
        result.filteredLaplacian,
        cv::Size(gaussianKernelSize, gaussianKernelSize),
        0
    );

    // -------------------------------------------------
    // 8. Build validity mask
    //
    // Avoid division where denominator is ~0
    // -------------------------------------------------
    cv::Mat absLaplacian =
        cv::abs(result.filteredLaplacian);

    result.validMask =
        absLaplacian > laplacianThreshold;

    // -------------------------------------------------
    // 9. Compute r
    //
    // r = (F * deltaI) / (F * Laplacian(I))
    // -------------------------------------------------
    result.r =
        cv::Mat::zeros(
            result.filteredDeltaI.size(),
            CV_32F
        );

    cv::divide(
        result.filteredDeltaI,
        result.filteredLaplacian,
        result.r,
        1.0,
        CV_32F
    );

    // Set invalid pixels to zero
    result.r.setTo(
        0.0f,
        ~result.validMask
    );

    return result;
}