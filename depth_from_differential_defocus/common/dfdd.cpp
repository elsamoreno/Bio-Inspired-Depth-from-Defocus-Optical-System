#include "dfdd.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{
    void validateRoi(const cv::Mat& image, const cv::Rect& roi)
    {
        if (image.empty())
            throw std::invalid_argument("Image is empty.");

        const cv::Rect bounds(0, 0, image.cols, image.rows);
        if (roi.width <= 0 || roi.height <= 0 || (roi & bounds) != roi)
            throw std::invalid_argument("ROI is empty or outside the image.");
    }

    // Preserves the behavior used for the reported results: for an even
    // number of samples, the upper middle sample is returned.
    double vectorMedian(std::vector<float> values)
    {
        if (values.empty())
            return std::numeric_limits<double>::quiet_NaN();

        const std::size_t middle = values.size() / 2;
        std::nth_element(
            values.begin(),
            values.begin() + static_cast<std::ptrdiff_t>(middle),
            values.end());

        return values[middle];
    }
}

DfDDResult computeR(
    const cv::Mat& imagePlus,
    const cv::Mat& imageMinus,
    int gaussianKernelSize,
    float numericalLaplacianThreshold)
{
    if (imagePlus.empty() || imageMinus.empty())
        throw std::invalid_argument("DfDD input images must not be empty.");

    if (imagePlus.size() != imageMinus.size())
        throw std::invalid_argument("DfDD input images must have equal dimensions.");

    if (gaussianKernelSize <= 0)
        throw std::invalid_argument("Gaussian kernel size must be positive.");

    if (gaussianKernelSize % 2 == 0)
        ++gaussianKernelSize;

    if (numericalLaplacianThreshold < 0.0f)
        throw std::invalid_argument("Numerical Laplacian threshold must be non-negative.");

    DfDDResult result;

    cv::Mat grayPlus;
    cv::Mat grayMinus;

    if (imagePlus.channels() == 3)
        cv::cvtColor(imagePlus, grayPlus, cv::COLOR_BGR2GRAY);
    else
        grayPlus = imagePlus.clone();

    if (imageMinus.channels() == 3)
        cv::cvtColor(imageMinus, grayMinus, cv::COLOR_BGR2GRAY);
    else
        grayMinus = imageMinus.clone();

    cv::Mat plusFloat;
    cv::Mat minusFloat;

    grayPlus.convertTo(plusFloat, CV_32F, 1.0 / 255.0);
    grayMinus.convertTo(minusFloat, CV_32F, 1.0 / 255.0);

    result.meanImage = 0.5f * (plusFloat + minusFloat);
    result.deltaI = plusFloat - minusFloat;

    cv::Laplacian(
        result.meanImage,
        result.laplacian,
        CV_32F,
        3);

    cv::GaussianBlur(
        result.deltaI,
        result.filteredDeltaI,
        cv::Size(gaussianKernelSize, gaussianKernelSize),
        0);

    cv::GaussianBlur(
        result.laplacian,
        result.filteredLaplacian,
        cv::Size(gaussianKernelSize, gaussianKernelSize),
        0);

    result.numericalMask =
        cv::abs(result.filteredLaplacian) > numericalLaplacianThreshold;

    result.r = cv::Mat::zeros(result.filteredDeltaI.size(), CV_32F);

    cv::Mat ratio;
    cv::divide(
        result.filteredDeltaI,
        result.filteredLaplacian,
        ratio,
        1.0,
        CV_32F);

    ratio.copyTo(result.r, result.numericalMask);

    return result;
}

cv::Mat createFlatPixelMask(
    const cv::Mat& meanImage,
    const cv::Rect& roi,
    double flatFraction)
{
    if (meanImage.type() != CV_32F)
        throw std::invalid_argument("Mean image must be CV_32F.");

    validateRoi(meanImage, roi);

    if (!(flatFraction > 0.0 && flatFraction <= 1.0))
        throw std::invalid_argument("flatFraction must be in (0, 1].");

    cv::Mat gradX;
    cv::Mat gradY;
    cv::Mat gradMagnitude;

    cv::Sobel(meanImage, gradX, CV_32F, 1, 0, 3);
    cv::Sobel(meanImage, gradY, CV_32F, 0, 1, 3);
    cv::magnitude(gradX, gradY, gradMagnitude);

    const cv::Mat gradROI = gradMagnitude(roi);

    std::vector<float> values;
    values.reserve(gradROI.total());

    for (int y = 0; y < gradROI.rows; ++y)
    {
        const float* row = gradROI.ptr<float>(y);
        for (int x = 0; x < gradROI.cols; ++x)
            values.push_back(row[x]);
    }

    if (values.empty())
        throw std::runtime_error("No pixels available for flat-region estimation.");

    const std::size_t index = static_cast<std::size_t>(
        flatFraction * static_cast<double>(values.size() - 1));

    std::nth_element(
        values.begin(),
        values.begin() + static_cast<std::ptrdiff_t>(index),
        values.end());

    const float gradientThreshold = values[index];

    cv::Mat flatMask(meanImage.size(), CV_8U, cv::Scalar(0));

    for (int y = roi.y; y < roi.y + roi.height; ++y)
    {
        const float* gradientRow = gradMagnitude.ptr<float>(y);
        uchar* maskRow = flatMask.ptr<uchar>(y);

        for (int x = roi.x; x < roi.x + roi.width; ++x)
        {
            if (gradientRow[x] <= gradientThreshold)
                maskRow[x] = 255;
        }
    }

    return flatMask;
}

NoiseStats computeNoiseStatsFromMask(
    const cv::Mat& signal,
    const cv::Mat& flatMask,
    const cv::Rect& roi,
    double kSigma)
{
    if (signal.type() != CV_32F)
        throw std::invalid_argument("Noise signal must be CV_32F.");

    if (flatMask.type() != CV_8U || flatMask.size() != signal.size())
        throw std::invalid_argument("Flat mask must be CV_8U and match the signal size.");

    validateRoi(signal, roi);

    if (kSigma < 0.0)
        throw std::invalid_argument("kSigma must be non-negative.");

    std::vector<float> values;
    values.reserve(static_cast<std::size_t>(cv::countNonZero(flatMask(roi))));

    for (int y = roi.y; y < roi.y + roi.height; ++y)
    {
        const float* signalRow = signal.ptr<float>(y);
        const uchar* maskRow = flatMask.ptr<uchar>(y);

        for (int x = roi.x; x < roi.x + roi.width; ++x)
        {
            if (maskRow[x] != 0 && std::isfinite(signalRow[x]))
                values.push_back(signalRow[x]);
        }
    }

    if (values.empty())
        throw std::runtime_error("No flat pixels available for noise estimation.");

    const double median = vectorMedian(values);

    std::vector<float> deviations;
    deviations.reserve(values.size());

    for (float value : values)
    {
        deviations.push_back(
            static_cast<float>(std::abs(static_cast<double>(value) - median)));
    }

    const double mad = vectorMedian(deviations);
    const double sigma = 1.4826 * mad;

    NoiseStats stats;
    stats.median = median;
    stats.mad = mad;
    stats.sigma = sigma;
    stats.threshold = kSigma * sigma;
    stats.kSigma = kSigma;

    return stats;
}

cv::Mat createValidityMask(
    const DfDDResult& result,
    const NoiseStats& laplacianNoise,
    const NoiseStats& differentialNoise)
{
    if (result.filteredLaplacian.empty() || result.filteredDeltaI.empty())
        throw std::invalid_argument("DfDD filtered signals are empty.");

    cv::Mat laplacianMask =
        cv::abs(result.filteredLaplacian - laplacianNoise.median)
        > laplacianNoise.threshold;

    cv::Mat differentialMask =
        cv::abs(result.filteredDeltaI - differentialNoise.median)
        > differentialNoise.threshold;

    cv::Mat validityMask;
    cv::bitwise_and(laplacianMask, differentialMask, validityMask);

    return validityMask;
}

double maskedMedian(
    const cv::Mat& values,
    const cv::Mat& mask)
{
    if (values.type() != CV_32F)
        throw std::invalid_argument("maskedMedian expects CV_32F values.");

    if (mask.type() != CV_8U || mask.size() != values.size())
        throw std::invalid_argument("Mask must be CV_8U and match the values matrix.");

    std::vector<float> validValues;
    validValues.reserve(static_cast<std::size_t>(cv::countNonZero(mask)));

    for (int y = 0; y < values.rows; ++y)
    {
        const float* valueRow = values.ptr<float>(y);
        const uchar* maskRow = mask.ptr<uchar>(y);

        for (int x = 0; x < values.cols; ++x)
        {
            if (maskRow[x] != 0 && std::isfinite(valueRow[x]))
                validValues.push_back(valueRow[x]);
        }
    }

    return vectorMedian(std::move(validValues));
}

double maskCoveragePercent(
    const cv::Mat& mask,
    const cv::Rect& roi)
{
    if (mask.type() != CV_8U)
        throw std::invalid_argument("Coverage mask must be CV_8U.");

    validateRoi(mask, roi);

    const cv::Mat maskROI = mask(roi);
    return 100.0 * static_cast<double>(cv::countNonZero(maskROI))
        / static_cast<double>(maskROI.total());
}

double estimateDepth(
    double r,
    const CalibrationModel& model)
{
    if (!std::isfinite(r))
        return std::numeric_limits<double>::quiet_NaN();

    const double denominator = model.b + r;
    if (std::abs(denominator) < 1e-9)
        return std::numeric_limits<double>::quiet_NaN();

    const double depth = model.a / denominator;
    if (!std::isfinite(depth))
        return std::numeric_limits<double>::quiet_NaN();

    return depth;
}

cv::Mat createDepthMap(
    const cv::Mat& r,
    const cv::Mat& validityMask,
    const CalibrationModel& model)
{
    if (r.type() != CV_32F)
        throw std::invalid_argument("r must be CV_32F.");

    if (validityMask.type() != CV_8U || validityMask.size() != r.size())
        throw std::invalid_argument("Validity mask must be CV_8U and match r.");

    cv::Mat depthMap(
        r.size(),
        CV_32F,
        cv::Scalar(std::numeric_limits<float>::quiet_NaN()));

    for (int y = 0; y < r.rows; ++y)
    {
        const float* rRow = r.ptr<float>(y);
        const uchar* maskRow = validityMask.ptr<uchar>(y);
        float* depthRow = depthMap.ptr<float>(y);

        for (int x = 0; x < r.cols; ++x)
        {
            if (maskRow[x] == 0)
                continue;

            const double depth = estimateDepth(rRow[x], model);

            if (!std::isfinite(depth))
                continue;

            if (depth < model.minDepth || depth > model.maxDepth)
                continue;

            depthRow[x] = static_cast<float>(depth);
        }
    }

    return depthMap;
}
