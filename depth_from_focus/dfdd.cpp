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


double vectorMedian(std::vector<float> values)
{
    if (values.empty())
        return std::numeric_limits<double>::quiet_NaN();

    size_t mid = values.size() / 2;

    std::nth_element(
        values.begin(),
        values.begin() + mid,
        values.end()
    );

    return values[mid];
}


double computeMAD(const std::vector<float>& values)
{
    if (values.empty())
        return std::numeric_limits<double>::quiet_NaN();

    std::vector<float> copy = values;

    double med = vectorMedian(copy);

    std::vector<float> deviations;
    deviations.reserve(values.size());

    for (float v : values)
        deviations.push_back(
            static_cast<float>(std::abs(v - med))
        );

    return vectorMedian(deviations);
}

NoiseStats computeNoiseStats(
    const cv::Mat& filteredLaplacian,
    const cv::Rect& noiseROI,
    double kSigma)
{
    cv::Mat roi = filteredLaplacian(noiseROI);

    std::vector<float> values;
    values.reserve(roi.total());

    for (int y = 0; y < roi.rows; y++)
    {
        const float* ptr = roi.ptr<float>(y);

        for (int x = 0; x < roi.cols; x++)
        {
            float value = ptr[x];

            if (std::isfinite(value))
                values.push_back(value);
        }
    }

    NoiseStats stats;

    stats.medianLaplacian =
        vectorMedian(values);

    stats.madLaplacian =
        computeMAD(values);

    stats.sigmaLaplacian =
        1.4826 * stats.madLaplacian;

    stats.threshold =
        std::abs(stats.medianLaplacian)
        + kSigma * stats.sigmaLaplacian;

    stats.kSigma = kSigma;

    return stats;
}



double maskedMedian(
    const cv::Mat& values,
    const cv::Mat& mask)
{
    std::vector<float> validValues;

    for (int y = 0; y < values.rows; y++)
    {
        const float* valuePtr =
            values.ptr<float>(y);

        const uchar* maskPtr =
            mask.ptr<uchar>(y);

        for (int x = 0; x < values.cols; x++)
        {
            if (maskPtr[x])
            {
                float value =
                    valuePtr[x];

                if (std::isfinite(value))
                    validValues.push_back(value);
            }
        }
    }

    if (validValues.empty())
        return std::numeric_limits<double>::quiet_NaN();

    size_t middle =
        validValues.size() / 2;

    std::nth_element(
        validValues.begin(),
        validValues.begin() + middle,
        validValues.end()
    );

    return validValues[middle];
}

double percentile(
    std::vector<float> values,
    double p)
{
    if (values.empty())
        return std::numeric_limits<double>::quiet_NaN();

    std::sort(values.begin(), values.end());

    double index =
        p * (values.size() - 1);

    size_t lower =
        static_cast<size_t>(std::floor(index));

    size_t upper =
        static_cast<size_t>(std::ceil(index));

    if (lower == upper)
        return values[lower];

    double fraction =
        index - lower;

    return values[lower] * (1.0 - fraction)
        + values[upper] * fraction;
}

std::vector<float> getMaskedValues(
    const cv::Mat& values,
    const cv::Mat& mask)
{
    std::vector<float> validValues;

    for (int y = 0; y < values.rows; y++)
    {
        const float* valuePtr =
            values.ptr<float>(y);

        const uchar* maskPtr =
            mask.ptr<uchar>(y);

        for (int x = 0; x < values.cols; x++)
        {
            if (maskPtr[x])
            {
                float value = valuePtr[x];

                if (std::isfinite(value))
                    validValues.push_back(value);
            }
        }
    }

    return validValues;
}


RStats computeRStats(
    const cv::Mat& rROI,
    const cv::Mat& maskROI)
{
    RStats stats;

    std::vector<float> values =
        getMaskedValues(rROI, maskROI);

    if (values.empty())
    {
        double nan =
            std::numeric_limits<double>::quiet_NaN();

        stats.mean = nan;
        stats.median = nan;
        stats.mad = nan;
        stats.q1 = nan;
        stats.q3 = nan;
        stats.min = nan;
        stats.max = nan;
        stats.validPixels = 0;
        stats.validPercentage = 0.0;

        return stats;
    }

    cv::Scalar meanR =
        cv::mean(rROI, maskROI);

    stats.mean =
        meanR[0];

    stats.median =
        vectorMedian(values);

    stats.mad =
        computeMAD(values);

    stats.q1 =
        percentile(values, 0.25);

    stats.q3 =
        percentile(values, 0.75);

    auto minmax =
        std::minmax_element(
            values.begin(),
            values.end()
        );

    stats.min = *minmax.first;
    stats.max = *minmax.second;

    stats.validPixels =
        static_cast<int>(values.size());

    stats.validPercentage =
        100.0 *
        stats.validPixels /
        static_cast<double>(
            rROI.total()
            );

    return stats;
}