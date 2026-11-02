#include <opencv2/opencv.hpp>
#include <iostream>
#include <filesystem>
#include <vector>
#include <algorithm>
#include "focus_measures.h"
#include "read_data.h"
#include "plot_results.h"
#include "depth_map.h"
#include <fstream>
#include "depth_postprocessing.h"

namespace fs = std::filesystem;



#include <opencv2/opencv.hpp>
#include <iostream>

#include "dfdd.h"


std::string getImageStem(const std::string& path)
{
    return fs::path(path).stem().string();
}

cv::Mat createSignedHeatmap(
    const cv::Mat& image,
    float& minValue,
    float& maxValue)
{
    CV_Assert(image.type() == CV_32F);

    double minVal, maxVal;
    cv::minMaxLoc(image, &minVal, &maxVal);

    // Symmetric range around zero
    double absMax = std::max(std::abs(minVal), std::abs(maxVal));

    minValue = static_cast<float>(-absMax);
    maxValue = static_cast<float>(absMax);

    cv::Mat normalized;

    // Map [-absMax, +absMax] -> [0,255]
    image.convertTo(
        normalized,
        CV_8U,
        255.0 / (2.0 * absMax),
        127.5
    );

    cv::Mat heatmap;

    cv::applyColorMap(
        normalized,
        heatmap,
        cv::COLORMAP_TURBO
    );

    return heatmap;
}

cv::Mat addColorBar(
    const cv::Mat& heatmap,
    float minValue,
    float maxValue)
{
    const int barWidth = 80;

    cv::Mat gradient(
        heatmap.rows,
        1,
        CV_8U
    );

    for (int y = 0; y < gradient.rows; y++)
    {
        gradient.at<uchar>(y, 0) =
            static_cast<uchar>(
                255.0 *
                (gradient.rows - 1 - y) /
                (gradient.rows - 1)
                );
    }

    cv::Mat gradientWide;
    cv::resize(
        gradient,
        gradientWide,
        cv::Size(30, heatmap.rows)
    );

    cv::Mat colorBar;
    cv::applyColorMap(
        gradientWide,
        colorBar,
        cv::COLORMAP_TURBO
    );

    // Space for labels
    cv::Mat labeledBar(
        heatmap.rows,
        barWidth,
        CV_8UC3,
        cv::Scalar(255, 255, 255)
    );

    colorBar.copyTo(
        labeledBar(
            cv::Rect(
                0,
                0,
                colorBar.cols,
                colorBar.rows
            )
        )
    );

    cv::putText(
        labeledBar,
        cv::format("%.3f", maxValue),
        cv::Point(35, 25),
        cv::FONT_HERSHEY_SIMPLEX,
        0.5,
        cv::Scalar(0, 0, 0),
        1
    );

    cv::putText(
        labeledBar,
        "0",
        cv::Point(35, heatmap.rows / 2),
        cv::FONT_HERSHEY_SIMPLEX,
        0.5,
        cv::Scalar(0, 0, 0),
        1
    );

    cv::putText(
        labeledBar,
        cv::format("%.3f", minValue),
        cv::Point(35, heatmap.rows - 10),
        cv::FONT_HERSHEY_SIMPLEX,
        0.5,
        cv::Scalar(0, 0, 0),
        1
    );

    cv::Mat output;

    cv::hconcat(
        heatmap,
        labeledBar,
        output
    );

    return output;
}

void saveMetrics(
    const std::string& outputPath,
    const std::string& imagePlus,
    const std::string& imageMinus,
    double meanR,
    double medianR,
    double validPercentage,
    int gaussianKernelSize,
    float laplacianThreshold)
{
    std::ofstream file(
        outputPath,
        std::ios::app
    );

    if (!file.is_open())
    {
        std::cerr
            << "Could not open metrics file.\n";
        return;
    }

    file << "----------------------------------------\n";
    file << "Image +: " << imagePlus << "\n";
    file << "Image -: " << imageMinus << "\n";
    file << "Gaussian kernel: "
        << gaussianKernelSize << " x "
        << gaussianKernelSize << "\n";

    file << "Laplacian threshold: "
        << laplacianThreshold << "\n";

    file << std::setprecision(8);

    file << "Mean r: "
        << meanR << "\n";

    file << "Median r: "
        << medianR << "\n";

    file << "Valid pixels: "
        << validPercentage << " %\n";

    file << "\n";
}

cv::Mat normalizeForDisplay(const cv::Mat& image)
{
    cv::Mat normalized;

    cv::normalize(
        image,
        normalized,
        0,
        255,
        cv::NORM_MINMAX
    );

    normalized.convertTo(
        normalized,
        CV_8U
    );

    return normalized;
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

int main()
{
    std::string folderPath =
        "C:/Users/elsam/Pictures/digiCamControl/1m_f55_smallrange";

    std::string imagePlusName =
        "DSC_0069.jpg";

    std::string imageMinusName =
        "DSC_0069.jpg";

    std::string pathPlus =
        folderPath + "/" + imagePlusName;

    std::string pathMinus =
        folderPath + "/" + imageMinusName;

    // -----------------------------------------
    // Output folder
    // -----------------------------------------

    fs::path outputFolder =
        fs::path(folderPath) / "dfdd";

    fs::create_directories(outputFolder);

    // -----------------------------------------
    // Load images
    // -----------------------------------------

    cv::Mat imagePlus =
        cv::imread(pathPlus);

    cv::Mat imageMinus =
        cv::imread(pathMinus);

    if (imagePlus.empty() || imageMinus.empty())
    {
        std::cerr
            << "Could not load images.\n";

        return -1;
    }

    // -----------------------------------------
    // DfDD
    // -----------------------------------------

    const int gaussianKernelSize = 25;
    const float laplacianThreshold = 1e-4f;

    DfDDResult result =
        computeR(
            imagePlus,
            imageMinus,
            gaussianKernelSize,
            laplacianThreshold
        );

    // -----------------------------------------
    // Create experiment identifier
    // -----------------------------------------

    std::string plusStem =
        getImageStem(pathPlus);

    std::string minusStem =
        getImageStem(pathMinus);

    std::string pairName =
        plusStem + "_" + minusStem;

    // -----------------------------------------
    // Save delta I
    // -----------------------------------------

    cv::imwrite(
        (
            outputFolder /
            (pairName + "_deltaI.png")
            ).string(),
        normalizeForDisplay(result.deltaI)
    );

    // -----------------------------------------
    // Save Laplacian
    // -----------------------------------------

    cv::imwrite(
        (
            outputFolder /
            (pairName + "_laplacian.png")
            ).string(),
        normalizeForDisplay(result.laplacian)
    );

    // -----------------------------------------
    // Save r with colour bar
    // -----------------------------------------

    float rMin, rMax;

    cv::Mat rHeatmap =
        createSignedHeatmap(
            result.r,
            rMin,
            rMax
        );
    rHeatmap.setTo(cv::Scalar(0, 0, 0), ~result.validMask);

    cv::Mat rWithBar =
        addColorBar(
            rHeatmap,
            rMin,
            rMax
        );

    cv::imwrite(
        (
            outputFolder /
            (pairName + "_r.png")
            ).string(),
        rWithBar
    );

    // -----------------------------------------
    // ROI
    // -----------------------------------------

    cv::Rect roi(
        2250,
        1500,
        1500,
        1000
    );

    cv::Mat rROI =
        result.r(roi);

    cv::Mat maskROI =
        result.validMask(roi);

    // -----------------------------------------
    // Statistics
    // -----------------------------------------

    cv::Scalar meanR =
        cv::mean(
            rROI,
            maskROI
        );

    double medianR =
        maskedMedian(
            rROI,
            maskROI
        );

    double validPercentage =
        100.0 *
        cv::countNonZero(maskROI) /
        static_cast<double>(
            maskROI.total()
            );

    std::cout
        << "Pair: "
        << pairName
        << "\n";

    std::cout
        << "Mean r = "
        << meanR[0]
        << "\n";

    std::cout
        << "Median r = "
        << medianR
        << "\n";

    std::cout
        << "Valid pixels = "
        << validPercentage
        << " %\n";

    // -----------------------------------------
    // Save metrics
    // -----------------------------------------

    saveMetrics(
        (
            outputFolder /
            (pairName + "metrics.txt")
            ).string(),

        imagePlusName,
        imageMinusName,

        meanR[0],
        medianR,
        validPercentage,

        gaussianKernelSize,
        laplacianThreshold
    );

    return 0;
}