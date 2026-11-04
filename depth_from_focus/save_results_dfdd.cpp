#include "save_results_dfdd.h"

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
    int gaussianKernelSize,
    const cv::Rect& noiseROI,
    const cv::Rect& analysisROI,
    const NoiseStats& noiseStats,
    const RStats& rStats)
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

    file << std::setprecision(10);

    file << "----------------------------------------\n";

    file << "Image +: "
        << imagePlus << "\n";

    file << "Image -: "
        << imageMinus << "\n";

    file << "Gaussian kernel: "
        << gaussianKernelSize
        << " x "
        << gaussianKernelSize
        << "\n\n";


    // --------------------------------
    // Noise ROI
    // --------------------------------

    file << "--- Noise ROI ---\n";

    file << "ROI: x="
        << noiseROI.x
        << ", y="
        << noiseROI.y
        << ", width="
        << noiseROI.width
        << ", height="
        << noiseROI.height
        << "\n";

    file << "Sigma criterion: "
        << noiseStats.kSigma
        << "\n";

    file << "Median filtered Laplacian: "
        << noiseStats.medianLaplacian
        << "\n";

    file << "MAD filtered Laplacian: "
        << noiseStats.madLaplacian
        << "\n";

    file << "Estimated sigma Laplacian: "
        << noiseStats.sigmaLaplacian
        << "\n";

    file << "Laplacian threshold: "
        << noiseStats.threshold
        << "\n\n";


    // --------------------------------
    // Analysis ROI
    // --------------------------------

    file << "--- Analysis ROI ---\n";

    file << "ROI: x="
        << analysisROI.x
        << ", y="
        << analysisROI.y
        << ", width="
        << analysisROI.width
        << ", height="
        << analysisROI.height
        << "\n";

    file << "Mean r: "
        << rStats.mean
        << "\n";

    file << "Median r: "
        << rStats.median
        << "\n";

    file << "MAD r: "
        << rStats.mad
        << "\n";

    file << "Q1 r: "
        << rStats.q1
        << "\n";

    file << "Q3 r: "
        << rStats.q3
        << "\n";

    file << "IQR r: "
        << rStats.q3 - rStats.q1
        << "\n";

    file << "Minimum r: "
        << rStats.min
        << "\n";

    file << "Maximum r: "
        << rStats.max
        << "\n";

    file << "Laplacian-supported pixels: "
        << rStats.validPixels
        << "\n";

    file << "Laplacian-supported percentage: "
        << rStats.validPercentage
        << " %\n";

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

void saveRMatrix(
    const std::string& path,
    const cv::Mat& r,
    const cv::Mat& validMask)
{
    cv::FileStorage file(
        path,
        cv::FileStorage::WRITE
    );

    file << "r" << r;
    file << "validMask" << validMask;

    file.release();
}

cv::Mat createSignedHeatmap(
    const cv::Mat& image,
    float rLimit)
{
    CV_Assert(image.type() == CV_32F);

    cv::Mat clipped;

    cv::max(image, -rLimit, clipped);
    cv::min(clipped, rLimit, clipped);

    cv::Mat normalized;

    clipped.convertTo(
        normalized,
        CV_8U,
        255.0 / (2.0 * rLimit),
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
