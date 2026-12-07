#include "visualization.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

cv::Mat createDepthMapPlot(
    const cv::Mat& depthMap,
    double minDepth,
    double maxDepth)
{
    if (depthMap.type() != CV_32F)
        throw std::invalid_argument("Depth map must be CV_32F.");

    if (!(maxDepth > minDepth))
        throw std::invalid_argument("Depth-map display range is invalid.");

    cv::Mat normalized(depthMap.size(), CV_8U, cv::Scalar(0));

    for (int y = 0; y < depthMap.rows; ++y)
    {
        const float* depthRow = depthMap.ptr<float>(y);
        uchar* normalizedRow = normalized.ptr<uchar>(y);

        for (int x = 0; x < depthMap.cols; ++x)
        {
            const float depth = depthRow[x];
            if (!std::isfinite(depth))
                continue;

            const double value = std::clamp(
                (static_cast<double>(depth) - minDepth) / (maxDepth - minDepth),
                0.0,
                1.0);

            normalizedRow[x] = static_cast<uchar>(255.0 * value);
        }
    }

    cv::Mat depthColor;
    cv::applyColorMap(normalized, depthColor, cv::COLORMAP_TURBO);

    for (int y = 0; y < depthMap.rows; ++y)
    {
        const float* depthRow = depthMap.ptr<float>(y);
        cv::Vec3b* colorRow = depthColor.ptr<cv::Vec3b>(y);

        for (int x = 0; x < depthMap.cols; ++x)
        {
            if (!std::isfinite(depthRow[x]))
                colorRow[x] = cv::Vec3b(0, 0, 0);
        }
    }

    constexpr int gap = 15;
    constexpr int barWidth = 30;
    constexpr int textWidth = 110;

    cv::Mat output(
        depthMap.rows,
        depthMap.cols + gap + barWidth + textWidth,
        CV_8UC3,
        cv::Scalar(255, 255, 255));

    depthColor.copyTo(output(cv::Rect(0, 0, depthColor.cols, depthColor.rows)));

    cv::Mat gradient(depthMap.rows, 1, CV_8U);
    for (int y = 0; y < gradient.rows; ++y)
    {
        const double t = gradient.rows > 1
            ? 1.0 - static_cast<double>(y) / static_cast<double>(gradient.rows - 1)
            : 1.0;

        gradient.at<uchar>(y, 0) = static_cast<uchar>(255.0 * t);
    }

    cv::Mat gradientWide;
    cv::resize(
        gradient,
        gradientWide,
        cv::Size(barWidth, depthMap.rows),
        0,
        0,
        cv::INTER_NEAREST);

    cv::Mat colorBar;
    cv::applyColorMap(gradientWide, colorBar, cv::COLORMAP_TURBO);

    const int barX = depthMap.cols + gap;
    colorBar.copyTo(output(cv::Rect(barX, 0, barWidth, depthMap.rows)));

    const auto addLabel = [&](double depth, int y)
    {
        const std::string label = cv::format("%.0f mm", depth);
        cv::putText(
            output,
            label,
            cv::Point(barX + barWidth + 10, y),
            cv::FONT_HERSHEY_SIMPLEX,
            0.6,
            cv::Scalar(0, 0, 0),
            2);
    };

    addLabel(maxDepth, std::min(25, depthMap.rows - 1));
    addLabel((maxDepth + minDepth) / 2.0, depthMap.rows / 2);
    addLabel(minDepth, std::max(15, depthMap.rows - 10));

    return output;
}
