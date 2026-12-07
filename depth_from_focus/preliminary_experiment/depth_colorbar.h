#pragma once
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <iostream>
#include <string>
#include <algorithm>
#include <cmath>
#include "config.h"

// -------------------------------------------------
// RELATIVE DEPTH COLORBAR
// -------------------------------------------------

// Add a TURBO colorbar to an existing BGR relative depth map.
//
// The input colors must have been generated using the normalization:
// intensity = focusIndex * 255 / maxIndex.
//
// The colorbar represents focus indices rather than metric distances.
// A separate output image is created without modifying the input map.
inline bool saveDepthMapWithColorbar(
    const cv::Mat& depthBgr,
    const std::string& fileName,
    int maxIndex = 25)
{
    // Require a non-empty, three-channel, 8-bit image
    // and a positive maximum focus index.
    if (depthBgr.empty() || depthBgr.type() != CV_8UC3 || maxIndex <= 0)
        return false;

    // Create the output directory if it does not already exist.
    const std::filesystem::path directory = Config::COLORMAPS_PATH;
    std::error_code ec;
    std::filesystem::create_directories(directory, ec);
    if (ec) {
        std::cerr << "Cannot create colorbar directory: " << ec.message() << '\n';
        return false;
    }

    // Scale the layout according to the image height.
    // This keeps the colorbar, margins and text legible
    // when working with different image resolutions.
    const double s = std::max(0.75, depthBgr.rows / 1400.0);
    const int margin = cvRound(28 * s);
    const int barWidth = cvRound(26 * s);
    const int tickLength = cvRound(12 * s);
    const int rightPanel = cvRound(180 * s);
    const int top = cvRound(85 * s);
    const int bottom = depthBgr.rows - margin;
    const int barHeight = bottom - top;
    const int barX = depthBgr.cols + margin;
    const double fontScale = 0.65 * s;
    const int fontThickness = std::max(1, cvRound(2 * s));

    // Create a white canvas with additional space on the right
    // for the colorbar and below the image for the validity legend.
    cv::Mat result(depthBgr.rows + cvRound(48 * s), depthBgr.cols + rightPanel,
        CV_8UC3, cv::Scalar(255, 255, 255));
    depthBgr.copyTo(result(cv::Rect(0, 0, depthBgr.cols, depthBgr.rows)));

    // Generate a vertical grayscale gradient using the same
    // normalization as the relative depth maps.
    // The maximum focus index is displayed at the top
    // and index zero at the bottom.
    cv::Mat barGray(barHeight, barWidth, CV_8UC1);
    for (int y = 0; y < barHeight; ++y) {
        double index = maxIndex * (1.0 - static_cast<double>(y) /
            std::max(1, barHeight - 1));
        uchar colorIndex = cv::saturate_cast<uchar>(index * 255.0 / maxIndex);
        barGray.row(y).setTo(colorIndex);
    }

    // Apply the same TURBO color mapping used for the depth image
    // to ensure that the colorbar represents its encoded values.
    cv::Mat barColor;
    cv::applyColorMap(barGray, barColor, cv::COLORMAP_TURBO);
    barColor.copyTo(result(cv::Rect(barX, top, barWidth, barHeight)));
    cv::rectangle(result, cv::Rect(barX, top, barWidth, barHeight),
        cv::Scalar(30, 30, 30), std::max(1, cvRound(s)));

    // Use fixed tick labels corresponding to the 26-image
    // focal stack of the preliminary experiment.
    // Ticks exceeding maxIndex are omitted.
    const cv::Scalar ink(25, 25, 25);
    const int ticks[] = { 0, 5, 10, 15, 20, 25 };
    for (int tick : ticks) {
        if (tick > maxIndex) continue;

        // Convert each focus index to its vertical colorbar position.
        int y = top + cvRound((1.0 - static_cast<double>(tick) / maxIndex) * (barHeight - 1));
        cv::line(result, cv::Point(barX + barWidth, y),
            cv::Point(barX + barWidth + tickLength, y), ink,
            std::max(1, cvRound(2 * s)));
        cv::putText(result, std::to_string(tick),
            cv::Point(barX + barWidth + tickLength + cvRound(8 * s),
                y + cvRound(7 * s)),
            cv::FONT_HERSHEY_SIMPLEX, fontScale, ink, fontThickness,
            cv::LINE_AA);
    }

    // Identify the displayed quantity as a focus index,
    // rather than a physical distance.
    cv::putText(result, "Focus index", cv::Point(barX, cvRound(42 * s)),
        cv::FONT_HERSHEY_SIMPLEX, fontScale, ink, fontThickness, cv::LINE_AA);

    // Explain the meaning of black pixels in the depth map.
    // Black represents an invalid estimate, not a focus index of zero.
    const int legendY = depthBgr.rows + cvRound(14 * s);
    cv::rectangle(result,
        cv::Rect(margin, legendY, cvRound(20 * s), cvRound(20 * s)),
        cv::Scalar(0, 0, 0), cv::FILLED);
    cv::putText(result, "Black = invalid / no depth estimate",
        cv::Point(margin + cvRound(30 * s), legendY + cvRound(16 * s)),
        cv::FONT_HERSHEY_SIMPLEX, fontScale, ink,
        fontThickness, cv::LINE_AA);

    // Save the annotated visualization as a separate image.
    const std::filesystem::path output = directory / fileName;
    if (!cv::imwrite(output.string(), result)) {
        std::cerr << "Could not save: " << output.string() << '\n';
        return false;
    }
    std::cout << "Colorbar map saved: " << output.string()
        << " (black pixels = invalid/no estimate)\n";
    return true;
}


// -------------------------------------------------
// METRIC DEPTH COLORBAR
// -------------------------------------------------

// Add a TURBO colorbar to an existing metric depth visualization.
//
// The input colors must represent distances normalized according to:
// intensity = 255 * (depth - minCm) / (maxCm - minCm).
//
// The default range of 120 to 150 cm corresponds to the internal
// calibration of the preliminary experiment.
// Other ranges can be specified through minCm and maxCm,
// such as 100 to 200 cm for the external checkerboard calibration.
//
// This function adds visualization elements only.
// It does not perform calibration or modify numerical depth estimates.
inline bool saveMetricDepthMapWithColorbar(
    const cv::Mat& depthBgr,
    const std::string& fileName,
    double minCm = 120.0,
    double maxCm = 150.0)
{
    // Validate the input image and metric depth interval.
    if (depthBgr.empty() || depthBgr.type() != CV_8UC3 || maxCm <= minCm)
        return false;

    // Create the output directory if necessary.
    const std::filesystem::path directory = Config::COLORMAPS_PATH;
    std::error_code ec;
    std::filesystem::create_directories(directory, ec);
    if (ec) {
        std::cerr << "Cannot create directory: " << ec.message() << '\n';
        return false;
    }

    // Scale the visualization layout according to the image height.
    const double s = std::max(0.75, depthBgr.rows / 1400.0);
    const int margin = cvRound(28 * s);
    const int barWidth = cvRound(26 * s);
    const int panelWidth = cvRound(190 * s);
    const int top = cvRound(85 * s);
    const int bottom = depthBgr.rows - margin;
    const int barHeight = bottom - top;
    const int barX = depthBgr.cols + margin;
    const double fontScale = 0.65 * s;
    const int thickness = std::max(1, cvRound(2 * s));
    const cv::Scalar ink(25, 25, 25);

    // Create an extended canvas for the metric colorbar and legend.
    // Preserve the original depth visualization.
    cv::Mat result(depthBgr.rows + cvRound(48 * s),
        depthBgr.cols + panelWidth, CV_8UC3,
        cv::Scalar(255, 255, 255));
    depthBgr.copyTo(result(cv::Rect(0, 0, depthBgr.cols, depthBgr.rows)));

    // Generate a normalized grayscale gradient from 255 at the top
    // to zero at the bottom, corresponding to maxCm and minCm.
    cv::Mat barGray(barHeight, barWidth, CV_8UC1);
    for (int y = 0; y < barHeight; ++y) {
        const double normalized = 1.0 - static_cast<double>(y) /
            std::max(1, barHeight - 1);
        barGray.row(y).setTo(cv::saturate_cast<uchar>(255.0 * normalized));
    }

    // Apply the same TURBO mapping as the metric depth image.
    cv::Mat barColor;
    cv::applyColorMap(barGray, barColor, cv::COLORMAP_TURBO);
    barColor.copyTo(result(cv::Rect(barX, top, barWidth, barHeight)));
    cv::rectangle(result, cv::Rect(barX, top, barWidth, barHeight), ink, 1);

    // Generate five equally spaced tick positions across
    // the specified metric depth interval.
    // Tick labels are rounded to integer centimeters for readability.
    for (int n = 0; n <= 4; ++n) {
        const double cm = minCm + (maxCm - minCm) * n / 4.0;
        const int y = top + cvRound((1.0 - n / 4.0) * (barHeight - 1));
        cv::line(result, cv::Point(barX + barWidth, y),
            cv::Point(barX + barWidth + cvRound(12 * s), y), ink, thickness);
        cv::putText(result, std::to_string(cvRound(cm)),
            cv::Point(barX + barWidth + cvRound(20 * s), y + cvRound(7 * s)),
            cv::FONT_HERSHEY_SIMPLEX, fontScale, ink, thickness, cv::LINE_AA);
    }

    // Label the colorbar with the physical depth unit.
    cv::putText(result, "Depth (cm)",
        cv::Point(barX, std::max(cvRound(18 * s), top - cvRound(6 * s))),
        cv::FONT_HERSHEY_SIMPLEX, fontScale, ink, thickness, cv::LINE_AA);

    // Black pixels represent unavailable metric estimates,
    // including blocks rejected during filtering and blocks
    // outside the calibrated focus-index range.
    const int legendY = depthBgr.rows + cvRound(14 * s);
    cv::rectangle(result,
        cv::Rect(margin, legendY, cvRound(20 * s), cvRound(20 * s)),
        cv::Scalar(0, 0, 0), cv::FILLED);
    cv::putText(result, "Black = invalid / outside calibration range",
        cv::Point(margin + cvRound(30 * s), legendY + cvRound(16 * s)),
        cv::FONT_HERSHEY_SIMPLEX, fontScale, ink, thickness, cv::LINE_AA);

    // Save the metric depth visualization with its colorbar and legend.
    const auto path = directory / fileName;
    if (!cv::imwrite(path.string(), result)) {
        std::cerr << "Could not save: " << path.string() << '\n';
        return false;
    }
    std::cout << "Metric colorbar map saved: " << path.string() << '\n';
    return true;
}
