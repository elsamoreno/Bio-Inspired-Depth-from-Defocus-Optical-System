
#include "plot_results.h"
#include <algorithm>
#include <cmath>
#include <iostream>


// Visual comparison of the focus responses across the focal stack.
// Independent normalization allows measures with different numerical
// scales to be displayed on the same plot.

void plotFocusComparison(
    const std::vector<double>& laplacianScores,
    const std::vector<double>& tenengradScores,
    const std::vector<double>& modifiedLaplacianScores,
    const std::vector<double>& waveletScores,
    const std::string& outputPath)
{
    // Define the canvas dimensions and plot margins in pixels.
    const int width = 1100;
    const int height = 750;

    const int left = 100;
    const int right = 50;
    const int top = 90;
    const int bottom = 190;

    cv::Mat plot(height, width, CV_8UC3, cv::Scalar(255, 255, 255));

    // Group the focus scores, method names and display colors
    // in the same order for consistent plotting and labeling.
    std::vector<std::vector<double>> scores = {
        laplacianScores,
        tenengradScores,
        modifiedLaplacianScores,
        waveletScores
    };

    std::vector<std::string> names = {
        "Laplacian",
        "Tenengrad",
        "Modified Laplacian",
        "Wavelet (Haar)"
    };

    // OpenCV represents colors in BGR order.
    std::vector<cv::Scalar> colors = {
        cv::Scalar(220, 80, 40),
        cv::Scalar(50, 160, 50),
        cv::Scalar(40, 100, 220),
        cv::Scalar(180, 60, 180)
    };

    size_t n = laplacianScores.size();

    // At least two focus positions are required to draw a curve.
    if (n < 2) {
        std::cerr << "Not enough data to plot." << std::endl;
        return;
    }

    // All methods must contain the same number of focus scores
    // so that their responses correspond to the same image indices.
    for (const auto& series : scores) {
        if (series.size() != n) {
            std::cerr << "Score vectors have different sizes." << std::endl;
            return;
        }
    }

    const int plotWidth = width - left - right;
    const int plotHeight = height - top - bottom;

    // Draw the plot title.
    cv::putText(plot, "Focus Measure Comparison",
        cv::Point(320, 40), cv::FONT_HERSHEY_SIMPLEX,
        1.0, cv::Scalar(30, 30, 30), 2);

    // Draw horizontal grid lines and normalized score labels
    // from 0 to 1 in increments of 0.2.
    for (int k = 0; k <= 5; k++) {
        double value = k / 5.0;
        int y = top + plotHeight - static_cast<int>(value * plotHeight);

        cv::line(plot, cv::Point(left, y),
            cv::Point(width - right, y),
            cv::Scalar(225, 225, 225), 1);

        cv::putText(plot, cv::format("%.1f", value),
            cv::Point(55, y + 5),
            cv::FONT_HERSHEY_SIMPLEX,
            0.5, cv::Scalar(70, 70, 70), 1);
    }

    // Draw the vertical and horizontal axes.
    cv::line(plot, cv::Point(left, top),
        cv::Point(left, height - bottom),
        cv::Scalar(40, 40, 40), 2);

    cv::line(plot, cv::Point(left, height - bottom),
        cv::Point(width - right, height - bottom),
        cv::Scalar(40, 40, 40), 2);

    // Label every fifth image index along the horizontal axis.
    // Image indices represent discrete focus positions, not metric depth.
    for (size_t i = 0; i < n; i += 5) {
        int x = left + static_cast<int>(
            i * plotWidth / static_cast<double>(n - 1));

        cv::putText(plot, std::to_string(i),
            cv::Point(x - 8, height - bottom + 25),
            cv::FONT_HERSHEY_SIMPLEX, 0.5,
            cv::Scalar(70, 70, 70), 1);
    }

    cv::putText(plot, "Image index",
        cv::Point(width / 2 - 55, height - 30),
        cv::FONT_HERSHEY_SIMPLEX, 0.7,
        cv::Scalar(40, 40, 40), 2);

    cv::putText(plot, "Normalized focus score",
        cv::Point(100, 70),
        cv::FONT_HERSHEY_SIMPLEX, 0.55,
        cv::Scalar(70, 70, 70), 1);

    // Plot the normalized focus curve for each method.
    for (size_t m = 0; m < scores.size(); m++) {

        // Normalize each method independently by its maximum score.
        // This preserves the shape and peak location of the curve,
        // but does not allow absolute score magnitudes to be compared.
        double maxScore = *std::max_element(
            scores[m].begin(), scores[m].end());

        // Skip curves with no positive maximum to avoid division by zero.
        if (maxScore <= 0)
            continue;

        // Connect consecutive focus responses with line segments.
        for (size_t i = 1; i < n; i++) {

            double previous = scores[m][i - 1] / maxScore;
            double current = scores[m][i] / maxScore;

            // Convert image indices to horizontal canvas coordinates.
            int x1 = left + static_cast<int>(
                (i - 1) * plotWidth / static_cast<double>(n - 1));
            int x2 = left + static_cast<int>(
                i * plotWidth / static_cast<double>(n - 1));

            // Convert normalized scores to vertical canvas coordinates.
            // Image coordinates increase downwards, so the vertical
            // mapping is inverted to display higher scores at the top.
            int y1 = top + plotHeight -
                static_cast<int>(previous * plotHeight);
            int y2 = top + plotHeight -
                static_cast<int>(current * plotHeight);

            cv::line(plot, cv::Point(x1, y1),
                cv::Point(x2, y2), colors[m], 2, cv::LINE_AA);
        }

        // Add the method name and corresponding color to the legend.
        int legendX = 680;
        int legendY = 595 + static_cast<int>(m) * 18;

        cv::line(plot, cv::Point(legendX, legendY),
            cv::Point(legendX + 30, legendY),
            colors[m], 3);

        cv::putText(plot, names[m],
            cv::Point(legendX + 40, legendY + 5),
            cv::FONT_HERSHEY_SIMPLEX, 0.55,
            cv::Scalar(40, 40, 40), 1);
    }

    // Save the completed comparison plot to the specified output path.
    if (cv::imwrite(outputPath, plot))
        std::cout << "Graph saved to: " << outputPath << std::endl;
    else
        std::cerr << "Could not save graph." << std::endl;
}
