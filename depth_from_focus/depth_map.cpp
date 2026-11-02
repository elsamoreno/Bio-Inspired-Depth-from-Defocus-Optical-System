#include "depth_map.h"
#include "focus_measures.h"

#include <iostream>
#include <algorithm>




#include "depth_map.h"
#include "focus_measures.h"

#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>

// Regions of interest for the three objects
struct ObjectROI
{
    std::string name;
    cv::Rect roi;
};

void generateDepthMap(
    const std::vector<std::string>& imagePaths,
    int blockSize,
    const std::string& outputPath,
    const std::string& method)
{
    if (imagePaths.empty() || blockSize <= 0 ||
        imagePaths.size() > 256) {
        std::cerr << "Invalid image stack or block size." << std::endl;
        return;
    }

    // Select focus measure
    double (*focusMeasure)(const cv::Mat&) = nullptr;

    if (method == "tenengrad")
        focusMeasure = tenengradFocusMeasure;
    else if (method == "laplacian")
        focusMeasure = laplacianFocusMeasure;
    else if (method == "modified_laplacian")
        focusMeasure = modifiedLaplacianFocusMeasure;
    else if (method == "wavelet")
        focusMeasure = waveletFocusMeasure;
    else {
        std::cerr << "Unknown method: " << method << std::endl;
        return;
    }

    cv::Mat firstImage = cv::imread(imagePaths[0]);

    if (firstImage.empty()) {
        std::cerr << "Could not load first image." << std::endl;
        return;
    }

    int width = firstImage.cols;
    int height = firstImage.rows;

    int blocksX = width / blockSize;
    int blocksY = height / blockSize;

    if (blocksX == 0 || blocksY == 0) {
        std::cerr << "Block size is too large." << std::endl;
        return;
    }

    cv::Mat bestScores(blocksY, blocksX, CV_64F,
        cv::Scalar(-1.0));

    cv::Mat sumScores(blocksY, blocksX, CV_64F,
        cv::Scalar(0.0));

    cv::Mat depthIndices(blocksY, blocksX, CV_8U,
        cv::Scalar(0));

    cv::Mat confidenceMask(blocksY, blocksX, CV_8U,
        cv::Scalar(255));

    cv::Mat confidenceValues(blocksY, blocksX, CV_64F,
        cv::Scalar(0.0));

    int validImages = 0;

    std::cout << "\nProcessing method: "
        << method << std::endl;

    // Process focus stack
    for (int i = 0; i < static_cast<int>(imagePaths.size()); i++)
    {
        cv::Mat image = cv::imread(imagePaths[i]);

        if (image.empty() ||
            image.cols != width ||
            image.rows != height) {
            std::cerr << "Skipping invalid image: "
                << imagePaths[i] << std::endl;
            continue;
        }

        validImages++;

        cv::Mat gray;
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);

        for (int by = 0; by < blocksY; by++)
        {
            for (int bx = 0; bx < blocksX; bx++)
            {
                cv::Rect roi(
                    bx * blockSize,
                    by * blockSize,
                    blockSize,
                    blockSize
                );

                cv::Mat block = gray(roi);

                double score = focusMeasure(block);

                sumScores.at<double>(by, bx) += score;

                if (score > bestScores.at<double>(by, bx))
                {
                    bestScores.at<double>(by, bx) = score;
                    depthIndices.at<uchar>(by, bx) =
                        static_cast<uchar>(i);
                }
            }
        }

        std::cout << method << " - Image "
            << i + 1 << "/" << imagePaths.size()
            << std::endl;
    }

    if (validImages == 0) {
        std::cerr << "No valid images processed." << std::endl;
        return;
    }

    // Focus thresholds
    // Empirically selected texture thresholds
    double textureThreshold = 0.0;

    if (method == "tenengrad")
        textureThreshold = 350.0;
    else if (method == "modified_laplacian")
        textureThreshold = 2.5;
    else if (method == "laplacian")
        textureThreshold = 27.0;
    else if (method == "wavelet")
        textureThreshold = 2.5;

    const double confidenceThreshold = 0.15;
    const double epsilon = 1e-9;

    // Calculate confidence mask
    for (int by = 0; by < blocksY; by++)
    {
        for (int bx = 0; bx < blocksX; bx++)
        {
            double maxScore =
                bestScores.at<double>(by, bx);

            double meanScore =
                sumScores.at<double>(by, bx) / validImages;

            double confidence =
                (maxScore - meanScore) /
                (maxScore + epsilon);

            confidenceValues.at<double>(by, bx) = confidence;

            if (maxScore < textureThreshold ||
                confidence < confidenceThreshold)
            {
                confidenceMask.at<uchar>(by, bx) = 0;
            }
        }
    }

    // Save raw depth indices and confidence mask
    cv::imwrite(
        "C:/Users/isabe/Pictures/depth_indices_" + method + ".png",
        depthIndices
    );

    cv::imwrite(
        "C:/Users/isabe/Pictures/depth_mask_" + method + ".png",
        confidenceMask
    );

    int validBlocks = cv::countNonZero(confidenceMask);
    int totalBlocks = blocksX * blocksY;

    std::cout << "Valid blocks: "
        << validBlocks << "/" << totalBlocks
        << " ("
        << 100.0 * validBlocks / totalBlocks
        << "%)" << std::endl;

    // Generate depth map
    cv::Mat depthGray;

    double scale = 255.0 /
        std::max(1, static_cast<int>(imagePaths.size()) - 1);

    depthIndices.convertTo(depthGray, CV_8U, scale);

    cv::Mat depthLarge;
    cv::resize(depthGray, depthLarge,
        cv::Size(width, height),
        0, 0, cv::INTER_NEAREST);

    cv::Mat depthColor;
    cv::applyColorMap(depthLarge, depthColor,
        cv::COLORMAP_TURBO);

    cv::Mat maskLarge;
    cv::resize(confidenceMask, maskLarge,
        cv::Size(width, height),
        0, 0, cv::INTER_NEAREST);

    depthColor.setTo(cv::Scalar(0, 0, 0), maskLarge == 0);

    if (cv::imwrite(outputPath, depthColor))
        std::cout << "Depth map saved: "
        << outputPath << std::endl;

    // Generate confidence map
    cv::Mat confidenceGray;
    confidenceValues.convertTo(confidenceGray, CV_8U, 255.0);

    cv::Mat confidenceLarge;
    cv::resize(confidenceGray, confidenceLarge,
        cv::Size(width, height),
        0, 0, cv::INTER_NEAREST);

    std::string confidencePath =
        "C:/Users/isabe/Pictures/confidence_map_" +
        method + ".png";

    cv::imwrite(confidencePath, confidenceLarge);

    // -------------------------------------------------
    // OBJECT-LEVEL EVALUATION
    // -------------------------------------------------

    std::vector<ObjectROI> objects = {
        {"Tape", cv::Rect(2137, 2944, 1290, 548)},
        {"Bottle", cv::Rect(3605, 121, 927, 3161)},
        {"Mouse", cv::Rect(1823, 2540, 774, 508)}
    };

    std::string csvPath =
        "C:/Users/isabe/Pictures/depth_evaluation.csv";

    // Append one method's results to the CSV
    std::ofstream csv(csvPath, std::ios::app);

    if (!csv.is_open()) {
        std::cerr << "Could not open CSV: "
            << csvPath << std::endl;
        return;
    }

    // Header is written by main.cpp before all methods run
    for (const auto& object : objects)
    {
        // Convert pixel ROI to block coordinates.
        // Use block centers to decide ROI membership.
        std::vector<int> indices;
        std::vector<double> confidences;

        int totalObjectBlocks = 0;

        for (int by = 0; by < blocksY; by++)
        {
            for (int bx = 0; bx < blocksX; bx++)
            {
                int centerX = bx * blockSize + blockSize / 2;
                int centerY = by * blockSize + blockSize / 2;

                if (!object.roi.contains(
                    cv::Point(centerX, centerY)))
                    continue;

                totalObjectBlocks++;

                if (confidenceMask.at<uchar>(by, bx) == 0)
                    continue;

                indices.push_back(
                    static_cast<int>(
                        depthIndices.at<uchar>(by, bx)));

                confidences.push_back(
                    confidenceValues.at<double>(by, bx));
            }
        }

        int validObjectBlocks =
            static_cast<int>(indices.size());

        double coverage = totalObjectBlocks > 0
            ? 100.0 * validObjectBlocks / totalObjectBlocks
            : 0.0;

        int dominantIndex = -1;
        double consistency = 0.0;
        double averageConfidence = 0.0;

        if (!indices.empty())
        {
            // Find the most frequent focus index
            std::vector<int> histogram(
                imagePaths.size(), 0);

            for (int index : indices)
                histogram[index]++;

            dominantIndex = static_cast<int>(
                std::distance(
                    histogram.begin(),
                    std::max_element(
                        histogram.begin(),
                        histogram.end())));

            // Percentage within +/- 1 of dominant index
            int consistentBlocks = 0;

            for (int index : indices)
            {
                if (std::abs(index - dominantIndex) <= 1)
                    consistentBlocks++;
            }

            consistency =
                100.0 * consistentBlocks / indices.size();

            double sumConfidence = 0.0;

            for (double value : confidences)
                sumConfidence += value;

            averageConfidence =
                sumConfidence / confidences.size();
        }

        // Save evaluation results
        csv << method << ","
            << object.name << ","
            << dominantIndex << ","
            << coverage << ","
            << consistency << ","
            << averageConfidence << ","
            << validObjectBlocks << ","
            << totalObjectBlocks << "\n";

        std::cout << object.name
            << " | Dominant index: " << dominantIndex
            << " | Coverage: " << coverage << "%"
            << " | Consistency: " << consistency << "%"
            << " | Mean confidence: "
            << averageConfidence << std::endl;
    }

    csv.close();

    std::cout << "Evaluation appended to: "
        << csvPath << std::endl;
}


