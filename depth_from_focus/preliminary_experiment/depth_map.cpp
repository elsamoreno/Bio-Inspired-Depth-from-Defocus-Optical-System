#include "depth_map.h"
#include "depth_colorbar.h"
#include "focus_measures.h"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
#include <limits>
#include "config.h"


// Rectangular regions of interest defined in image pixel coordinates.
// Used to evaluate the three objects in the preliminary experiment.
struct ObjectROI
{
    std::string name;
    cv::Rect roi;
};


// Estimate relative depth from an ordered focal stack.
// Each image block is assigned the focus index at which its
// focus measure reaches its maximum value.

void generateDepthMap(
    const std::vector<std::string>& imagePaths,
    int blockSize,
    const std::string& outputPath,
    const std::string& method)
{
    std::filesystem::create_directories(Config::RESULTS_PATH);
    // Validate the input parameters.
    // The stack is limited to 256 images because integer focus
    // indices are stored as unsigned 8-bit values.
    if (imagePaths.empty() || blockSize <= 0 ||
        imagePaths.size() > 256) {
        std::cerr << "Invalid image stack or block size." << std::endl;
        return;
    }

    // Select the focus measure using a function pointer.
    // This allows the same depth estimation pipeline to be used
    // for all four focus measures.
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

    // Use the first image to determine the dimensions of the stack.
    cv::Mat firstImage = cv::imread(imagePaths[0]);

    if (firstImage.empty()) {
        std::cerr << "Could not load first image." << std::endl;
        return;
    }

    int width = firstImage.cols;
    int height = firstImage.rows;

    // Divide the image into non-overlapping square blocks.
    // Only complete blocks are processed; any remaining pixels
    // at the image boundaries are excluded from the calculations.
    int blocksX = width / blockSize;
    int blocksY = height / blockSize;

    if (blocksX == 0 || blocksY == 0) {
        std::cerr << "Block size is too large." << std::endl;
        return;
    }

    // Maximum focus score observed for each block.
    cv::Mat bestScores(blocksY, blocksX, CV_64F,
        cv::Scalar(-1.0));

    // Accumulated focus scores used to calculate the mean response.
    cv::Mat sumScores(blocksY, blocksX, CV_64F,
        cv::Scalar(0.0));

    // Integer focus index corresponding to the maximum score.
    cv::Mat depthIndices(blocksY, blocksX, CV_8U,
        cv::Scalar(0));

    // Binary validity mask: 255 for accepted blocks and 0 for rejected blocks.
    // All blocks are initially considered valid.
    cv::Mat confidenceMask(blocksY, blocksX, CV_8U,
        cv::Scalar(255));

    // Continuous confidence value associated with each block.
    cv::Mat confidenceValues(blocksY, blocksX, CV_64F,
        cv::Scalar(0.0));

    // Store the complete focus curve of every block.
    // These values are required for sub-index interpolation
    // and subsequent analysis of the focus responses.
    // NaN identifies scores that have not been computed.
    std::vector<cv::Mat> focusScores(imagePaths.size());
    for (size_t i = 0; i < imagePaths.size(); ++i)
    {
        focusScores[i] = cv::Mat(
            blocksY, blocksX, CV_64F,
            cv::Scalar(std::numeric_limits<double>::quiet_NaN())
        );
    }

    int validImages = 0;

    std::cout << "\nProcessing method: "
        << method << std::endl;


    // -------------------------------------------------
    // BLOCK-BASED FOCUS ESTIMATION
    // -------------------------------------------------

    // Process the images sequentially in focal stack order.
    for (int i = 0; i < static_cast<int>(imagePaths.size()); i++)
    {
        cv::Mat image = cv::imread(imagePaths[i]);

        // Skip unreadable images or images with inconsistent dimensions.
        // The original focus indices are preserved even when an image
        // is skipped.
        if (image.empty() ||
            image.cols != width ||
            image.rows != height) {
            std::cerr << "Skipping invalid image: "
                << imagePaths[i] << std::endl;
            continue;
        }

        validImages++;

        // Convert the image to grayscale before evaluating local sharpness.
        cv::Mat gray;
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);

        for (int by = 0; by < blocksY; by++)
        {
            for (int bx = 0; bx < blocksX; bx++)
            {
                // Convert block coordinates to image pixel coordinates.
                cv::Rect roi(
                    bx * blockSize,
                    by * blockSize,
                    blockSize,
                    blockSize
                );

                cv::Mat block = gray(roi);

                // Evaluate the selected focus measure and store the response
                // at the current focus position.
                double score = focusMeasure(block);
                focusScores[i].at<double>(by, bx) = score;

                sumScores.at<double>(by, bx) += score;

                // Update the maximum focus score and its corresponding index.
                // This implements the discrete argmax of the focus curve.
                // If two scores are equal, the earlier index is retained.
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


    // -------------------------------------------------
    // TEXTURE AND CONFIDENCE FILTERING
    // -------------------------------------------------

    // Empirically selected minimum focus scores.
    // Each focus measure requires a different threshold because
    // the measures have different numerical scales.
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

    // Evaluate the reliability of the estimated focus index.
    for (int by = 0; by < blocksY; by++)
    {
        for (int bx = 0; bx < blocksX; bx++)
        {
            double maxScore =
                bestScores.at<double>(by, bx);

            // Calculate the mean response using only successfully
            // processed images.
            double meanScore =
                sumScores.at<double>(by, bx) / validImages;

            // Measure how strongly the maximum focus response stands
            // out relative to the mean response across the stack.
            // A nearly flat focus curve produces a low confidence value.
            // Epsilon prevents division by zero.
            double confidence =
                (maxScore - meanScore) /
                (maxScore + epsilon);

            confidenceValues.at<double>(by, bx) = confidence;

            // Reject blocks with insufficient texture or an insufficiently
            // pronounced focus peak. Both criteria must be satisfied
            // for a block to remain valid.
            if (maxScore < textureThreshold ||
                confidence < confidenceThreshold)
            {
                confidenceMask.at<uchar>(by, bx) = 0;
            }
        }
    }


    // Count rejected blocks according to the criterion responsible
    // for their rejection. The categories are mutually exclusive.
    int rejectedByScoreOnly = 0;
    int rejectedByConfidenceOnly = 0;
    int rejectedByBoth = 0;
    int acceptedBlocks = 0;

    for (int by = 0; by < blocksY; ++by)
    {
        for (int bx = 0; bx < blocksX; ++bx)
        {
            double maxScore = bestScores.at<double>(by, bx);
            double confidence = confidenceValues.at<double>(by, bx);

            bool lowScore = maxScore < textureThreshold;
            bool lowConfidence = confidence < confidenceThreshold;

            if (lowScore && lowConfidence)
                ++rejectedByBoth;
            else if (lowScore)
                ++rejectedByScoreOnly;
            else if (lowConfidence)
                ++rejectedByConfidenceOnly;
            else
                ++acceptedBlocks;
        }
    }

    std::cout << "\nConfidence filtering breakdown:\n";
    std::cout << "Rejected by score only: "
        << rejectedByScoreOnly << '\n';
    std::cout << "Rejected by confidence only: "
        << rejectedByConfidenceOnly << '\n';
    std::cout << "Rejected by both: "
        << rejectedByBoth << '\n';
    std::cout << "Accepted blocks: "
        << acceptedBlocks << '\n';


    // -------------------------------------------------
    // SUB-INDEX FOCUS PEAK INTERPOLATION
    // -------------------------------------------------

    // Refine the discrete focus index by fitting a parabola to the
    // maximum focus score and its two neighboring samples.
    // Floating-point indices provide finer resolution than the
    // original discrete focus positions.
    // Invalid blocks retain their initial NaN values.
    cv::Mat refinedIndices(
        blocksY, blocksX, CV_32F,
        cv::Scalar(std::numeric_limits<float>::quiet_NaN()));

    int refinedBlocks = 0;
    int boundaryBlocks = 0;
    int rejectedFits = 0;

    for (int by = 0; by < blocksY; by++)
    {
        for (int bx = 0; bx < blocksX; bx++)
        {
            // Refine only blocks accepted by the confidence filtering.
            if (confidenceMask.at<uchar>(by, bx) == 0)
                continue;

            int index = static_cast<int>(
                depthIndices.at<uchar>(by, bx));

            // A peak at either end of the stack does not have
            // both neighboring samples required for interpolation.
            // Retain the original integer index in these cases.
            if (index == 0 ||
                index == static_cast<int>(imagePaths.size()) - 1)
            {
                refinedIndices.at<float>(by, bx) =
                    static_cast<float>(index);
                boundaryBlocks++;
                continue;
            }

            // Retrieve the three focus scores used in the parabolic fit.
            double left =
                focusScores[index - 1].at<double>(by, bx);

            double center =
                focusScores[index].at<double>(by, bx);

            double right =
                focusScores[index + 1].at<double>(by, bx);

            // Missing or non-finite samples prevent a reliable fit.
            // Fall back to the original integer focus index.
            if (!std::isfinite(left) ||
                !std::isfinite(center) ||
                !std::isfinite(right))
            {
                refinedIndices.at<float>(by, bx) =
                    static_cast<float>(index);
                rejectedFits++;
                continue;
            }

            // Second difference of the three focus scores.
            // Its sign and magnitude describe the local curvature
            // of the fitted parabola.
            double denominator =
                left - 2.0 * center + right;

            // Require a concave parabola with sufficient curvature.
            // The scale-dependent tolerance avoids unstable fits
            // when the focus peak is nearly flat.
            double curvatureScale =
                std::max(1.0, std::abs(center));

            if (denominator >= -1e-9 * curvatureScale)
            {
                refinedIndices.at<float>(by, bx) =
                    static_cast<float>(index);
                rejectedFits++;
                continue;
            }

            // Calculate the displacement of the parabolic maximum
            // relative to the original integer focus index.
            double offset =
                0.5 * (left - right) / denominator;

            // Accept only finite offsets within half a focus-index step.
            // Otherwise, retain the original integer estimate.
            if (!std::isfinite(offset) ||
                std::abs(offset) > 0.5)
            {
                refinedIndices.at<float>(by, bx) =
                    static_cast<float>(index);
                rejectedFits++;
                continue;
            }

            // Store the refined focus index.
            refinedIndices.at<float>(by, bx) =
                static_cast<float>(index + offset);

            refinedBlocks++;
        }
    }

    std::cout << "\nSub-index interpolation:\n"
        << "Interpolated blocks: " << refinedBlocks << "\n"
        << "Boundary blocks: " << boundaryBlocks << "\n"
        << "Rejected fits: " << rejectedFits << std::endl;


    // -------------------------------------------------
    // EXPORT FOCUS CURVES
    // -------------------------------------------------

    // Export one row per accepted block and available focus sample.
    // The previously computed focus scores are reused, avoiding
    // additional focus-measure calculations.
    const std::string curvesPath =
        (Config::RESULTS_PATH / ("focus_curves_" + method + ".csv")).string();
    std::ofstream curvesCsv(curvesPath);
    if (curvesCsv.is_open())
    {
        curvesCsv << "Object,BlockX,BlockY,ImageIndex,FocusScore,"
            "NormalizedScore,OriginalIndex,RefinedIndex,Confidence\n";

        // Fixed object regions defined for the preliminary scene.
        const std::vector<ObjectROI> curveObjects = {
            {"Tape", cv::Rect(2137, 2944, 1290, 548)},
            {"Bottle", cv::Rect(3605, 121, 927, 3161)},
            {"Mouse", cv::Rect(1823, 2540, 774, 508)}
        };

        int exportedBlocks = 0;
        for (int by = 0; by < blocksY; ++by)
        {
            for (int bx = 0; bx < blocksX; ++bx)
            {
                if (confidenceMask.at<uchar>(by, bx) == 0)
                    continue;

                // Assign an object label according to the block center.
                // Blocks outside the defined regions are labeled Background.
                // For overlapping regions, the first matching ROI is used.
                const cv::Point center(
                    bx * blockSize + blockSize / 2,
                    by * blockSize + blockSize / 2);
                std::string objectName = "Background";
                for (const auto& object : curveObjects)
                {
                    if (object.roi.contains(center))
                    {
                        objectName = object.name;
                        break;
                    }
                }

                const double maximum = bestScores.at<double>(by, bx);
                const double confidence = confidenceValues.at<double>(by, bx);
                const int original = static_cast<int>(
                    depthIndices.at<uchar>(by, bx));
                const float refined = refinedIndices.at<float>(by, bx);

                for (int i = 0; i < static_cast<int>(imagePaths.size()); ++i)
                {
                    const double score = focusScores[i].at<double>(by, bx);

                    // Exclude missing or non-finite focus responses.
                    if (!std::isfinite(score))
                        continue;

                    // Normalize each block's focus curve by its maximum.
                    // This allows curve shapes to be compared independently
                    // of their absolute response magnitudes.
                    const double normalized =
                        maximum > 0.0 ? score / maximum : 0.0;
                    curvesCsv << objectName << "," << bx << "," << by
                        << "," << i << "," << score << ","
                        << normalized << "," << original << ",";
                    if (std::isfinite(refined))
                        curvesCsv << refined;
                    else
                        curvesCsv << "NaN";
                    curvesCsv << "," << confidence << "\n";
                }
                ++exportedBlocks;
            }
        }
        curvesCsv.close();
        if (curvesCsv.fail())
            std::cerr << "ERROR writing focus curves: "
            << curvesPath << std::endl;
        else
            std::cout << "Focus curves saved: " << curvesPath
            << " (" << exportedBlocks << " blocks)" << std::endl;
    }
    else
    {
        std::cerr << "ERROR opening focus curves CSV: "
            << curvesPath << std::endl;
    }


    // -------------------------------------------------
    // EXPORT NUMERICAL REFINED DEPTH INDICES
    // -------------------------------------------------

    // Save the original and refined focus indices at block resolution.
    // Unlike the focus-curve CSV, this file includes every block.
    // Rejected blocks are represented by NaN in the refined index column.
    // The numerical values are preserved for subsequent post-processing.
    const std::string refinedCsvPath =
    (Config::RESULTS_PATH / ("depth_refined_" + method + ".csv")).string();
    std::ofstream refinedCsv(refinedCsvPath);
    if (!refinedCsv.is_open())
    {
        std::cerr << "ERROR opening refined CSV: "
            << refinedCsvPath << std::endl;
    }
    else
    {
        refinedCsv << "BlockX,BlockY,OriginalIndex,RefinedIndex\n";
        for (int by = 0; by < blocksY; ++by)
        {
            for (int bx = 0; bx < blocksX; ++bx)
            {
                refinedCsv << bx << "," << by << ","
                    << static_cast<int>(depthIndices.at<uchar>(by, bx))
                    << ",";
                const float value = refinedIndices.at<float>(by, bx);
                if (std::isfinite(value))
                    refinedCsv << value;
                else
                    refinedCsv << "NaN";
                refinedCsv << "\n";
            }
        }
        refinedCsv.close();
        if (refinedCsv.fail())
            std::cerr << "ERROR writing refined CSV: "
            << refinedCsvPath << std::endl;
        else
            std::cout << "Refined CSV saved: "
            << refinedCsvPath << std::endl;
    }


    // -------------------------------------------------
    // REFINED RELATIVE DEPTH VISUALIZATION
    // -------------------------------------------------

    // Map the refined focus indices to the 8-bit intensity range.
    // Use the full focal stack range rather than the observed minimum
    // and maximum to maintain a consistent visualization scale.
    cv::Mat refinedGray = cv::Mat::zeros(blocksY, blocksX, CV_8U);
    const double refinedScale = 255.0 /
        std::max(1, static_cast<int>(imagePaths.size()) - 1);
    for (int by = 0; by < blocksY; ++by)
    {
        for (int bx = 0; bx < blocksX; ++bx)
        {
            const float value = refinedIndices.at<float>(by, bx);
            if (std::isfinite(value))
                refinedGray.at<uchar>(by, bx) =
                cv::saturate_cast<uchar>(value * refinedScale);
        }
    }

    // Apply the TURBO color map and display rejected blocks in black.
    cv::Mat refinedColor;
    cv::applyColorMap(refinedGray, refinedColor, cv::COLORMAP_TURBO);
    refinedColor.setTo(cv::Scalar(0, 0, 0), confidenceMask == 0);

    // Resize the block-level visualization to the original image size.
    // Nearest-neighbor interpolation preserves the discrete block structure
    // without introducing artificial intermediate depth values.
    cv::Mat refinedLarge;
    cv::resize(refinedColor, refinedLarge, cv::Size(width, height),
        0, 0, cv::INTER_NEAREST);

    const std::string refinedImagePath =
        (Config::RESULTS_PATH / ("depth_refined_" + method + ".png")).string();

    // Export an additional visualization with a colorbar representing
    // the complete focus-index range (0 to 25 for the preliminary stack).
    saveDepthMapWithColorbar(refinedLarge,
        "depth_refined_" + method + "_colorbar.png",
        static_cast<int>(imagePaths.size()) - 1);

    if (cv::imwrite(refinedImagePath, refinedLarge))
        std::cout << "Refined map saved: "
        << refinedImagePath << std::endl;
    else
        std::cerr << "ERROR saving refined PNG: "
        << refinedImagePath << std::endl;


    // -------------------------------------------------
    // EXPORT RAW INTEGER INDICES AND VALIDITY MASK
    // -------------------------------------------------

    // Preserve the original integer focus indices and the binary mask
    // at block resolution for subsequent spatial post-processing.
    // The mask is required to distinguish valid indices from rejected blocks.
    cv::imwrite(
        (Config::RESULTS_PATH / ("depth_indices_" + method + ".png")).string(),
        depthIndices
    );

    cv::imwrite(
        (Config::RESULTS_PATH / ("depth_mask_" + method + ".png")).string(),
        confidenceMask
    );

    // Calculate the percentage of blocks accepted by confidence filtering.
    int validBlocks = cv::countNonZero(confidenceMask);
    int totalBlocks = blocksX * blocksY;

    std::cout << "Valid blocks: "
        << validBlocks << "/" << totalBlocks
        << " ("
        << 100.0 * validBlocks / totalBlocks
        << "%)" << std::endl;


    // -------------------------------------------------
    // INTEGER RELATIVE DEPTH VISUALIZATION
    // -------------------------------------------------

    // Convert integer focus indices to the same visualization scale
    // used for the refined map.
    cv::Mat depthGray;

    double scale = 255.0 /
        std::max(1, static_cast<int>(imagePaths.size()) - 1);

    depthIndices.convertTo(depthGray, CV_8U, scale);

    // Enlarge the block-level map without smoothing the depth estimates.
    cv::Mat depthLarge;
    cv::resize(depthGray, depthLarge,
        cv::Size(width, height),
        0, 0, cv::INTER_NEAREST);

    cv::Mat depthColor;
    cv::applyColorMap(depthLarge, depthColor,
        cv::COLORMAP_TURBO);

    // Resize the validity mask using nearest-neighbor interpolation
    // to preserve its binary values.
    cv::Mat maskLarge;
    cv::resize(confidenceMask, maskLarge,
        cv::Size(width, height),
        0, 0, cv::INTER_NEAREST);

    // Display invalid blocks in black.
    depthColor.setTo(cv::Scalar(0, 0, 0), maskLarge == 0);

    // Save an additional version with a focus-index colorbar.
    // The original visualization is still saved to outputPath.
    saveDepthMapWithColorbar(depthColor,
        "depth_relative_" + method + "_colorbar.png",
        static_cast<int>(imagePaths.size()) - 1);

    if (cv::imwrite(outputPath, depthColor))
        std::cout << "Depth map saved: "
        << outputPath << std::endl;


    // -------------------------------------------------
    // CONFIDENCE MAP VISUALIZATION
    // -------------------------------------------------

    // Convert the continuous confidence values to grayscale intensities.
    // Unlike the relative depth maps, this visualization includes
    // confidence values from both accepted and rejected blocks.
    cv::Mat confidenceGray;
    confidenceValues.convertTo(confidenceGray, CV_8U, 255.0);

    cv::Mat confidenceLarge;
    cv::resize(confidenceGray, confidenceLarge,
        cv::Size(width, height),
        0, 0, cv::INTER_NEAREST);

    std::string confidencePath =
        (Config::RESULTS_PATH / ("confidence_map_" + method + ".png")).string();

    cv::imwrite(confidencePath, confidenceLarge);


    // -------------------------------------------------
    // OBJECT-LEVEL EVALUATION
    // -------------------------------------------------

    // Evaluate the integer relative depth estimates within the
    // manually defined regions of the three experimental objects.
    std::vector<ObjectROI> objects = {
        {"Tape", cv::Rect(2137, 2944, 1290, 548)},
        {"Bottle", cv::Rect(3605, 121, 927, 3161)},
        {"Mouse", cv::Rect(1823, 2540, 774, 508)}
    };

    std::string csvPath =
        (Config::RESULTS_PATH / "depth_evaluation.csv").string();

    // Append the results so that multiple focus measures can be
    // evaluated and compared in the same CSV file.
    std::ofstream csv(csvPath, std::ios::app);

    if (!csv.is_open()) {
        std::cerr << "Could not open CSV: "
            << csvPath << std::endl;
        return;
    }

    // The CSV header is expected to be initialized by the calling
    // program before running the focus-measure comparison.
    // Each object is evaluated independently, so blocks within
    // overlapping regions may contribute to more than one object.
    for (const auto& object : objects)
    {
        // Store the integer indices and confidence values of valid
        // blocks belonging to the current object.
        std::vector<int> indices;
        std::vector<double> confidences;

        int totalObjectBlocks = 0;

        for (int by = 0; by < blocksY; by++)
        {
            for (int bx = 0; bx < blocksX; bx++)
            {
                // Determine ROI membership using the block center
                // expressed in the original image pixel coordinates.
                int centerX = bx * blockSize + blockSize / 2;
                int centerY = by * blockSize + blockSize / 2;

                if (!object.roi.contains(
                    cv::Point(centerX, centerY)))
                    continue;

                // Count all blocks belonging to the ROI,
                // regardless of their validity.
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

        // Coverage: percentage of ROI blocks accepted by
        // texture and confidence filtering.
        double coverage = totalObjectBlocks > 0
            ? 100.0 * validObjectBlocks / totalObjectBlocks
            : 0.0;

        // Default values for objects with no valid depth estimates.
        int dominantIndex = -1;
        double consistency = 0.0;
        double averageConfidence = 0.0;

        if (!indices.empty())
        {
            // Determine the dominant focus index as the mode
            // of the valid integer indices within the ROI.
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

            // Consistency: percentage of valid blocks whose focus
            // indices lie within one step of the dominant index.
            // This measures agreement within the object region,
            // rather than accuracy against metric ground truth.
            int consistentBlocks = 0;

            for (int index : indices)
            {
                if (std::abs(index - dominantIndex) <= 1)
                    consistentBlocks++;
            }

            consistency =
                100.0 * consistentBlocks / indices.size();

            // Mean confidence is calculated using only valid ROI blocks.
            double sumConfidence = 0.0;

            for (double value : confidences)
                sumConfidence += value;

            averageConfidence =
                sumConfidence / confidences.size();
        }

        // Export the object-level evaluation metrics.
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
