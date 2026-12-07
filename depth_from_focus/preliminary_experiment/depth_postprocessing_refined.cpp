#include "depth_postprocessing_refined.h"
#include "config.h"
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <queue>
#include <sstream>
#include <string>
#include <vector>

// Internal data structures and helper functions used only in this file.
namespace {

    // Rectangular object region defined in image pixel coordinates.
    struct ObjectROI {
        std::string name;
        cv::Rect roi;
    };


    // -------------------------------------------------
    // LOAD REFINED FOCUS INDICES
    // -------------------------------------------------

    // Read the numerical results exported by generateDepthMap().
    // Expected CSV columns:
    // BlockX,BlockY,OriginalIndex,RefinedIndex
    //
    // The CSV preserves fractional focus indices that would otherwise
    // lose precision if recovered from an 8-bit visualization.
    bool readRefinedIndices(const std::string& path, cv::Mat& indices,
        const cv::Size& expectedSize) {

        std::ifstream file(path);
        if (!file.is_open()) {
            std::cerr << "Cannot open refined indices CSV: " << path << '\n';
            return false;
        }

        // Initialize the block-level matrix with NaN values.
        // NaN represents an unavailable or invalid depth estimate.
        indices = cv::Mat(expectedSize, CV_32F,
            cv::Scalar(std::numeric_limits<float>::quiet_NaN()));

        // Check that the CSV contains the expected header identifier.
        std::string line;
        if (!std::getline(file, line) ||
            line.find("BlockX") == std::string::npos) {
            std::cerr << "Unexpected refined CSV header.\n";
            return false;
        }

        // Read the block coordinates and refined focus index from each row.
        int loaded = 0;
        while (std::getline(file, line)) {
            if (line.empty()) continue;
            std::stringstream ss(line);
            std::string xText, yText, originalText, refinedText;

            if (!std::getline(ss, xText, ',') ||
                !std::getline(ss, yText, ',') ||
                !std::getline(ss, originalText, ',') ||
                !std::getline(ss, refinedText, ',')) {
                std::cerr << "Malformed CSV row: " << line << '\n';
                return false;
            }

            try {
                // Convert the coordinates and refined index to numerical values.
                // The original integer index is read but is not used
                // during refined spatial filtering.
                size_t px = 0, py = 0, pv = 0;
                int x = std::stoi(xText, &px);
                int y = std::stoi(yText, &py);
                float value = std::stof(refinedText, &pv);

                // Check that the numerical fields were fully parsed
                // and that the block coordinates lie within the grid.
                if (px != xText.size() || py != yText.size() ||
                    pv != refinedText.size() || x < 0 || y < 0 ||
                    x >= expectedSize.width || y >= expectedSize.height) {
                    std::cerr << "Invalid CSV coordinate/value: " << line << '\n';
                    return false;
                }

                // Reconstruct the refined depth map at block resolution.
                indices.at<float>(y, x) = value;
                ++loaded;
            }
            catch (const std::exception&) {
                std::cerr << "Invalid refined CSV row: " << line << '\n';
                return false;
            }
        }

        // Check that the number of loaded rows matches the number
        // of blocks expected from the validity mask.
        if (loaded != expectedSize.area()) {
            std::cerr << "Refined CSV has " << loaded << " rows; expected "
                << expectedSize.area() << ".\n";
            return false;
        }
        return true;
    }


    // -------------------------------------------------
    // OBJECT-LEVEL EVALUATION
    // -------------------------------------------------

    // Evaluate the refined focus indices within the predefined object ROIs.
    // The same function is used before and after spatial filtering,
    // allowing a direct comparison using different validity masks.
    void evaluate(const cv::Mat& indices, const cv::Mat& mask,
        const std::string& stage, int blockSize, std::ofstream& csv) {

        // Fixed object regions used throughout the preliminary experiment.
        const std::vector<ObjectROI> objects = {
            {"Tape", cv::Rect(2137, 2944, 1290, 548)},
            {"Bottle", cv::Rect(3605, 121, 927, 3161)},
            {"Mouse", cv::Rect(1823, 2540, 774, 508)}
        };

        for (const auto& object : objects) {

            // Collect the valid refined indices belonging to the current ROI.
            std::vector<double> values;
            int total = 0;

            for (int y = 0; y < indices.rows; ++y) {
                for (int x = 0; x < indices.cols; ++x) {

                    // Determine ROI membership using the block center
                    // expressed in the original image pixel coordinates.
                    cv::Point center(x * blockSize + blockSize / 2,
                        y * blockSize + blockSize / 2);

                    if (!object.roi.contains(center)) continue;

                    // Count all ROI blocks, including invalid blocks.
                    ++total;

                    // Include only finite depth estimates accepted
                    // by the current validity mask.
                    float v = indices.at<float>(y, x);
                    if (mask.at<uchar>(y, x) && std::isfinite(v))
                        values.push_back(v);
                }
            }

            // Coverage: percentage of ROI blocks with valid estimates.
            const int valid = static_cast<int>(values.size());
            const double coverage = total ? 100.0 * valid / total : 0.0;

            // Default values for objects without valid depth estimates.
            double median = std::numeric_limits<double>::quiet_NaN();
            double consistency = 0.0;
            double stddev = std::numeric_limits<double>::quiet_NaN();

            if (!values.empty()) {

                // Use the median instead of the mode because refined
                // focus indices are floating-point values.
                // The median provides a robust representative index.
                std::sort(values.begin(), values.end());
                median = values[valid / 2];

                // For an even number of samples, average the two
                // central values of the sorted sequence.
                if (valid % 2 == 0)
                    median = 0.5 * (values[valid / 2 - 1] + values[valid / 2]);

                // Count estimates within one focus-index step of the median.
                // Also accumulate the values to calculate their mean.
                int close = 0;
                double mean = 0.0;
                for (double v : values) {
                    if (std::abs(v - median) <= 1.0) ++close;
                    mean += v;
                }
                mean /= valid;

                // Calculate the population standard deviation of the
                // valid refined indices as a measure of their dispersion.
                double variance = 0.0;
                for (double v : values) variance += (v - mean) * (v - mean);
                stddev = std::sqrt(variance / valid);

                // Consistency measures agreement among valid ROI blocks.
                // It does not represent accuracy against metric ground truth.
                consistency = 100.0 * close / valid;
            }

            // Export the object-level evaluation metrics.
            csv << stage << ',' << object.name << ',' << median << ','
                << coverage << ',' << consistency << ',' << stddev << ','
                << valid << ',' << total << '\n';

            std::cout << "Refined " << stage << " | " << object.name
                << " | Median index: " << median
                << " | Coverage: " << coverage << "%"
                << " | Consistency (+/-1 from median): " << consistency << "%"
                << " | StdDev: " << stddev << '\n';
        }
    }
} // namespace


// -------------------------------------------------
// SPATIAL FILTERING OF REFINED DEPTH INDICES
// -------------------------------------------------

// Apply the same region-growing principle used for integer focus indices,
// but operate directly on the fractional indices obtained through
// sub-index interpolation.
//
// The filtering stage changes only the validity mask.
// The numerical depth estimates themselves are not modified.

void filterRefinedDepthMap(const std::string& refinedCsvPath,
    const std::string& maskPath,
    const std::string& outputPath,
    int blockSize, int minRegionSize,
    double depthTolerance) {

    std::filesystem::create_directories(Config::RESULTS_PATH);

    // Load the validity mask produced by texture and confidence filtering.
    cv::Mat confidenceMask = cv::imread(maskPath, cv::IMREAD_GRAYSCALE);

    // Validate the input mask and filtering parameters.
    // The depth tolerance is a finite, non-negative floating-point value.
    if (confidenceMask.empty() || blockSize <= 0 ||
        minRegionSize <= 0 || !std::isfinite(depthTolerance) ||
        depthTolerance < 0.0) {
        std::cerr << "Invalid refined post-processing inputs.\n";
        return;
    }

    // Ensure that the validity mask contains only binary values.
    cv::threshold(confidenceMask, confidenceMask, 0, 255, cv::THRESH_BINARY);

    // Load the refined indices using the mask dimensions
    // as the expected block-grid size.
    cv::Mat indices;
    if (!readRefinedIndices(refinedCsvPath, indices, confidenceMask.size()))
        return;

    const int rows = indices.rows, cols = indices.cols;

    // Track blocks that have already been assigned to a region.
    cv::Mat visited = cv::Mat::zeros(rows, cols, CV_8U);

    // Initially reject all blocks in the output mask.
    // Only blocks belonging to sufficiently large regions are retained.
    cv::Mat filteredMask = cv::Mat::zeros(rows, cols, CV_8U);

    // Define an 8-connected neighborhood, including diagonal neighbors.
    const int dx[8] = { -1, 0, 1, -1, 1, -1, 0, 1 };
    const int dy[8] = { -1, -1, -1, 0, 0, 1, 1, 1 };

    int keptRegions = 0, removedRegions = 0;


    // -------------------------------------------------
    // REGION GROWING
    // -------------------------------------------------

    // Explore the block grid and initiate a region from each
    // valid, finite and previously unvisited focus estimate.
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {

            if (!confidenceMask.at<uchar>(y, x) ||
                visited.at<uchar>(y, x) ||
                !std::isfinite(indices.at<float>(y, x))) continue;

            // Retain the initial focus index as a fixed reference
            // throughout the growth of the region.
            const double seedDepth = indices.at<float>(y, x);

            // Use a queue to perform breadth-first search.
            // The region vector stores all accepted blocks.
            std::queue<cv::Point> pending;
            std::vector<cv::Point> region;

            pending.push(cv::Point(x, y));
            visited.at<uchar>(y, x) = 1;

            while (!pending.empty()) {
                cv::Point current = pending.front();
                pending.pop();
                region.push_back(current);

                double currentDepth = indices.at<float>(current.y, current.x);

                // Examine the eight spatial neighbors of the current block.
                for (int k = 0; k < 8; ++k) {
                    int nx = current.x + dx[k], ny = current.y + dy[k];

                    // Exclude neighbors outside the grid, previously
                    // visited blocks and blocks rejected by confidence filtering.
                    if (nx < 0 || nx >= cols || ny < 0 || ny >= rows ||
                        visited.at<uchar>(ny, nx) ||
                        !confidenceMask.at<uchar>(ny, nx)) continue;

                    // Exclude missing or non-finite refined depth estimates.
                    double neighborDepth = indices.at<float>(ny, nx);
                    if (!std::isfinite(neighborDepth)) continue;

                    // Require similarity to both the current block
                    // and the original seed block.
                    // The seed constraint prevents gradual depth drift
                    // during region growing.
                    //
                    // Unlike integer filtering, the differences are
                    // evaluated directly using fractional focus indices.
                    if (std::abs(neighborDepth - currentDepth) <= depthTolerance &&
                        std::abs(neighborDepth - seedDepth) <= depthTolerance) {

                        // Mark the neighbor as visited when it is added
                        // to the queue to prevent duplicate exploration.
                        visited.at<uchar>(ny, nx) = 1;
                        pending.push(cv::Point(nx, ny));
                    }
                }
            }

            // Retain only regions containing at least minRegionSize blocks.
            // Smaller regions remain invalid in the output mask.
            if (static_cast<int>(region.size()) >= minRegionSize) {
                ++keptRegions;
                for (const auto& p : region)
                    filteredMask.at<uchar>(p.y, p.x) = 255;
            }
            else {
                ++removedRegions;
            }
        }
    }


    // -------------------------------------------------
    // FILTERED REFINED DEPTH VISUALIZATION
    // -------------------------------------------------

    // Convert refined focus indices to 8-bit intensities for visualization.
    // The fixed range of 0 to 25 corresponds to the 26-image
    // focal stack used in the preliminary experiment.
    //
    // This conversion is used only for visualization and does not
    // modify the original floating-point depth estimates.
    cv::Mat gray = cv::Mat::zeros(rows, cols, CV_8U);
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < cols; ++x) {
            float value = indices.at<float>(y, x);
            if (std::isfinite(value))
                gray.at<uchar>(y, x) = cv::saturate_cast<uchar>(value * 255.0 / 25.0);
        }

    // Apply the same TURBO color scale used for the integer depth map.
    // Rejected blocks are displayed in black.
    cv::Mat color;
    cv::applyColorMap(gray, color, cv::COLORMAP_TURBO);
    color.setTo(cv::Scalar(0, 0, 0), filteredMask == 0);

    // Expand the visualization to the pixel dimensions covered
    // by the block grid using nearest-neighbor interpolation.
    // This preserves the block structure without spatial smoothing.
    cv::Mat large;
    cv::resize(color, large, cv::Size(cols * blockSize, rows * blockSize),
        0, 0, cv::INTER_NEAREST);

    if (!cv::imwrite(outputPath, large))
        std::cerr << "Could not save refined filtered PNG: " << outputPath << '\n';
    else
        std::cout << "Refined filtered map saved: " << outputPath << '\n';


    // -------------------------------------------------
    // EXPORT FILTERED VALIDITY MASK
    // -------------------------------------------------

    // Save the filtered mask separately at block resolution.
    // Together with the original refined CSV, this mask identifies
    // the depth estimates retained after spatial filtering.
    const std::string outputFolder = Config::RESULTS_PATH.string() + "/";
    const std::string filteredMaskPath = outputFolder + "depth_mask_filtered_refined_tenengrad.png";

    if (!cv::imwrite(filteredMaskPath, filteredMask))
        std::cerr << "Could not save refined filtered mask: " << filteredMaskPath << '\n';
    else
        std::cout << "Refined filtered mask saved: " << filteredMaskPath << '\n';


    // -------------------------------------------------
    // BEFORE-AND-AFTER EVALUATION
    // -------------------------------------------------

    // Evaluate the same refined depth estimates using the original
    // confidence mask and the spatially filtered mask.
    // This isolates the effect of spatial filtering on coverage,
    // representative focus index, consistency and dispersion.
    const std::string evaluationPath = outputFolder + "postprocessing_refined_evaluation.csv";
    std::ofstream csv(evaluationPath);

    if (csv.is_open()) {
        csv << "Stage,Object,MedianIndex,CoveragePercent,ConsistencyWithin1OfMedianPercent,StdDevIndex,ValidBlocks,TotalBlocks\n";
        evaluate(indices, confidenceMask, "Before", blockSize, csv);
        evaluate(indices, filteredMask, "After", blockSize, csv);
        std::cout << "Refined evaluation saved: " << evaluationPath << '\n';
    }
    else {
        std::cerr << "Could not save refined evaluation CSV: " << evaluationPath << '\n';
    }


    // -------------------------------------------------
    // POST-PROCESSING SUMMARY
    // -------------------------------------------------

    // Report the number of valid blocks before and after filtering,
    // together with the number of retained and removed regions.
    const int before = cv::countNonZero(confidenceMask);
    const int after = cv::countNonZero(filteredMask);

    std::cout << "\nRefined post-processing results:\n"
        << "Depth tolerance: " << depthTolerance << '\n'
        << "Minimum region size: " << minRegionSize << '\n'
        << "Valid blocks before: " << before << '\n'
        << "Valid blocks after: " << after << '\n'
        << "Removed blocks: " << before - after << '\n'
        << "Kept regions: " << keptRegions << '\n'
        << "Removed regions: " << removedRegions << '\n';
}
