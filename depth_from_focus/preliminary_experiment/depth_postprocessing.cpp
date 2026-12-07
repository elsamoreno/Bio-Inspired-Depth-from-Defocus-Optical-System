#include "depth_postprocessing.h"
#include "depth_colorbar.h"
#include "config.h"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <queue>
#include <cmath>
#include <algorithm>
#include <map>
#include <numeric>
#include <fstream>


// Spatial post-processing of integer focus indices.
// Small regions of spatially connected blocks with similar
// focus indices are removed to improve depth-map consistency.
// The original depth indices are preserved; only the validity
// mask is modified.

void filterDepthMap(
    const std::string& indicesPath,
    const std::string& maskPath,
    const std::string& outputPath,
    int blockSize,
    int minRegionSize,
    int depthTolerance)
{
    std::filesystem::create_directories(Config::RESULTS_PATH);
    // Load the raw integer focus indices and the validity mask
    // generated during the relative depth estimation stage.
    // Both images are stored at block resolution.
    cv::Mat depthIndices =
        cv::imread(indicesPath, cv::IMREAD_GRAYSCALE);

    cv::Mat confidenceMask =
        cv::imread(maskPath, cv::IMREAD_GRAYSCALE);

    // Validate the input images and filtering parameters.
    // The depth map and validity mask must have identical dimensions.
    if (depthIndices.empty() ||
        confidenceMask.empty() ||
        depthIndices.size() != confidenceMask.size() ||
        blockSize <= 0 ||
        minRegionSize <= 0 ||
        depthTolerance < 0)
    {
        std::cerr << "Invalid post-processing inputs."
            << std::endl;
        return;
    }

    // Ensure that the validity mask is binary:
    // 255 for valid blocks and 0 for invalid blocks.
    cv::threshold(
        confidenceMask,
        confidenceMask,
        0, 255,
        cv::THRESH_BINARY
    );

    const int rows = depthIndices.rows;
    const int cols = depthIndices.cols;

    // Track blocks that have already been assigned to a region.
    cv::Mat visited =
        cv::Mat::zeros(rows, cols, CV_8U);

    // Initially reject all blocks in the output mask.
    // Only blocks belonging to sufficiently large regions
    // will be marked as valid.
    cv::Mat filteredMask =
        cv::Mat::zeros(rows, cols, CV_8U);

    // Define an 8-connected neighborhood, including horizontal,
    // vertical and diagonal neighboring blocks.
    const int dx[8] = {
        -1, 0, 1,
        -1,    1,
        -1, 0, 1
    };

    const int dy[8] = {
        -1, -1, -1,
         0,      0,
         1,  1,  1
    };

    int keptRegions = 0;
    int removedRegions = 0;


    // -------------------------------------------------
    // REGION GROWING
    // -------------------------------------------------

    // Identify spatially connected regions using breadth-first search.
    // Each region starts from a valid, previously unvisited block.
    for (int y = 0; y < rows; y++)
    {
        for (int x = 0; x < cols; x++)
        {
            // Invalid blocks cannot initiate or belong to a region.
            // Previously visited blocks are not processed again.
            if (confidenceMask.at<uchar>(y, x) == 0 ||
                visited.at<uchar>(y, x) != 0)
                continue;

            // Store the focus index of the initial block.
            // This index acts as a reference throughout region growing.
            const int seedDepth =
                depthIndices.at<uchar>(y, x);

            // The queue contains blocks waiting to be explored.
            // The region vector stores all blocks assigned to the region.
            std::queue<cv::Point> pending;
            std::vector<cv::Point> region;

            pending.push(cv::Point(x, y));
            visited.at<uchar>(y, x) = 1;

            while (!pending.empty())
            {
                cv::Point current = pending.front();
                pending.pop();

                region.push_back(current);

                int currentDepth =
                    depthIndices.at<uchar>(
                        current.y, current.x);

                // Examine all eight neighbors of the current block.
                for (int k = 0; k < 8; k++)
                {
                    int nx = current.x + dx[k];
                    int ny = current.y + dy[k];

                    // Exclude neighbors outside the block grid.
                    if (nx < 0 || nx >= cols ||
                        ny < 0 || ny >= rows)
                        continue;

                    // Only valid and unvisited neighbors are considered.
                    if (visited.at<uchar>(ny, nx) != 0 ||
                        confidenceMask.at<uchar>(ny, nx) == 0)
                        continue;

                    int neighborDepth =
                        depthIndices.at<uchar>(ny, nx);

                    // Require local agreement between the neighbor
                    // and the current block.
                    bool closeToCurrent =
                        std::abs(neighborDepth -
                            currentDepth) <= depthTolerance;

                    // Also require agreement with the original seed.
                    // This prevents gradual depth drift from connecting
                    // blocks with substantially different focus indices.
                    bool closeToSeed =
                        std::abs(neighborDepth -
                            seedDepth) <= depthTolerance;

                    // Accept the neighbor only if both depth
                    // similarity conditions are satisfied.
                    // Mark it as visited when added to the queue
                    // to avoid inserting the same block multiple times.
                    if (closeToCurrent && closeToSeed)
                    {
                        visited.at<uchar>(ny, nx) = 1;
                        pending.push(cv::Point(nx, ny));
                    }
                }
            }

            // Retain the region only if it contains at least
            // the specified minimum number of blocks.
            // Smaller regions remain invalid in the filtered mask.
            if (static_cast<int>(region.size()) >=
                minRegionSize)
            {
                keptRegions++;

                for (const auto& point : region)
                    filteredMask.at<uchar>(
                        point.y, point.x) = 255;
            }
            else
            {
                removedRegions++;
            }
        }
    }


    // -------------------------------------------------
    // FILTERED RELATIVE DEPTH VISUALIZATION
    // -------------------------------------------------

    // Map integer focus indices from the preliminary stack
    // range (0 to 25) to the 8-bit intensity range (0 to 255).
    // The fixed scale allows comparison with the unfiltered map.
    cv::Mat depthGray;

    depthIndices.convertTo(
        depthGray,
        CV_8U,
        255.0 / 25.0
    );

    // Apply the same color map used during relative depth estimation.
    cv::Mat depthColor;

    cv::applyColorMap(
        depthGray,
        depthColor,
        cv::COLORMAP_TURBO
    );

    // Display all rejected blocks in black, including blocks
    // rejected during the initial confidence filtering stage.
    depthColor.setTo(
        cv::Scalar(0, 0, 0),
        filteredMask == 0
    );

    // Expand the block-level visualization to the pixel dimensions
    // covered by the processed block grid.
    // Nearest-neighbor interpolation preserves the block structure
    // without introducing artificial intermediate depth values.
    cv::Mat output;

    cv::resize(
        depthColor,
        output,
        cv::Size(
            cols * blockSize,
            rows * blockSize
        ),
        0, 0,
        cv::INTER_NEAREST
    );

    if (!cv::imwrite(outputPath, output))
    {
        std::cerr << "Could not save filtered depth map."
            << std::endl;
    }

    // Export an additional visualization with a colorbar
    // representing the original focus-index range.
    saveDepthMapWithColorbar(
        output,
        "depth_filtered_tenengrad_colorbar.png",
        25
    );

    // Save the filtered validity mask at block resolution.
    // The original integer focus indices remain unchanged.
    std::string filteredMaskPath =
        (Config::RESULTS_PATH / "depth_mask_filtered_tenengrad.png").string();

    if (!cv::imwrite(filteredMaskPath, filteredMask))
    {
        std::cerr << "Could not save filtered mask." << std::endl;
    }

    // Count the valid blocks before and after spatial filtering.
    int before = cv::countNonZero(confidenceMask);
    int after = cv::countNonZero(filteredMask);


    // -------------------------------------------------
    // OBJECT-LEVEL EVALUATION
    // -------------------------------------------------

    // Compare object coverage and depth consistency before
    // and after applying the spatial filtering stage.
    struct ObjectROI
    {
        std::string name;
        cv::Rect roi;
    };

    // Fixed regions of interest for the preliminary scene.
    // The same regions are used in the relative depth evaluation
    // to ensure a consistent comparison.
    std::vector<ObjectROI> objects = {
        {"Tape", cv::Rect(2137, 2944, 1290, 548)},
        {"Bottle", cv::Rect(3605, 121, 927, 3161)},
        {"Mouse", cv::Rect(1823, 2540, 774, 508)}
    };

    // Reuse the same evaluation procedure for both validity masks.
    // Only the mask changes between the two evaluation stages;
    // the underlying integer focus indices remain identical.
    auto evaluate = [&](const cv::Mat& mask,
        const std::string& stage,
        std::ofstream& csv)
        {
            for (const auto& object : objects)
            {
                std::vector<int> indices;
                int totalBlocks = 0;

                for (int y = 0; y < rows; y++)
                {
                    for (int x = 0; x < cols; x++)
                    {
                        // Determine ROI membership using the center
                        // of each block in image pixel coordinates.
                        cv::Point center(
                            x * blockSize + blockSize / 2,
                            y * blockSize + blockSize / 2
                        );

                        if (!object.roi.contains(center))
                            continue;

                        // Count all blocks belonging to the ROI,
                        // including invalid blocks.
                        totalBlocks++;

                        if (mask.at<uchar>(y, x) == 0)
                            continue;

                        // Collect only the integer focus indices
                        // accepted by the current validity mask.
                        indices.push_back(
                            static_cast<int>(
                                depthIndices.at<uchar>(y, x))
                        );
                    }
                }

                int validBlocks = static_cast<int>(indices.size());

                // Coverage: percentage of ROI blocks that remain valid.
                double coverage = totalBlocks > 0
                    ? 100.0 * validBlocks / totalBlocks
                    : 0.0;

                // Default values for regions without valid estimates.
                int dominantIndex = -1;
                double consistency = 0.0;

                if (!indices.empty())
                {
                    // Build a histogram of the valid integer focus indices.
                    std::map<int, int> histogram;

                    for (int index : indices)
                        histogram[index]++;

                    int maxCount = 0;

                    // Determine the dominant index as the most frequent
                    // focus index within the current object region.
                    // In case of a tie, the smaller index is retained.
                    for (const auto& entry : histogram)
                    {
                        if (entry.second > maxCount)
                        {
                            maxCount = entry.second;
                            dominantIndex = entry.first;
                        }
                    }

                    // Count valid blocks whose focus indices lie
                    // within one step of the dominant index.
                    int consistentBlocks = 0;

                    for (int index : indices)
                    {
                        if (std::abs(index - dominantIndex) <= 1)
                            consistentBlocks++;
                    }

                    // Consistency measures agreement among valid blocks,
                    // rather than accuracy against metric ground truth.
                    // Its denominator excludes rejected blocks.
                    consistency =
                        100.0 * consistentBlocks / validBlocks;
                }

                // Export the evaluation metrics for the current
                // object and filtering stage.
                csv << stage << ","
                    << object.name << ","
                    << dominantIndex << ","
                    << coverage << ","
                    << consistency << ","
                    << validBlocks << ","
                    << totalBlocks << "\n";

                std::cout << stage << " | " << object.name
                    << " | Dominant index: " << dominantIndex
                    << " | Coverage: " << coverage << "%"
                    << " | Consistency: " << consistency << "%"
                    << std::endl;
            }
        };

    // Save both evaluation stages in the same CSV file
    // to facilitate direct comparison of the results.
    std::string csvPath =
        (Config::RESULTS_PATH / "postprocessing_evaluation.csv").string();

    std::ofstream csv(csvPath);

    if (csv.is_open())
    {
        csv << "Stage,Object,DominantIndex,CoveragePercent,"
            "ConsistencyPercent,ValidBlocks,TotalBlocks\n";

        evaluate(confidenceMask, "Before", csv);
        evaluate(filteredMask, "After", csv);

        csv.close();

        std::cout << "Evaluation saved: "
            << csvPath << std::endl;
    }
    else
    {
        std::cerr << "Could not save evaluation CSV."
            << std::endl;
    }


    // -------------------------------------------------
    // POST-PROCESSING SUMMARY
    // -------------------------------------------------

    // Report the filtering parameters and the number of
    // retained and rejected blocks and regions.
    std::cout << "\nPost-processing results:\n"
        << "Depth tolerance: "
        << depthTolerance << "\n"
        << "Minimum region size: "
        << minRegionSize << "\n"
        << "Valid blocks before: "
        << before << "\n"
        << "Valid blocks after: "
        << after << "\n"
        << "Removed blocks: "
        << before - after << "\n"
        << "Kept regions: "
        << keptRegions << "\n"
        << "Removed regions: "
        << removedRegions << std::endl;
}
