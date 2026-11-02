
#include "depth_postprocessing.h"

#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <queue>
#include <cmath>
#include <algorithm>
#include <map>
#include <numeric>
#include <fstream>

void filterDepthMap(
    const std::string& indicesPath,
    const std::string& maskPath,
    const std::string& outputPath,
    int blockSize,
    int minRegionSize,
    int depthTolerance)
{
    cv::Mat depthIndices =
        cv::imread(indicesPath, cv::IMREAD_GRAYSCALE);

    cv::Mat confidenceMask =
        cv::imread(maskPath, cv::IMREAD_GRAYSCALE);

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

    cv::threshold(
        confidenceMask,
        confidenceMask,
        0, 255,
        cv::THRESH_BINARY
    );

    const int rows = depthIndices.rows;
    const int cols = depthIndices.cols;

    cv::Mat visited =
        cv::Mat::zeros(rows, cols, CV_8U);

    cv::Mat filteredMask =
        cv::Mat::zeros(rows, cols, CV_8U);

    // 8-connected neighborhood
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

    // Region growing using breadth-first search
    for (int y = 0; y < rows; y++)
    {
        for (int x = 0; x < cols; x++)
        {
            if (confidenceMask.at<uchar>(y, x) == 0 ||
                visited.at<uchar>(y, x) != 0)
                continue;

            const int seedDepth =
                depthIndices.at<uchar>(y, x);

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

                for (int k = 0; k < 8; k++)
                {
                    int nx = current.x + dx[k];
                    int ny = current.y + dy[k];

                    if (nx < 0 || nx >= cols ||
                        ny < 0 || ny >= rows)
                        continue;

                    if (visited.at<uchar>(ny, nx) != 0 ||
                        confidenceMask.at<uchar>(ny, nx) == 0)
                        continue;

                    int neighborDepth =
                        depthIndices.at<uchar>(ny, nx);

                    // Neighbor must be close to the current
                    // block AND to the region's seed depth.
                    bool closeToCurrent =
                        std::abs(neighborDepth -
                            currentDepth) <= depthTolerance;

                    bool closeToSeed =
                        std::abs(neighborDepth -
                            seedDepth) <= depthTolerance;

                    if (closeToCurrent && closeToSeed)
                    {
                        visited.at<uchar>(ny, nx) = 1;
                        pending.push(cv::Point(nx, ny));
                    }
                }
            }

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

    // Convert focus indices to colors
    cv::Mat depthGray;

    depthIndices.convertTo(
        depthGray,
        CV_8U,
        255.0 / 25.0
    );

    cv::Mat depthColor;

    cv::applyColorMap(
        depthGray,
        depthColor,
        cv::COLORMAP_TURBO
    );

    depthColor.setTo(
        cv::Scalar(0, 0, 0),
        filteredMask == 0
    );

    // Resize to original resolution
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

    int before = cv::countNonZero(confidenceMask);
    int after = cv::countNonZero(filteredMask);


    // Evaluate depth consistency before and after filtering
    struct ObjectROI
    {
        std::string name;
        cv::Rect roi;
    };

    std::vector<ObjectROI> objects = {
        {"Tape", cv::Rect(2137, 2944, 1290, 548)},
        {"Bottle", cv::Rect(3605, 121, 927, 3161)},
        {"Mouse", cv::Rect(1823, 2540, 774, 508)}
    };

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
                        cv::Point center(
                            x * blockSize + blockSize / 2,
                            y * blockSize + blockSize / 2
                        );

                        if (!object.roi.contains(center))
                            continue;

                        totalBlocks++;

                        if (mask.at<uchar>(y, x) == 0)
                            continue;

                        indices.push_back(
                            static_cast<int>(
                                depthIndices.at<uchar>(y, x))
                        );
                    }
                }

                int validBlocks = static_cast<int>(indices.size());

                double coverage = totalBlocks > 0
                    ? 100.0 * validBlocks / totalBlocks
                    : 0.0;

                int dominantIndex = -1;
                double consistency = 0.0;

                if (!indices.empty())
                {
                    std::map<int, int> histogram;

                    for (int index : indices)
                        histogram[index]++;

                    int maxCount = 0;

                    for (const auto& entry : histogram)
                    {
                        if (entry.second > maxCount)
                        {
                            maxCount = entry.second;
                            dominantIndex = entry.first;
                        }
                    }

                    int consistentBlocks = 0;

                    for (int index : indices)
                    {
                        if (std::abs(index - dominantIndex) <= 1)
                            consistentBlocks++;
                    }

                    consistency =
                        100.0 * consistentBlocks / validBlocks;
                }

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

    std::string csvPath =
        "C:/Users/isabe/Pictures/postprocessing_evaluation.csv";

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
