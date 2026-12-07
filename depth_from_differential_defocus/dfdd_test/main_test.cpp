#include "dfdd.h"
#include "dfdd_config.h"
#include "image_utils.h"
#include "visualization.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace fs = std::filesystem;

namespace
{
    void printUsage(const char* executable)
    {
        std::cerr
            << "Usage: " << executable
            << " <image_folder> [output_folder]\n";
    }
}

int main(int argc, char* argv[])
{
    try
    {
        if (argc < 2 || argc > 3)
        {
            printUsage(argv[0]);
            return 1;
        }

        const fs::path imageFolder = argv[1];
        const fs::path outputFolder = argc == 3
            ? fs::path(argv[2])
            : imageFolder / "dfdd_output";

        const auto images = getSortedImages(imageFolder);
        const std::size_t requiredIndex = static_cast<std::size_t>(
            std::max(dfdd_config::kMinusIndex, dfdd_config::kPlusIndex));

        if (images.size() <= requiredIndex)
            throw std::runtime_error("Not enough images for the configured DfDD pair.");

        const cv::Mat imageMinus = cv::imread(images[dfdd_config::kMinusIndex].string());
        const cv::Mat imagePlus = cv::imread(images[dfdd_config::kPlusIndex].string());

        if (imageMinus.empty() || imagePlus.empty())
            throw std::runtime_error("Could not load the configured DfDD image pair.");

        fs::create_directories(outputFolder);

        std::cout
            << "Image -: " << images[dfdd_config::kMinusIndex].filename() << '\n'
            << "Image +: " << images[dfdd_config::kPlusIndex].filename() << '\n';

        // The selected ROI is used for robust noise estimation and for reporting
        // the representative object-level r value and coverage.
        const cv::Rect roi = selectAnalysisROI(imagePlus, "Select analysis ROI");

        DfDDResult result = computeR(
            imagePlus,
            imageMinus,
            dfdd_config::kGaussianKernelSize,
            dfdd_config::kNumericalLaplacianThreshold);

        const cv::Mat flatMask = createFlatPixelMask(
            result.meanImage,
            roi,
            dfdd_config::kFlatFraction);

        const NoiseStats laplacianNoise = computeNoiseStatsFromMask(
            result.filteredLaplacian,
            flatMask,
            roi,
            dfdd_config::kKSigma);

        const NoiseStats differentialNoise = computeNoiseStatsFromMask(
            result.filteredDeltaI,
            flatMask,
            roi,
            dfdd_config::kKSigma);

        const cv::Mat validityMask = createValidityMask(
            result,
            laplacianNoise,
            differentialNoise);

        const CalibrationModel model{
            dfdd_config::kCalibrationA,
            dfdd_config::kCalibrationB,
            dfdd_config::kMinDepthMm,
            dfdd_config::kMaxDepthMm};

        const cv::Mat depthMap = createDepthMap(result.r, validityMask, model);
        const cv::Mat depthPlot = createDepthMapPlot(
            depthMap,
            model.minDepth,
            model.maxDepth);

        const double medianR = maskedMedian(
            result.r(roi),
            validityMask(roi));

        const double supportPercent = maskCoveragePercent(validityMask, roi);
        const double estimatedDepthMm = estimateDepth(medianR, model);

        cv::Mat roiPreview = imagePlus.clone();
        cv::rectangle(roiPreview, roi, cv::Scalar(0, 255, 0), 8);

        cv::imwrite((outputFolder / "selected_roi.jpg").string(), roiPreview);
        cv::imwrite((outputFolder / "validity_mask.png").string(), validityMask);
        cv::imwrite((outputFolder / "depth_map.png").string(), depthPlot);

        std::ofstream resultFile(outputFolder / "test_result.csv");
        if (!resultFile)
            throw std::runtime_error("Could not create test_result.csv.");

        resultFile << std::setprecision(12);
        resultFile
            << "median_r,support_percent,estimated_depth_mm,"
            << "roi_x,roi_y,roi_width,roi_height\n"
            << medianR << ','
            << supportPercent << ','
            << estimatedDepthMm << ','
            << roi.x << ','
            << roi.y << ','
            << roi.width << ','
            << roi.height << '\n';

        std::cout
            << std::setprecision(8)
            << "\nDfDD test result\n"
            << "Median r        : " << medianR << '\n'
            << "Valid coverage  : " << supportPercent << " %\n"
            << "Estimated depth : " << estimatedDepthMm << " mm\n"
            << "Output folder   : " << outputFolder << '\n';

        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}
