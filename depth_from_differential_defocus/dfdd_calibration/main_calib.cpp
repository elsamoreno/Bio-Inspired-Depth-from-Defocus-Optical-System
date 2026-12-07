#include "dfdd.h"
#include "dfdd_config.h"
#include "image_utils.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace
{
    void printUsage(const char* executable)
    {
        std::cerr
            << "Usage: " << executable
            << " <calibration_root> [output_csv]\n\n"
            << "Expected layout:\n"
            << "  calibration_root/<distance_mm>/images/<focus-stack images>\n";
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

        const fs::path rootFolder = argv[1];
        const fs::path outputCsv = argc == 3
            ? fs::path(argv[2])
            : rootFolder / "dfdd_calibration_measurements.csv";

        if (!fs::exists(rootFolder) || !fs::is_directory(rootFolder))
            throw std::runtime_error("Calibration root does not exist: " + rootFolder.string());

        std::vector<std::pair<int, fs::path>> distanceFolders;

        for (const auto& entry : fs::directory_iterator(rootFolder))
        {
            if (!entry.is_directory())
                continue;

            try
            {
                const int distanceMm = std::stoi(entry.path().filename().string());
                distanceFolders.emplace_back(distanceMm, entry.path());
            }
            catch (...)
            {
                // Ignore folders whose names are not integer distances.
            }
        }

        std::sort(
            distanceFolders.begin(),
            distanceFolders.end(),
            [](const auto& lhs, const auto& rhs) { return lhs.first < rhs.first; });

        if (distanceFolders.empty())
            throw std::runtime_error("No numeric calibration-distance folders were found.");

        std::ofstream csv(outputCsv);
        if (!csv)
            throw std::runtime_error("Could not create calibration CSV: " + outputCsv.string());

        csv << std::setprecision(12);
        csv
            << "distance_mm,median_r,support_percent,"
            << "laplacian_noise_median,laplacian_noise_sigma,"
            << "differential_noise_median,differential_noise_sigma\n";

        for (const auto& [distanceMm, distanceFolder] : distanceFolders)
        {
            const fs::path imageFolder = distanceFolder / "images";
            const auto images = getSortedImages(imageFolder);

            const std::size_t requiredIndex = static_cast<std::size_t>(
                std::max(dfdd_config::kMinusIndex, dfdd_config::kPlusIndex));

            if (images.size() <= requiredIndex)
            {
                std::cerr
                    << "Skipping " << distanceMm
                    << " mm: not enough images for indices "
                    << dfdd_config::kMinusIndex << " and "
                    << dfdd_config::kPlusIndex << ".\n";
                continue;
            }

            const cv::Mat imageMinus = cv::imread(images[dfdd_config::kMinusIndex].string());
            const cv::Mat imagePlus = cv::imread(images[dfdd_config::kPlusIndex].string());

            if (imageMinus.empty() || imagePlus.empty())
            {
                std::cerr << "Skipping " << distanceMm << " mm: image loading failed.\n";
                continue;
            }

            const cv::Rect roi = createCentralROI(
                imageMinus.size(),
                dfdd_config::kCalibrationRoiWidthFraction,
                dfdd_config::kCalibrationRoiHeightFraction);

            const DfDDResult result = computeR(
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

            const double medianR = maskedMedian(
                result.r(roi),
                validityMask(roi));

            const double supportPercent = maskCoveragePercent(validityMask, roi);

            std::cout
                << distanceMm << " mm"
                << " | median r = " << medianR
                << " | support = " << supportPercent << " %\n";

            csv
                << distanceMm << ','
                << medianR << ','
                << supportPercent << ','
                << laplacianNoise.median << ','
                << laplacianNoise.sigma << ','
                << differentialNoise.median << ','
                << differentialNoise.sigma << '\n';
        }

        std::cout << "\nCalibration measurements saved to:\n" << outputCsv << '\n';
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}
