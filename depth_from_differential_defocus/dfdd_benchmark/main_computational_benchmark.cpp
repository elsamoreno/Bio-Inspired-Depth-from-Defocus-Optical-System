#include "dfdd.h"
#include "dfdd_config.h"
#include "image_utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

namespace fs = std::filesystem;

namespace
{
    using Clock = std::chrono::steady_clock;

    struct BenchmarkRun
    {
        double loadingMs = 0.0;
        double computeRMs = 0.0;
        double flatMaskMs = 0.0;
        double noiseStatsMs = 0.0;
        double validityMaskMs = 0.0;
        double metricConversionMs = 0.0;
        double roiEvaluationMs = 0.0;
        double algorithmMs = 0.0;
        double totalMs = 0.0;
        double throughputMPs = 0.0;
        double supportPercent = 0.0;
        double medianR = std::numeric_limits<double>::quiet_NaN();
        double estimatedDepthMm = std::numeric_limits<double>::quiet_NaN();
    };

    double elapsedMs(const Clock::time_point& start, const Clock::time_point& end)
    {
        return std::chrono::duration<double, std::milli>(end - start).count();
    }

    template <typename Getter>
    double meanOf(const std::vector<BenchmarkRun>& runs, Getter getter)
    {
        if (runs.empty())
            return 0.0;

        double sum = 0.0;
        for (const auto& run : runs)
            sum += getter(run);

        return sum / static_cast<double>(runs.size());
    }

    template <typename Getter>
    double sampleSdOf(const std::vector<BenchmarkRun>& runs, Getter getter)
    {
        if (runs.size() < 2)
            return 0.0;

        const double mean = meanOf(runs, getter);
        double sumSquared = 0.0;

        for (const auto& run : runs)
        {
            const double difference = getter(run) - mean;
            sumSquared += difference * difference;
        }

        return std::sqrt(sumSquared / static_cast<double>(runs.size() - 1));
    }

    template <typename Getter>
    double medianOf(const std::vector<BenchmarkRun>& runs, Getter getter)
    {
        if (runs.empty())
            return 0.0;

        std::vector<double> values;
        values.reserve(runs.size());

        for (const auto& run : runs)
            values.push_back(getter(run));

        std::sort(values.begin(), values.end());

        const std::size_t n = values.size();
        if (n % 2 == 1)
            return values[n / 2];

        return 0.5 * (values[n / 2 - 1] + values[n / 2]);
    }

    double peakWorkingSetMiB()
    {
#ifdef _WIN32
        PROCESS_MEMORY_COUNTERS_EX counters{};
        if (GetProcessMemoryInfo(
                GetCurrentProcess(),
                reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
                sizeof(counters)))
        {
            return static_cast<double>(counters.PeakWorkingSetSize)
                / (1024.0 * 1024.0);
        }
        return -1.0;
#elif defined(__linux__) || defined(__APPLE__)
        rusage usage{};
        if (getrusage(RUSAGE_SELF, &usage) != 0)
            return -1.0;

#ifdef __APPLE__
        return static_cast<double>(usage.ru_maxrss) / (1024.0 * 1024.0);
#else
        return static_cast<double>(usage.ru_maxrss) / 1024.0;
#endif
#else
        return -1.0;
#endif
    }

    void printUsage(const char* executable)
    {
        std::cerr
            << "Usage: " << executable
            << " <image_folder> [output_csv]\n";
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
        const fs::path outputCsv = argc == 3
            ? fs::path(argv[2])
            : imageFolder.parent_path() / "dfdd_benchmark.csv";

        constexpr int warmupRuns = 2;
        constexpr int measuredRunCount = 5;
        constexpr int totalRuns = warmupRuns + measuredRunCount;

        const auto images = getSortedImages(imageFolder);
        const std::size_t requiredIndex = static_cast<std::size_t>(
            std::max(dfdd_config::kMinusIndex, dfdd_config::kPlusIndex));

        if (images.size() <= requiredIndex)
            throw std::runtime_error("Not enough images for the configured DfDD pair.");

        const fs::path minusPath = images[dfdd_config::kMinusIndex];
        const fs::path plusPath = images[dfdd_config::kPlusIndex];

        const CalibrationModel model{
            dfdd_config::kCalibrationA,
            dfdd_config::kCalibrationB,
            dfdd_config::kMinDepthMm,
            dfdd_config::kMaxDepthMm};

        std::vector<BenchmarkRun> measuredRuns;
        measuredRuns.reserve(measuredRunCount);

        for (int runIndex = 0; runIndex < totalRuns; ++runIndex)
        {
            BenchmarkRun run;
            const auto totalStart = Clock::now();

            auto t0 = Clock::now();
            const cv::Mat imageMinus = cv::imread(minusPath.string());
            const cv::Mat imagePlus = cv::imread(plusPath.string());
            auto t1 = Clock::now();
            run.loadingMs = elapsedMs(t0, t1);

            if (imageMinus.empty() || imagePlus.empty())
                throw std::runtime_error("Could not load benchmark image pair.");

            const cv::Rect roi = createCentralROI(
                imageMinus.size(),
                dfdd_config::kCalibrationRoiWidthFraction,
                dfdd_config::kCalibrationRoiHeightFraction);

            const double inputMP =
                2.0 * static_cast<double>(imageMinus.total()) / 1e6;

            const auto algorithmStart = Clock::now();

            t0 = Clock::now();
            const DfDDResult result = computeR(
                imagePlus,
                imageMinus,
                dfdd_config::kGaussianKernelSize,
                dfdd_config::kNumericalLaplacianThreshold);
            t1 = Clock::now();
            run.computeRMs = elapsedMs(t0, t1);

            t0 = Clock::now();
            const cv::Mat flatMask = createFlatPixelMask(
                result.meanImage,
                roi,
                dfdd_config::kFlatFraction);
            t1 = Clock::now();
            run.flatMaskMs = elapsedMs(t0, t1);

            t0 = Clock::now();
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
            t1 = Clock::now();
            run.noiseStatsMs = elapsedMs(t0, t1);

            t0 = Clock::now();
            const cv::Mat validityMask = createValidityMask(
                result,
                laplacianNoise,
                differentialNoise);
            t1 = Clock::now();
            run.validityMaskMs = elapsedMs(t0, t1);

            t0 = Clock::now();
            const cv::Mat depthMap = createDepthMap(result.r, validityMask, model);
            t1 = Clock::now();
            run.metricConversionMs = elapsedMs(t0, t1);

            const auto algorithmEnd = Clock::now();
            run.algorithmMs = elapsedMs(algorithmStart, algorithmEnd);

            t0 = Clock::now();
            run.medianR = maskedMedian(result.r(roi), validityMask(roi));
            run.supportPercent = maskCoveragePercent(validityMask, roi);
            run.estimatedDepthMm = estimateDepth(run.medianR, model);
            t1 = Clock::now();
            run.roiEvaluationMs = elapsedMs(t0, t1);

            run.totalMs = elapsedMs(totalStart, Clock::now());
            run.throughputMPs = inputMP / (run.algorithmMs / 1000.0);

            const bool warmup = runIndex < warmupRuns;
            std::cout
                << (warmup ? "Warm-up" : "Measured")
                << " run "
                << (warmup ? runIndex + 1 : runIndex - warmupRuns + 1)
                << "\n"
                << "  Loading           : " << run.loadingMs << " ms\n"
                << "  computeR          : " << run.computeRMs << " ms\n"
                << "  Flat mask         : " << run.flatMaskMs << " ms\n"
                << "  Noise statistics  : " << run.noiseStatsMs << " ms\n"
                << "  Validity mask     : " << run.validityMaskMs << " ms\n"
                << "  Metric conversion : " << run.metricConversionMs << " ms\n"
                << "  ROI evaluation    : " << run.roiEvaluationMs << " ms\n"
                << "  Algorithm time    : " << run.algorithmMs << " ms\n"
                << "  Total time        : " << run.totalMs << " ms\n"
                << "  Throughput        : " << run.throughputMPs << " MP/s\n\n";

            if (!warmup)
                measuredRuns.push_back(run);

            // Keep the depth map alive through the timed metric-conversion stage.
            (void)depthMap;
        }

        const double peakMemoryMiB = peakWorkingSetMiB();

        auto printStat = [&](const char* label, auto getter)
        {
            std::cout
                << std::left << std::setw(24) << label
                << ": mean = " << std::right << std::setw(10) << meanOf(measuredRuns, getter)
                << " +/- " << std::setw(8) << sampleSdOf(measuredRuns, getter)
                << " | median = " << std::setw(10) << medianOf(measuredRuns, getter)
                << '\n';
        };

        std::cout
            << "\n========================================\n"
            << "FINAL DfDD BENCHMARK SUMMARY\n"
            << "========================================\n"
            << std::fixed << std::setprecision(3);

        printStat("Loading (ms)", [](const BenchmarkRun& r) { return r.loadingMs; });
        printStat("computeR (ms)", [](const BenchmarkRun& r) { return r.computeRMs; });
        printStat("Flat mask (ms)", [](const BenchmarkRun& r) { return r.flatMaskMs; });
        printStat("Noise stats (ms)", [](const BenchmarkRun& r) { return r.noiseStatsMs; });
        printStat("Validity mask (ms)", [](const BenchmarkRun& r) { return r.validityMaskMs; });
        printStat("Metric conversion (ms)", [](const BenchmarkRun& r) { return r.metricConversionMs; });
        printStat("ROI evaluation (ms)", [](const BenchmarkRun& r) { return r.roiEvaluationMs; });
        printStat("Algorithm time (ms)", [](const BenchmarkRun& r) { return r.algorithmMs; });
        printStat("Total time (ms)", [](const BenchmarkRun& r) { return r.totalMs; });
        printStat("Throughput (MP/s)", [](const BenchmarkRun& r) { return r.throughputMPs; });

        std::cout
            << std::left << std::setw(24) << "Peak working set (MiB)"
            << ": " << peakMemoryMiB << '\n'
            << "========================================\n";

        std::ofstream csv(outputCsv);
        if (!csv)
            throw std::runtime_error("Could not create benchmark CSV: " + outputCsv.string());

        csv << std::setprecision(12);
        csv
            << "run,loading_ms,compute_r_ms,flat_mask_ms,noise_stats_ms,"
            << "validity_mask_ms,metric_conversion_ms,roi_evaluation_ms,"
            << "algorithm_ms,total_ms,throughput_MP_s,support_percent,"
            << "median_r,estimated_depth_mm\n";

        for (std::size_t i = 0; i < measuredRuns.size(); ++i)
        {
            const auto& run = measuredRuns[i];
            csv
                << i + 1 << ','
                << run.loadingMs << ','
                << run.computeRMs << ','
                << run.flatMaskMs << ','
                << run.noiseStatsMs << ','
                << run.validityMaskMs << ','
                << run.metricConversionMs << ','
                << run.roiEvaluationMs << ','
                << run.algorithmMs << ','
                << run.totalMs << ','
                << run.throughputMPs << ','
                << run.supportPercent << ','
                << run.medianR << ','
                << run.estimatedDepthMm << '\n';
        }

        std::cout << "\nBenchmark CSV saved to:\n" << outputCsv << '\n';
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}
