#include "controlled_experiment.h"
#include "focus_measures.h"
#include "performance.h"
#include <opencv2/opencv.hpp>
#include <algorithm>
#include <numeric>
#include <vector>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <cctype>
#include <sstream>


namespace
{

    // Calibration range in centimeters and reference distances in millimeters.
    const double missing = std::numeric_limits<double>::quiet_NaN();
    const double minCm = 57.5, maxCm = 158.1;

    const std::vector<int> distances = {
        575, 679, 777, 878, 979, 1079,
        1179, 1284, 1381, 1482, 1581
    };


    // Stores focus information and validity for an individual block.
    struct Block
    {
        int best;
        double refined, maximum, confidence;
        bool valid, boundary;
    };


    // Stores processed stack information and execution times in milliseconds.
    struct Stack
    {
        int nx, ny;
        cv::Size size;
        std::vector<Block> blocks;
        double load = 0, focus = 0, peak = 0, total = 0;
    };


    // Calibration sample containing a reference distance and focus index.
    struct Sample
    {
        double d, index;
    };


    // Coefficients of the inverse-distance calibration model.
    struct Model
    {
        double a, b;
    };


    // Returns the output directory for the selected block size.
    fs::path root(const Config& c)
    {
        return c.base / "results" / "controlled_integrated" /
            ("bs_" + std::to_string(c.blockSize));
    }


    // Opens an output file with consistent numerical precision.
    std::ofstream output(const fs::path& p)
    {
        std::ofstream f(p);

        if (!f)
            throw std::runtime_error("Cannot write " + p.string());

        f << std::setprecision(16);

        return f;
    }


    // Computes the median of a vector.
    double median(std::vector<double> v)
    {
        if (v.empty())
            return missing;

        std::sort(v.begin(), v.end());

        auto n = v.size();

        return n % 2 ? v[n / 2] :
            (v[n / 2 - 1] + v[n / 2]) / 2;
    }


    // Extracts the numerical focus index from an image filename.
    int frameNo(const fs::path& p)
    {
        auto s = p.stem().string();
        auto k = s.find_last_not_of("0123456789");

        if (k != std::string::npos && k + 1 == s.size())
            return -1;

        return std::stoi(
            s.substr(k == std::string::npos ? 0 : k + 1));
    }


    // Loads and validates the ordered list of focal-stack images.
    std::vector<fs::path> paths(const fs::path& dir)
    {
        std::vector<fs::path> v;

        for (auto& e : fs::directory_iterator(dir))
        {
            auto x = e.path().extension().string();

            std::transform(
                x.begin(), x.end(), x.begin(),
                [](unsigned char a)
                {
                    return char(std::tolower(a));
                });

            if (e.is_regular_file() &&
                (x == ".jpg" || x == ".jpeg" ||
                    x == ".png" || x == ".bmp" ||
                    x == ".tif" || x == ".tiff"))
                v.push_back(e.path());
        }

        // Sort images according to their numerical focus indices.
        std::sort(
            v.begin(), v.end(),
            [](auto& a, auto& b)
            {
                return frameNo(a) < frameNo(b);
            });

        // Each controlled focal stack must contain exactly 62 images.
        if (v.size() != 62)
            throw std::runtime_error(
                "Expected 62 images in " + dir.string());

        // Ensure that no focus positions are missing or duplicated.
        for (int i = 0; i < 62; ++i)
            if (frameNo(v[i]) != i)
                throw std::runtime_error(
                    "Missing or duplicate frame in " + dir.string());

        return v;
    }


    // Refines the discrete focus maximum using quadratic interpolation.
    double refine(const std::vector<double>& s, int p)
    {
        // Boundary peaks cannot be interpolated using three samples.
        if (p == 0 || p + 1 == int(s.size()))
            return p;

        double den = 2 * (s[p - 1] - 2 * s[p] + s[p + 1]);

        // Reject non-finite or insufficiently concave fits.
        if (!std::isfinite(den) || den >= -1e-12)
            return p;

        double off = (s[p - 1] - s[p + 1]) / den;

        // Accept only finite offsets within half a focus-index step.
        return std::isfinite(off) && std::abs(off) <= .5 ?
            p + off : p;
    }


    // Processes a focal stack and extracts integer and refined focus indices.
    Stack process(
        const Config& c,
        const fs::path& dir,
        bool calibration,
        const fs::path& curves = {})
    {
        auto start = Clock::now();

        auto v = paths(dir);

        Stack s{};
        std::vector<std::vector<double>> scores;

        // Process one image at a time to avoid storing the entire stack.
        for (int i = 0; i < 62; ++i)
        {
            // Measure image loading and grayscale conversion time.
            auto t = Clock::now();

            auto gray = cv::imread(
                v[i].string(), cv::IMREAD_GRAYSCALE);

            s.load += ms(t);

            if (gray.empty())
                throw std::runtime_error("Unreadable image");

            // Initialize the block grid and focus-score storage.
            if (i == 0)
            {
                s.size = gray.size();

                s.nx = gray.cols / c.blockSize;
                s.ny = gray.rows / c.blockSize;

                if (!s.nx || !s.ny)
                    throw std::runtime_error("Invalid grid");

                scores.assign(
                    s.nx * s.ny,
                    std::vector<double>(62));
            }

            if (gray.size() != s.size)
                throw std::runtime_error("Image size mismatch");

            // Measure local focus computation time.
            t = Clock::now();

            for (int y = 0; y < s.ny; ++y)
                for (int x = 0; x < s.nx; ++x)
                {
                    auto roi = gray(cv::Rect(
                        x * c.blockSize,
                        y * c.blockSize,
                        c.blockSize,
                        c.blockSize));

                    // Preserve the original calibration and scene
                    // implementations, including their ROI handling.
                    if (calibration)
                        scores[y * s.nx + x][i] =
                        tenengradFocusMeasure(roi);
                    else
                    {
                        cv::Mat gx, gy;

                        cv::Sobel(roi, gx, CV_64F, 1, 0, 3);
                        cv::Sobel(roi, gy, CV_64F, 0, 1, 3);

                        scores[y * s.nx + x][i] =
                            cv::mean(gx.mul(gx) + gy.mul(gy))[0];
                    }
                }

            s.focus += ms(t);

            std::cout << dir.filename().string()
                << ": " << i + 1 << "/62\r" << std::flush;
        }

        std::cout << '\n';

        // Measure peak selection, validity assessment and refinement time.
        auto t = Clock::now();

        for (auto& v : scores)
        {
            // Locate the maximum of the block's focus curve.
            int p = int(
                std::max_element(v.begin(), v.end()) - v.begin());

            double mx = v[p],
                mean = std::accumulate(
                    v.begin(), v.end(), 0.0) / 62,
                conf = (mx - mean) / (mx + 1e-9);

            // Reject boundary peaks and unreliable focus responses.
            bool boundary = p == 0 || p == 61;

            bool valid =
                std::isfinite(mx) &&
                mx >= c.texture &&
                std::isfinite(conf) &&
                conf >= c.confidence &&
                !boundary;

            // Store both discrete and interpolated focus indices.
            s.blocks.push_back({
                p, refine(v, p), mx, conf, valid, boundary
                });
        }

        s.peak = ms(t);

        // Optionally export the aggregate focus curve across all blocks.
        if (!curves.empty())
        {
            auto f = output(curves);

            f << "ImageIndex,MedianTenengrad,MeanTenengrad\n";

            for (int i = 0; i < 62; ++i)
            {
                std::vector<double> a;

                for (auto& v : scores)
                    a.push_back(v[i]);

                f << i << ','
                    << median(a) << ','
                    << std::accumulate(a.begin(), a.end(), 0.0)
                    / a.size()
                    << '\n';
            }
        }

        // Total stack-processing time, including optional curve export.
        s.total = ms(start);

        return s;
    }


    // Fits the inverse-distance model:
    // 1 / distance = a + b * focus index.
    // The optional excluded sample is used for LOOCV.
    Model fit(const std::vector<Sample>& s, int skip = -1)
    {
        int n = int(s.size()) - (skip >= 0);

        cv::Mat x(n, 2, CV_64F),
            y(n, 1, CV_64F), m;

        int r = 0;

        // Construct the linear least-squares system.
        for (int i = 0; i < int(s.size()); ++i)
            if (i != skip)
            {
                if (!std::isfinite(s[i].index))
                    throw std::runtime_error(
                        "No valid calibration blocks");

                x.at<double>(r, 0) = 1;
                x.at<double>(r, 1) = s[i].index;
                y.at<double>(r++) = 1 / s[i].d;
            }

        // Estimate the model coefficients using SVD.
        if (!cv::solve(x, y, m, cv::DECOMP_SVD))
            throw std::runtime_error("Fit failed");

        Model model{
            m.at<double>(0),
            m.at<double>(1)
        };

        // Validate the fitted coefficients and expected slope direction.
        if (!std::isfinite(model.a) ||
            !std::isfinite(model.b) ||
            model.b >= 0)
            throw std::runtime_error("Invalid calibration slope");

        return model;
    }


    // Converts a focus index into a metric distance in centimeters.
    double predict(double i, Model m)
    {
        double q = m.a + m.b * i;

        return q > 0 ? 1 / q : missing;
    }


    // Fits, validates and exports a calibration model.
    void saveModel(
        const Config& c,
        const fs::path& dir,
        const std::vector<Sample>& s)
    {
        auto m = fit(s);

        // Save model coefficients and associated processing parameters.
        auto f = output(dir / "calibration_model.csv");

        f << "Model,a,b,BlockSize,TextureThreshold,ConfidenceThreshold\n"
            << "inverse_distance_linear,"
            << m.a << ','
            << m.b << ','
            << c.blockSize << ','
            << c.texture << ','
            << c.confidence << '\n';

        f.close();

        // Export fitted and leave-one-out predictions.
        auto p = output(dir / "calibration_predictions.csv");

        p << "DistanceCm,MedianIndex,FitPredictedCm,FitErrorCm,"
            "LOOCVPredictedCm,LOOCVErrorCm\n";

        double a = 0, b = 0, aa = 0, bb = 0;

        for (int i = 0; i < int(s.size()); ++i)
        {
            double d = predict(s[i].index, m),
                cv = predict(s[i].index, fit(s, i)),
                e = d - s[i].d,
                ec = cv - s[i].d;

            p << s[i].d << ','
                << s[i].index << ','
                << d << ','
                << e << ','
                << cv << ','
                << ec << '\n';

            // Accumulate absolute and squared errors.
            a += std::abs(e);
            b += e * e;

            aa += std::abs(ec);
            bb += ec * ec;
        }

        // Save MAE and RMSE for the full fit and LOOCV.
        auto q = output(dir / "calibration_metrics.csv");

        q << "FitMAE,FitRMSE,LOOCVMAE,LOOCVRMSE\n"
            << a / s.size() << ','
            << std::sqrt(b / s.size()) << ','
            << aa / s.size() << ','
            << std::sqrt(bb / s.size()) << '\n';
    }


    // Loads a previously fitted calibration model.
    Model loadModel(const Config& c, const fs::path& dir)
    {
        std::ifstream f(dir / "calibration_model.csv");

        std::string line;

        std::getline(f, line);

        if (!std::getline(f, line))
            throw std::runtime_error(
                "Missing model: " + dir.string());

        std::replace(line.begin(), line.end(), ',', ' ');

        std::istringstream in(line);

        std::string name;
        Model m{};

        int bs;
        double t, q;

        // Ensure that the model matches the current configuration.
        if (!(in >> name >> m.a >> m.b >> bs >> t >> q) ||
            name != "inverse_distance_linear" ||
            bs != c.blockSize ||
            t != c.texture ||
            q != c.confidence)
            throw std::runtime_error(
                "Model configuration mismatch");

        return m;
    }


    // Converts scene focus indices into metric depth estimates
    // and exports the corresponding depth map and block data.
    void saveScene(
        const Config& c,
        const Stack& s,
        Model m,
        bool refined,
        const fs::path& dir)
    {
        fs::create_directories(dir);

        auto f = output(dir / "scene_blocks.csv");

        f << "BlockX,BlockY,BestIndex,RefinedIndex,MaxTenengrad,"
            "Confidence,Valid,PeakAtBoundary,InCalibrationRange,"
            "DistanceCm\n";

        // Initialize the block-level depth map with invalid blocks in black.
        cv::Mat depth(
            s.ny, s.nx, CV_8UC3, cv::Scalar(0, 0, 0));

        // Generate the Turbo color lookup table.
        cv::Mat levels(256, 1, CV_8UC1);

        for (int i = 0; i < 256; ++i)
            levels.at<uchar>(i) = uchar(i);

        cv::Mat palette;

        cv::applyColorMap(
            levels, palette, cv::COLORMAP_TURBO);

        int valid = 0, metric = 0;

        for (int k = 0; k < int(s.blocks.size()); ++k)
        {
            auto& b = s.blocks[k];

            // Select the integer or refined focus index.
            double d = b.valid ?
                predict(refined ? b.refined : b.best, m) :
                missing;

            // Accept metric estimates only within the calibrated range.
            bool range =
                std::isfinite(d) &&
                d >= minCm &&
                d <= maxCm;

            valid += b.valid;
            metric += range;

            // Export block coordinates, focus information and distance.
            f << k % s.nx << ','
                << k / s.nx << ','
                << b.best << ','
                << b.refined << ','
                << b.maximum << ','
                << b.confidence << ','
                << b.valid << ','
                << b.boundary << ','
                << range << ',';

            if (std::isfinite(d))
                f << d;

            f << '\n';

            // Color valid metric estimates according to distance.
            if (range)
                depth.at<cv::Vec3b>(k / s.nx, k % s.nx) =
                palette.at<cv::Vec3b>(
                    cv::saturate_cast<uchar>(
                        255 * (d - minCm) / (maxCm - minCm)));

            // Gray indicates valid focus but no accepted metric estimate.
            else if (b.valid)
                depth.at<cv::Vec3b>(k / s.nx, k % s.nx) =
                cv::Vec3b(110, 110, 110);
        }

        f.close();

        // Expand the block map to the original image resolution.
        cv::Mat full;

        cv::resize(
            depth, full, s.size, 0, 0, cv::INTER_NEAREST);

        if (!cv::imwrite(
            (dir / "depth_map.png").string(), full))
            throw std::runtime_error("Cannot save depth map");

        // Export global focus validity and metric coverage.
        auto q = output(dir / "scene_summary.csv");

        q << "TotalBlocks,FocusValid,MetricValid,MetricCoveragePercent\n"
            << s.blocks.size() << ','
            << valid << ','
            << metric << ','
            << 100.0 * metric / s.blocks.size() << '\n';
    }

}


// Processes all calibration stacks and fits separate models
// for integer and refined focus indices.
void calibrate(const Config& c)
{
    auto start = Clock::now();

    auto r = root(c) / "calibration";

    fs::create_directories(r / "integer");
    fs::create_directories(r / "refined");

    std::vector<Sample> integer, refined;

    auto summary = output(r / "best_focus_indices.csv");

    summary << "DistanceCm,ImageCount,ValidBlocks,TotalBlocks,"
        "ValidPercent,MedianIntegerIndex,MedianRefinedIndex,"
        "MADIndex,LoadMs,FocusMs,PeakMs,TotalMs\n";

    // Process the focal stack acquired at each reference distance.
    for (int d : distances)
    {
        auto name = std::to_string(d) + "mm";

        auto s = process(
            c,
            c.base / "datasets" / name,
            true,
            r / (name + "_focus_curve.csv"));

        std::vector<double> a, b;

        auto f = output(r / (name + "_blocks.csv"));

        f << "BlockX,BlockY,BestIndex,RefinedIndex,MaxTenengrad,"
            "Confidence,Valid,PeakAtBoundary\n";

        // Collect valid integer and refined focus indices.
        for (int k = 0; k < int(s.blocks.size()); ++k)
        {
            auto& v = s.blocks[k];

            if (v.valid)
            {
                a.push_back(v.best);
                b.push_back(v.refined);
            }

            // Export focus information for every block.
            f << k % s.nx << ','
                << k / s.nx << ','
                << v.best << ','
                << v.refined << ','
                << v.maximum << ','
                << v.confidence << ','
                << v.valid << ','
                << v.boundary << '\n';
        }

        // Use the median valid focus index as the calibration sample.
        double mi = median(a), mr = median(b);

        integer.push_back({ d / 10., mi });
        refined.push_back({ d / 10., mr });

        // Compute absolute deviations for the refined-index MAD.
        for (auto& x : b)
            x = std::abs(x - mr);

        // Export calibration statistics and stack-processing times.
        summary << d / 10. << ",62,"
            << a.size() << ','
            << s.blocks.size() << ','
            << 100. * a.size() / s.blocks.size() << ','
            << mi << ','
            << mr << ','
            << median(b) << ','
            << s.load << ','
            << s.focus << ','
            << s.peak << ','
            << s.total << '\n';

        summary.flush();
    }

    // Fit and validate the two calibration models independently.
    saveModel(c, r / "integer", integer);
    saveModel(c, r / "refined", refined);

    // Record calibration time and process-lifetime peak memory.
    auto f = output(r / "calibration_performance.csv");

    f << "TotalMs,ProcessLifetimePeakMiB\n"
        << ms(start) << ','
        << peakMiB() << '\n';

    f.close();

    // Generate refined calibration figures outside the timed interval.
    plotCalibration(r / "refined");
}


// Estimates scene depth using both calibration models
// and records computational performance over repeated runs.
void estimate(const Config& c, int runs, bool warmup)
{
    auto r = root(c);

    // Load the models corresponding to the current block size.
    auto mi = loadModel(c, r / "calibration" / "integer"),
        mr = loadModel(c, r / "calibration" / "refined");

    auto dir = c.base / "datasets" /
        (c.testDataset == 3 ? "test_dataset_3" : "4-items");

    auto sceneRoot = (c.testDataset == 3)
        ? r / "test_dataset_3"
        : r;

    fs::create_directories(sceneRoot);

    auto f = output(sceneRoot / "performance.csv");

    f << "Run,Warmup,Frames,InputMP,LoadMs,FocusMs,"
        "PeakSelectionAndRefinementMs,AlgorithmMs,StackTotalMs,"
        "ProcessLifetimePeakMiB,MPperSecond\n";

    // Run an optional warm-up followed by the measured executions.
    for (int i = warmup ? 0 : 1; i <= runs; ++i)
    {
        auto s = process(c, dir, false);

        // Compute input volume and algorithm execution time.
        double mp = 62. * s.size.area() / 1e6,
            alg = s.focus + s.peak;

        // Record execution times, peak memory and input throughput.
        f << i << ','
            << (i == 0) << ",62,"
            << mp << ','
            << s.load << ','
            << s.focus << ','
            << s.peak << ','
            << alg << ','
            << s.total << ','
            << peakMiB() << ','
            << mp / (alg / 1000) << '\n';

        f.flush();

        // Generate depth maps and evaluation outputs only after
        // the first measured stack-processing run.
        if (i == 1)
        {
            for (bool refined : { false, true })
            {
                auto out = sceneRoot / (refined ? "refined" : "integer");

                // Both variants use the same processed focus curves.
                saveScene(
                    c, s, refined ? mr : mi, refined, out);

                // Use focus frame 45 as the reference image.
                auto photo = paths(dir)[45];

                // Evaluate object-level depth accuracy.
                if (evaluateScene(
                    out / "scene_blocks.csv",
                    photo,
                    out / "evaluation",
                    c.testDataset) != 0)

                    throw std::runtime_error(
                        "ROI evaluation failed");
            }
        }
    }
}