#include "depth_calibration.h"
#include "performance.h"
#include "focus_measures.h"
#include "read_data.h"
#include "depth_colorbar.h"
#include <filesystem>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <limits>
#include <queue>
#include <iostream>
#include <iomanip>
#include <vector>
#include <stdexcept>

namespace fs = std::filesystem;

// Internal data structures and helper functions.
namespace
{
    using Clock = Performance::Clock;

    // Represent unavailable or invalid numerical depth estimates.
    const double INVALID_VALUE = std::numeric_limits<double>::quiet_NaN();

    // Checkerboard focal stacks acquired at 100 cm and 200 cm.
    // Their order must correspond to the calibration distances.
    const char* names[] = { "1m_f55_smallrange", "2m_f55_smallrange" };

    // Block-level results of focal stack processing.
    // index: refined focus indices.
    // mask: binary validity mask.
    // w, h: original image dimensions in pixels.
    // mp: total number of input megapixels in the focal stack.
    struct Stack
    {
        cv::Mat index, mask;
        int w, h;
        double mp;
    };

    // Calculate the median of a set of numerical estimates.
    // Passing the vector by value preserves the original sample order.
    // Return NaN when no estimates are available.
    double median(std::vector<double> v)
    {
        if (v.empty())
            return INVALID_VALUE;
        std::sort(v.begin(), v.end());
        return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2;
    }

    // Calculate the median absolute deviation (MAD).
    // This provides a robust measure of dispersion around the median.
    double mad(const std::vector<double>& v, double m)
    {
        std::vector<double> d;
        for (double x : v)
            d.push_back(std::abs(x - m));
        return median(d);
    }

    // Retrieve the ordered image paths of a preliminary focal stack.
    // All stacks in this experiment contain exactly 26 images.
    std::vector<std::string> paths(const std::string& folder)
    {
        auto p = getImagePaths(folder);
        if (p.size() != 26)
            throw std::runtime_error("Expected 26 images: " + folder);
        return p;
    }


    // -------------------------------------------------
    // INTEGRATED FOCAL STACK PROCESSING
    // -------------------------------------------------

    // Estimate refined focus indices using the selected Tenengrad measure.
    // This function is shared by the checkerboard calibration and scene
    // processing stages to ensure consistent focus estimation.
    //
    // Execution times are accumulated separately for each processing stage.
    Stack process(const std::string& folder, int bs, Performance& p)
    {
        auto t = Clock::now();
        auto files = paths(folder);
        p.load += Performance::elapsed(t);

        int w = 0, h = 0, nx = 0, ny = 0;

        // Store one complete focus curve per spatial block.
        std::vector<std::vector<double>> scores;

        for (int i = 0; i < 26; ++i)
        {
            // Measure image loading time separately from algorithm time.
            t = Clock::now();
            cv::Mat im = cv::imread(files[i]);
            p.load += Performance::elapsed(t);

            if (im.empty())
                throw std::runtime_error("Unreadable: " + files[i]);

            // Initialize the block grid using the first image.
            // Only complete, non-overlapping square blocks are processed.
            if (i == 0)
            {
                w = im.cols;
                h = im.rows;
                nx = w / bs;
                ny = h / bs;
                if (!nx || !ny)
                    throw std::runtime_error("Invalid block size");

                // Each block contains 26 focus scores, one per image.
                scores.assign(nx * ny, std::vector<double>(26));
            }

            // All images must have identical spatial dimensions.
            if (im.cols != w || im.rows != h)
                throw std::runtime_error("Image size mismatch");

            // Convert the current image to grayscale.
            t = Clock::now();
            cv::Mat gray;
            cv::cvtColor(im, gray, cv::COLOR_BGR2GRAY);
            p.gray += Performance::elapsed(t);

            // Evaluate the Tenengrad focus measure independently
            // for each block at the current focus position.
            // The two-dimensional block grid is stored as a
            // one-dimensional vector using the index y * nx + x.
            t = Clock::now();
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nx; ++x)
                    scores[y * nx + x][i] = tenengradFocusMeasure(gray(cv::Rect(x
                        * bs, y * bs, bs, bs)));
            p.focus += Performance::elapsed(t);
        }

        // Initialize the refined index map with NaN values and
        // the validity mask with zeros.
        // The input size in megapixels is used for throughput evaluation.
        Stack s{ cv::Mat(ny, nx, CV_32F, cv::Scalar(INVALID_VALUE)), cv::Mat::zeros(ny, nx, CV_8U),
            w, h, 26.0 * w * h / 1e6 };

        // -------------------------------------------------
        // DISCRETE FOCUS PEAK SELECTION
        // -------------------------------------------------

        // Find the integer focus index that maximizes the
        // Tenengrad response for each block.
        t = Clock::now();
        std::vector<int> best(nx * ny);
        for (int k = 0; k < nx * ny; ++k)
            best[k] = int(std::max_element(scores[k].begin(), scores[k].end())
                - scores[k].begin());
        p.peak += Performance::elapsed(t);

        // -------------------------------------------------
        // TEXTURE AND CONFIDENCE FILTERING
        // -------------------------------------------------

        // Apply the empirically selected Tenengrad threshold of 350
        // and the relative confidence threshold of 0.15.
        //
        // Confidence = (maximum score - mean score) / (maximum score + epsilon)
        //
        // Both conditions must be satisfied for a block to remain valid.
        t = Clock::now();
        for (int k = 0; k < nx * ny; ++k)
        {
            auto& v = scores[k];
            double m = v[best[k]], avg = std::accumulate(v.begin(), v.end(), 0.0) / 26;
            if (m >= 350 && (m - avg) / (m + 1e-9) >= 0.15)
                s.mask.at<uchar>(k / nx, k % nx) = 255;
        }
        p.filter += Performance::elapsed(t);

        // -------------------------------------------------
        // SUB-INDEX FOCUS PEAK INTERPOLATION
        // -------------------------------------------------

        // Refine the integer focus indices using a three-point
        // parabolic interpolation around each valid focus maximum.
        t = Clock::now();
        for (int k = 0; k < nx * ny; ++k)
        {
            if (!s.mask.at<uchar>(k / nx, k % nx))
                continue;

            int i = best[k];

            // Retain the integer index as the default estimate.
            // Boundary peaks and unsuccessful fits are not interpolated.
            double r = i;
            auto& v = scores[k];

            // Interpolation requires one neighboring sample
            // on each side of the discrete maximum.
            if (i > 0 && i < 25)
            {
                // Calculate the second difference of the focus scores.
                double den = v[i - 1] - 2 * v[i] + v[i + 1];

                // Require a concave parabola with sufficient curvature
                // to avoid unstable interpolation of nearly flat peaks.
                if (den < -1e-9 * std::max(1.0, std::abs(v[i])))
                {
                    // Estimate the displacement of the parabolic maximum.
                    double off = .5 * (v[i - 1] - v[i + 1]) / den;

                    // Accept only finite offsets within half an index step.
                    // Otherwise, preserve the original integer estimate.
                    if (std::isfinite(off) && std::abs(off) <= .5)
                        r += off;
                }
            }

            // Store the refined index at block resolution.
            s.index.at<float>(k / nx, k % nx) = float(r);
        }
        p.refine += Performance::elapsed(t);

        return s;
    }


    // -------------------------------------------------
    // SPATIAL POST-PROCESSING
    // -------------------------------------------------

    // Remove small regions of connected blocks with similar refined
    // focus indices. This stage modifies only the validity mask.
    //
    // The preliminary experiment uses a depth tolerance of one
    // focus-index step and a minimum region size of three blocks.
    void spatial(Stack& s)
    {
        // Track visited blocks and initialize an empty output mask.
        cv::Mat seen = cv::Mat::zeros(s.mask.size(), CV_8U), out = seen.clone();

        for (int y = 0; y < s.mask.rows; ++y)
            for (int x = 0; x < s.mask.cols; ++x)
            {
                // Initiate a region only from a valid, unvisited block.
                if (!s.mask.at<uchar>(y, x) || seen.at<uchar>(y, x))
                    continue;

                // The region vector also acts as a breadth-first search queue.
                std::vector<cv::Point> region{ {x, y} };
                seen.at<uchar>(y, x) = 1;

                // Preserve the initial focus index as a fixed region reference.
                double seed = s.index.at<float>(y, x);

                for (size_t j = 0; j < region.size(); ++j)
                {
                    auto q = region[j];

                    // Explore the eight-connected neighborhood.
                    // The current block is excluded by the visited check.
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dx = -1; dx <= 1; ++dx)
                        {
                            int a = q.x + dx, b = q.y + dy;

                            // Exclude out-of-bounds, visited and invalid blocks.
                            if (a < 0 || b < 0 || a >= s.mask.cols || b >= s.mask.rows || seen.at<uchar>(b, a) || !s.mask.at<uchar>(b, a))
                                continue;

                            double v = s.index.at<float>(b, a);

                            // Require similarity to both the seed and current block.
                            // The seed constraint prevents gradual depth drift
                            // across the growing region.
                            if (std::abs(v - seed) <= 1 && std::abs(v - s.index.at<float>(q)) <= 1)
                            {
                                seen.at<uchar>(b, a) = 1;
                                region.emplace_back(a, b);
                            }
                        }
                }

                // Retain only regions containing at least three blocks.
                if (region.size() >= 3)
                    for (auto q : region)
                        out.at<uchar>(q) = 255;
            }

        // Replace the confidence mask with the spatially filtered mask.
        // The original refined focus indices remain unchanged.
        s.mask = out;
    }

    // Verify that an output file stream is available.
    void check(std::ofstream& f)
    {
        if (!f)
            throw std::runtime_error("Cannot write CSV");
    }
}


// -------------------------------------------------
// STAGE 1: CHECKERBOARD ROI SELECTION
// -------------------------------------------------

// Manually select the checkerboard region in each calibration stack.
// Save the selected regions in original image pixel coordinates
// so that they can be reused for different block sizes.
void selectCheckerboardROIs(const std::string& root, const std::string& out)
{
    fs::create_directories(out);
    std::ofstream f(fs::path(out) / "checkerboard_rois.txt");
    check(f);

    for (auto name : names)
    {
        auto p = paths((fs::path(root) / name).string());

        // Use the image at focus index 13 as the selection preview.
        cv::Mat im = cv::imread(p[13]);
        if (im.empty())
            throw std::runtime_error("Cannot read preview");

        // Reduce the image dimensions for convenient manual selection.
        cv::Mat previewImage;
        cv::resize(im, previewImage, cv::Size(1200, 800));
        auto r = cv::selectROI(name, previewImage);
        cv::destroyAllWindows();

        if (r.empty())
            throw std::runtime_error("ROI cancelled");

        // Convert the selected rectangle from preview coordinates
        // back to the original image resolution.
        // Store x, y, width and height for each checkerboard.
        f << r.x * im.cols / 1200 << ' ' << r.y * im.rows / 800 << ' ' << r.width * im.cols / 1200 << ' ' << r.height
            * im.rows / 800 << '\n';
    }
}


// -------------------------------------------------
// STAGE 2: EXTERNAL CHECKERBOARD CALIBRATION
// -------------------------------------------------

// Estimate a two-point inverse-distance calibration model
// from checkerboard focal stacks acquired at 100 cm and 200 cm.
//
// The median refined focus index of each checkerboard ROI
// is used as the representative calibration observation.
CalibrationModel calibrateCheckerboard(const std::string& root, const std::string& out, int bs)
{
    if (bs <= 0)
        throw std::runtime_error("Invalid block size");

    auto start = Clock::now();
    Performance p;

    // Load the manually selected checkerboard regions.
    std::ifstream rois(fs::path(out) / "checkerboard_rois.txt");

    // Export calibration statistics for both reference distances.
    std::ofstream csv(fs::path(out) / "checkerboard_summary.csv");
    check(csv);
    csv << "DistanceCm,MedianIndex,MADIndex,ValidBlocks,TotalBlocks,BoundaryBlocks,CoveragePercent\n";

    double idx[2], mp = 0;

    for (int k = 0; k < 2; ++k)
    {
        cv::Rect r;
        if (!(rois >> r.x >> r.y >> r.width >> r.height))
            throw std::runtime_error("Run ROI mode first");

        // Estimate refined focus indices using the shared focus pipeline.
        // Spatial region filtering is not applied to the checkerboard stacks.
        auto s = process((fs::path(root) / names[k]).string(), bs, p);
        mp += s.mp;

        // Ensure that the selected ROI lies inside the original image.
        if (r.empty() || (r & cv::Rect(0, 0, s.w, s.h)) != r)
            throw std::runtime_error("Invalid ROI");

        auto t = Clock::now();
        std::vector<double> v;
        int total = 0, boundary = 0;

        for (int y = 0; y < s.mask.rows; ++y)
            for (int x = 0; x < s.mask.cols; ++x)
            {
                // Include only blocks fully contained within the checkerboard ROI.
                // This avoids blocks extending beyond the calibration target.
                cv::Rect block(x * bs, y * bs, bs, bs);
                if ((block & r) != block)
                    continue;

                ++total;

                // Exclude blocks rejected by texture and confidence filtering.
                if (!s.mask.at<uchar>(y, x))
                    continue;

                double i = s.index.at<float>(y, x);

                // Exclude peaks at the first and last focus positions.
                // These peaks may indicate that the true maximum lies
                // outside the sampled focus range.
                if (i == 0 || i == 25)
                {
                    ++boundary;
                    continue;
                }

                v.push_back(i);
            }

        // Use the median as the representative calibration index.
        // MAD describes the dispersion of the valid refined indices.
        idx[k] = median(v);
        double spread = mad(v, idx[k]);
        p.roi += Performance::elapsed(t);

        if (v.empty())
            throw std::runtime_error("No valid interior focus peaks in checkerboard ROI");

        // Export the reference distance, representative index,
        // dispersion, valid-block count and calibration coverage.
        t = Clock::now();
        csv << 100 * (k + 1) << ',' << idx[k] << ',' << spread << ',' << v.size() << ',' << total << ',' << boundary << ',' << 100.0
            * v.size() / total << '\n';
        p.output += Performance::elapsed(t);
    }

    // -------------------------------------------------
    // TWO-POINT INVERSE-DISTANCE MODEL
    // -------------------------------------------------

    auto t = Clock::now();

    // The acquisition order is expected to produce increasing
    // focus indices for increasing object distances.
    if (!(idx[1] - idx[0] > 1e-6))
        throw std::runtime_error("Calibration indices not increasing: check stack order and focus range");

    // Fit the model:
    //
    // 1 / d = a + b * i
    //
    // using the two reference observations:
    // (idx[0], 1 / 100) and (idx[1], 1 / 200).
    //
    // The resulting model estimates distance in centimeters.
    double b = (1.0 / 200 - 1.0 / 100) / (idx[1] - idx[0]);
    CalibrationModel m{ .01 - b * idx[0], b, idx[0], idx[1], bs };
    p.fit += Performance::elapsed(t);

    // Save the calibration coefficients, valid index interval
    // and block size for subsequent scene processing.
    t = Clock::now();
    std::ofstream f(fs::path(out) / "checkerboard_model.txt");
    check(f);

    // Preserve the numerical precision of the calibration coefficients.
    f << std::setprecision(17) << m.a << ' ' << m.b << ' ' << m.i1 << ' ' << m.i2 << ' ' << bs << '\n';

    f.close();
    csv.close();
    p.output += Performance::elapsed(t);

    // Record calibration performance for both 26-image stacks.
    p.save((fs::path(out) / "performance.csv").string(), "calibration", Performance::elapsed(start), 52, mp);

    return m;
}


// -------------------------------------------------
// LOAD EXTERNAL CALIBRATION MODEL
// -------------------------------------------------

// Retrieve the saved calibration coefficients and associated parameters.
// Check that the stored block size and calibrated index interval are valid.
CalibrationModel loadCalibration(const std::string& out)
{
    std::ifstream f(fs::path(out) / "checkerboard_model.txt");
    CalibrationModel m{};
    if (!(f >> m.a >> m.b >> m.i1 >> m.i2 >> m.blockSize) || m.blockSize <= 0 || !(m.i2 > m.i1))
        throw std::runtime_error("Invalid calibration model");
    return m;
}


// -------------------------------------------------
// STAGE 3: METRIC DEPTH ESTIMATION
// -------------------------------------------------

namespace
{
    // Convert the shared refined focus-index map into metric depth.
    //
    // If an external calibration model is provided, use the
    // checkerboard-based inverse-distance relationship.
    //
    // Otherwise, use piecewise linear interpolation based on
    // the three reference objects in the preliminary scene.
    //
    // Both approaches exclude estimates outside their calibrated ranges.
    void exportMetricMap(const Stack& s, const std::string& out,
        int bs, const CalibrationModel* external,
        Performance& p)
    {
        fs::create_directories(out);

        const bool internal = external == nullptr;

        // Define the metric visualization range for the selected model.
        const double minDepth = internal ? 120.0 : 100.0;
        const double maxDepth = internal ? 150.0 : 200.0;

        auto t = Clock::now();

        // Initialize the metric depth map and a separate metric validity mask.
        // Spatially valid blocks may still be rejected during calibration
        // if their indices lie outside the calibrated range.
        cv::Mat d(s.index.size(), CV_32F, cv::Scalar(INVALID_VALUE));
        cv::Mat mask = cv::Mat::zeros(s.mask.size(), CV_8U);

        for (int y = 0; y < d.rows; ++y)
        {
            for (int x = 0; x < d.cols; ++x)
            {
                // Convert only blocks retained after spatial filtering.
                if (!s.mask.at<uchar>(y, x))
                    continue;

                const double i = s.index.at<float>(y, x);
                double depth = INVALID_VALUE;

                if (internal)
                {
                    // Internal scene-based calibration.
                    //
                    // Reference observations:
                    // Tape:   index 9  -> 120 cm
                    // Bottle: index 11 -> 135 cm
                    // Mouse:  index 14 -> 150 cm
                    //
                    // Interpolate linearly between consecutive reference
                    // observations without extrapolating beyond them.
                    if (i >= 9 && i <= 11)
                        depth = 120 + 7.5 * (i - 9);
                    else if (i > 11 && i <= 14)
                        depth = 135 + 5.0 * (i - 11);
                }
                else if (i >= external->i1 && i <= external->i2)
                {
                    // External checkerboard calibration.
                    // Apply the inverse-distance model only within
                    // the interval defined by the calibration observations.
                    const double inv = external->a + external->b * i;

                    // Require a positive, finite inverse distance.
                    if (inv > 0 && std::isfinite(inv))
                        depth = 1.0 / inv;
                }

                // Retain only finite metric depth estimates.
                // All other blocks remain invalid in the metric mask.
                if (std::isfinite(depth))
                {
                    d.at<float>(y, x) = static_cast<float>(depth);
                    mask.at<uchar>(y, x) = 255;
                }
            }
        }
        p.metric += Performance::elapsed(t);


        // -------------------------------------------------
        // OBJECT-LEVEL METRIC EVALUATION
        // -------------------------------------------------

        // Evaluate both calibration approaches using the same
        // fixed image-space ROIs and measured reference distances.
        struct Object
        {
            const char* name;
            cv::Rect roi;
            double reference;
        };

        const Object objects[] = {
            {"Tape", {2137, 2944, 1290, 548}, 120},
            {"Bottle", {3605, 121, 927, 3161}, 135},
            {"Mouse", {1823, 2540, 774, 508}, 150}
        };

        t = Clock::now();

        // Collect the valid metric estimates and count all ROI blocks.
        std::vector<double> values[3];
        int totals[3] = {};
        double med[3], spread[3];

        for (int k = 0; k < 3; ++k)
        {
            for (int y = 0; y < d.rows; ++y)
            {
                for (int x = 0; x < d.cols; ++x)
                {
                    // Determine object membership using the block center
                    // expressed in original image pixel coordinates.
                    cv::Point center(x * bs + bs / 2, y * bs + bs / 2);
                    if (!objects[k].roi.contains(center))
                        continue;

                    // Include all ROI blocks in the coverage denominator.
                    ++totals[k];

                    // Collect only blocks with valid metric estimates.
                    if (mask.at<uchar>(y, x))
                        values[k].push_back(d.at<float>(y, x));
                }
            }

            // Use the median as the representative object depth
            // and MAD as a robust measure of within-object dispersion.
            med[k] = median(values[k]);
            spread[k] = mad(values[k], med[k]);
        }
        p.roi += Performance::elapsed(t);


        // -------------------------------------------------
        // EXPORT METRIC EVALUATION RESULTS
        // -------------------------------------------------

        // The internal calibration uses reference distances from
        // the same objects being evaluated.
        // Its errors are therefore descriptive and must not be
        // interpreted as independent validation of metric accuracy.
        t = Clock::now();

        std::ofstream f(fs::path(out) / "object_metric_evaluation.csv");
        std::ofstream blocks(fs::path(out) / "depth_distances_tenengrad.csv");
        check(f);
        check(blocks);

        f << "Object,ReferenceCm,MedianCm,SignedErrorCm,AbsoluteErrorCm,"
            "MADCm,ValidBlocks,TotalBlocks,CoveragePercent\n";

        for (int k = 0; k < 3; ++k)
        {
            // Signed error is the estimated median depth minus
            // the measured reference distance.
            double error = med[k] - objects[k].reference;

            // Coverage is the percentage of ROI blocks with
            // valid metric depth estimates.
            double coverage = totals[k] ? 100.0 * values[k].size() / totals[k] : 0;

            f << objects[k].name << ',' << objects[k].reference << ','
                << med[k] << ',' << error << ',' << std::abs(error) << ','
                << spread[k] << ',' << values[k].size() << ','
                << totals[k] << ',' << coverage << '\n';
        }

        // -------------------------------------------------
        // BLOCK-LEVEL EXPORT AND METRIC VISUALIZATION
        // -------------------------------------------------

        // Export the numerical refined index, metric distance and
        // both validity flags for every block.
        // Separate spatial and metric validity flags allow rejection
        // at the calibration stage to be distinguished from earlier filtering.
        blocks << "BlockX,BlockY,RefinedIndex,DistanceCm,SpatialValid,MetricValid\n";

        cv::Mat gray = cv::Mat::zeros(d.size(), CV_8U);

        for (int y = 0; y < d.rows; ++y)
        {
            for (int x = 0; x < d.cols; ++x)
            {
                blocks << x << ',' << y << ',' << s.index.at<float>(y, x)
                    << ',' << d.at<float>(y, x) << ','
                    << (s.mask.at<uchar>(y, x) != 0) << ','
                    << (mask.at<uchar>(y, x) != 0) << '\n';

                // Normalize valid metric estimates to the 8-bit
                // intensity range using the selected calibration interval.
                // This conversion is used only for visualization.
                if (mask.at<uchar>(y, x))
                {
                    gray.at<uchar>(y, x) = cv::saturate_cast<uchar>(
                        255.0 * (d.at<float>(y, x) - minDepth) / (maxDepth - minDepth));
                }
            }
        }

        // Apply the TURBO color map and display invalid blocks in black.
        cv::Mat color, large;
        cv::applyColorMap(gray, color, cv::COLORMAP_TURBO);
        color.setTo(cv::Scalar(0, 0, 0), mask == 0);

        // Expand the block-level map to the pixel dimensions
        // covered by the block grid without smoothing the estimates.
        cv::resize(color, large, cv::Size(d.cols * bs, d.rows * bs),
            0, 0, cv::INTER_NEAREST);

        // Save the metric depth visualization.
        if (!cv::imwrite((fs::path(out) / "depth_calibrated_tenengrad.png").string(), large))
            throw std::runtime_error("Cannot save depth map");

        // Save an additional visualization with a metric colorbar.
        saveMetricDepthMapWithColorbar(large,
            (fs::path(out) / "depth_calibrated_tenengrad_colorbar.png").string(),
            minDepth, maxDepth);

        f.close();
        blocks.close();

        // Include numerical exports and image generation in output time.
        p.output += Performance::elapsed(t);
    }
}


// -------------------------------------------------
// INTEGRATED SCENE PROCESSING
// -------------------------------------------------

// Execute the shared focus estimation and spatial filtering pipeline
// only once per invocation.
//
// Internal and external calibration can then be applied to the
// same refined index map without repeating the expensive focus calculations.
void processScene(const std::string& folder, const std::string& out,
    int bs, bool internal, const CalibrationModel* external)
{
    // Require a positive block size and at least one calibration method.
    if (bs <= 0 || (!internal && !external))
        throw std::runtime_error("Invalid processing configuration");

    // The external model must have been estimated using
    // the same block size as the scene being processed.
    if (external && external->blockSize != bs)
        throw std::runtime_error("External calibration block size mismatch");

    auto start = Clock::now();
    Performance p;

    // Estimate the refined focus indices and initial validity mask.
    Stack s = process(folder, bs, p);

    // Apply spatial filtering and record its execution time.
    auto t = Clock::now();
    spatial(s);
    p.spatial += Performance::elapsed(t);

    // Export each selected calibration approach to a separate directory.
    // Both approaches use the same spatially filtered focus estimates.
    if (external)
        exportMetricMap(s, (fs::path(out) / "external").string(), bs, external, p);
    if (internal)
        exportMetricMap(s, (fs::path(out) / "internal").string(), bs, nullptr, p);

    // Identify the processing mode and block size in the performance log.
    // When both calibration approaches are enabled, their metric
    // conversion, evaluation and output times are accumulated.
    const std::string mode = internal ? (external ? "both" : "internal") : "external";

    // Save the performance measurements for the complete scene pipeline.
    p.save((fs::path(out) / "performance.csv").string(),
        mode + "_bs" + std::to_string(bs), Performance::elapsed(start), 26, s.mp);
}


// Convenience wrapper for external calibration only.
// Use the block size stored in the calibration model.
void calibrateDepthMap(const std::string& folder, const std::string& out,
    const CalibrationModel& model)
{
    processScene(folder, out, model.blockSize, false, &model);
}
