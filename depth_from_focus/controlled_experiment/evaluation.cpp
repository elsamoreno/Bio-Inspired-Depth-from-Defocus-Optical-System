// Object-level depth accuracy evaluation for the controlled DfF experiment.
// Reads the reconstructed block data and generates evaluation statistics,
// validity masks, ROI visualizations and comparison figures.

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;


// Stores a manually defined evaluation region and its reference distance.
struct ROI {
    std::string name;
    double actualCm;

    // Normalized coordinates based on the 1488 x 992 ROI preview.
    double x0, y0, x1, y1;

    cv::Scalar color; // BGR visualization color.
};


// Stores the metric depth information of an individual block.
struct Block {
    int x = 0, y = 0;
    bool valid = false;
    double distance = std::numeric_limits<double>::quiet_NaN();
};


// Stores object-level evaluation statistics.
struct Result {
    ROI roi;
    int total = 0, valid = 0;
    double median = NAN, mean = NAN, sd = NAN, mad = NAN;
    double error = NAN, coverage = 0;
};


// Splits a CSV row into individual fields.
std::vector<std::string> splitCSV(const std::string& line) {
    std::vector<std::string> v;
    std::stringstream ss(line);
    std::string s;

    while (std::getline(ss, s, ','))
        v.push_back(s);

    // Preserve trailing empty fields, such as missing metric distances.
    if (!line.empty() && line.back() == ',')
        v.push_back("");

    return v;
}


// Returns the index of a named CSV column.
int col(const std::vector<std::string>& header, const std::string& name) {
    auto it = std::find(header.begin(), header.end(), name);

    if (it == header.end())
        throw std::runtime_error("Missing CSV column: " + name);

    return static_cast<int>(it - header.begin());
}


// Computes the median of a vector.
double median(std::vector<double> v) {
    if (v.empty())
        return NAN;

    std::sort(v.begin(), v.end());

    const size_t n = v.size();

    return n % 2 ? v[n / 2] :
        (v[n / 2 - 1] + v[n / 2]) / 2.0;
}


// Loads reconstructed block data and determines the block-grid dimensions.
std::vector<Block> loadBlocks(const fs::path& file, int& cols, int& rows) {
    std::ifstream in(file);

    if (!in)
        throw std::runtime_error("Cannot open CSV: " + file.string());

    std::string line;
    std::getline(in, line);

    auto header = splitCSV(line);

    // Identify the required CSV columns.
    const int ix = col(header, "BlockX"), iy = col(header, "BlockY");
    const int iv = col(header, "Valid"), ir = col(header, "InCalibrationRange");
    const int id = col(header, "DistanceCm");

    std::vector<Block> blocks;
    cols = rows = 0;

    while (std::getline(in, line)) {
        if (line.empty())
            continue;

        auto v = splitCSV(line);

        if (v.size() != header.size())
            throw std::runtime_error(
                "Malformed CSV row: expected " +
                std::to_string(header.size()) +
                " columns, got " + std::to_string(v.size()) +
                ". Row: " + line);

        Block b;

        b.x = std::stoi(v[ix]);
        b.y = std::stoi(v[iy]);

        if (b.x < 0 || b.y < 0)
            throw std::runtime_error("Negative block coordinate");

        // Require both focus validity and calibration-range validity.
        b.valid = std::stoi(v[iv]) == 1 && std::stoi(v[ir]) == 1;

        if (!v[id].empty()) {
            try {
                b.distance = std::stod(v[id]);
            }
            catch (...) {
                b.distance = NAN;
            }
        }

        // Accept only finite, positive metric distances.
        b.valid = b.valid &&
            std::isfinite(b.distance) && b.distance > 0;

        cols = std::max(cols, b.x + 1);
        rows = std::max(rows, b.y + 1);

        blocks.push_back(b);
    }

    // Check that the input contains the expected number of grid blocks.
    if (blocks.empty())
        throw std::runtime_error("CSV contains no blocks");

    if (static_cast<int>(blocks.size()) != cols * rows)
        throw std::runtime_error("Expected a complete rectangular block grid");

    return blocks;
}


// Converts a normalized ROI into block-grid coordinates.
cv::Rect gridRect(const ROI& r, int cols, int rows) {
    // Include a block if its center lies inside the normalized ROI.
    int x0 = std::clamp(
        static_cast<int>(std::ceil(r.x0 * cols - .5)), 0, cols);

    int x1 = std::clamp(
        static_cast<int>(std::ceil(r.x1 * cols - .5)), 0, cols);

    int y0 = std::clamp(
        static_cast<int>(std::ceil(r.y0 * rows - .5)), 0, rows);

    int y1 = std::clamp(
        static_cast<int>(std::ceil(r.y1 * rows - .5)), 0, rows);

    return {
        x0, y0,
        std::max(0, x1 - x0),
        std::max(0, y1 - y0)
    };
}


// Computes depth accuracy and coverage statistics within an object ROI.
Result evaluate(
    const ROI& r,
    const std::vector<Block>& blocks,
    int cols,
    int rows)
{
    Result out;
    out.roi = r;

    const cv::Rect region = gridRect(r, cols, rows);

    std::vector<double> d;

    // Collect valid metric distances within the evaluation region.
    for (const auto& b : blocks) {
        if (!region.contains(cv::Point(b.x, b.y)))
            continue;

        ++out.total;

        if (b.valid)
            d.push_back(b.distance);
    }

    // Compute the percentage of blocks with valid metric estimates.
    out.valid = static_cast<int>(d.size());

    out.coverage = out.total ?
        100.0 * out.valid / out.total : 0.0;

    if (d.empty())
        return out;

    // Use the median valid distance as the object-level estimate.
    out.median = median(d);

    double sum = 0, ss = 0;

    for (double x : d)
        sum += x;

    out.mean = sum / d.size();

    // Compute the sample standard deviation using n - 1.
    for (double x : d)
        ss += (x - out.mean) * (x - out.mean);

    out.sd = d.size() > 1 ?
        std::sqrt(ss / (d.size() - 1)) : NAN;

    // Compute the unscaled median absolute deviation.
    std::vector<double> deviations;

    for (double x : d)
        deviations.push_back(std::abs(x - out.median));

    out.mad = median(deviations);

    // Signed error: estimated distance minus reference distance.
    out.error = out.median - r.actualCm;

    return out;
}


// Draws anti-aliased text on evaluation figures.
void label(
    cv::Mat& im,
    const std::string& s,
    cv::Point p,
    double scale = .52,
    cv::Scalar color = cv::Scalar(45, 45, 45),
    int thickness = 1)
{
    cv::putText(
        im, s, p, cv::FONT_HERSHEY_SIMPLEX,
        scale, color, thickness, cv::LINE_AA);
}


// Formats a numerical value with a fixed number of decimal places.
std::string fixedNumber(double v, int decimals = 2) {
    std::ostringstream ss;

    ss << std::fixed << std::setprecision(decimals) << v;

    return ss.str();
}


// Generates measured-versus-estimated distance and signed-error charts.
void drawChart(
    const std::vector<Result>& results,
    const fs::path& outDir)
{
    const int W = 1200, H = 660,
        left = 125, right = 65,
        top = 105, bottom = 155;

    const cv::Scalar ink(55, 55, 55),
        grid(225, 225, 225),
        white(255, 255, 255);

    // Shared drawing routine for the two chart types.
    auto save = [&](const std::string& file, bool errors) {
        cv::Mat im(H, W, CV_8UC3, white);

        label(
            im,
            errors ? "DfF: signed distance error by object" :
            "DfF: measured vs estimated distance",
            { left,49 }, .83, ink, 1);

        // Define the vertical axis limits.
        double errorLimit = 9.0;

        for (const auto& r : results)
        {
            if (std::isfinite(r.error))
            {
                errorLimit = std::max(
                    errorLimit,
                    std::abs(r.error) * 1.15);
            }
        }

        errorLimit = std::ceil(errorLimit / 3.0) * 3.0;

        const double ymin = errors ? -errorLimit : 0.0;
        const double ymax = errors ? errorLimit : 160.0;

        const int chartH = H - top - bottom;

        // Convert a numerical value into a vertical pixel coordinate.
        auto py = [&](double v) {
            return H - bottom -
                cvRound((v - ymin) / (ymax - ymin) * chartH);
            };

        // Draw horizontal grid lines and numerical tick labels.
        const int intervals = errors ? 6 : 8;

        for (int tick = 0; tick <= intervals; ++tick) {
            const double v =
                ymin + (ymax - ymin) * tick / intervals;

            const int y = py(v);

            cv::line(
                im, { left,y }, { W - right,y },
                grid, 1, cv::LINE_AA);

            std::string tickText = fixedNumber(v, 0);

            if (std::abs(v) < 1e-9)
                tickText = "0";

            int baseline = 0;

            cv::Size sz = cv::getTextSize(
                tickText, cv::FONT_HERSHEY_SIMPLEX,
                .53, 1, &baseline);

            label(
                im, tickText,
                { left - 16 - sz.width,y + sz.height / 2 },
                .53, ink);
        }

        // Draw the chart axes.
        cv::line(
            im, { left,top }, { left,H - bottom },
            ink, 1, cv::LINE_AA);

        cv::line(
            im, { left,H - bottom }, { W - right,H - bottom },
            ink, 1, cv::LINE_AA);

        // Generate the vertical axis label using rotated text.
        if (!errors) {
            cv::Mat textLayer(46, 260, CV_8UC3, white);

            label(
                textLayer, "Distance (cm)",
                { 16,29 }, .64, ink);

            cv::Mat rotated;

            cv::rotate(
                textLayer, rotated,
                cv::ROTATE_90_COUNTERCLOCKWISE);

            rotated.copyTo(im(cv::Rect(
                24, top + (chartH - rotated.rows) / 2,
                rotated.cols, rotated.rows)));
        }
        else {
            cv::Mat textLayer(46, 270, CV_8UC3, white);

            label(
                textLayer, "Signed error (cm)",
                { 12,29 }, .64, ink);

            cv::Mat rotated;

            cv::rotate(
                textLayer, rotated,
                cv::ROTATE_90_COUNTERCLOCKWISE);

            rotated.copyTo(im(cv::Rect(
                24, top + (chartH - rotated.rows) / 2,
                rotated.cols, rotated.rows)));
        }

        // Draw the evaluation results for each object.
        for (size_t i = 0; i < results.size(); ++i) {
            const Result& r = results[i];

            const int x = left +
                cvRound((i + .5) *
                    (W - left - right) / results.size());

            if (errors) {
                // Draw signed-error bars for finite estimates.
                if (std::isfinite(r.error)) {
                    const int y0 = py(0), y1 = py(r.error);

                    cv::rectangle(
                        im,
                        { x - 36,std::min(y0,y1) },
                        { x + 36,std::max(y0,y1) },
                        r.roi.color, cv::FILLED);

                    const std::string value =
                        (r.error >= 0 ? "+" : "") +
                        fixedNumber(r.error) + " cm";

                    int baseline = 0;

                    cv::Size sz = cv::getTextSize(
                        value, cv::FONT_HERSHEY_SIMPLEX,
                        .54, 1, &baseline);

                    int y = r.error >= 0 ?
                        y1 - 12 : y1 + 23;

                    label(
                        im, value,
                        { x - sz.width / 2,y }, .54, ink);
                }
            }
            else {
                // Draw reference and estimated distances as separate markers.
                const int actualY = py(r.roi.actualCm);

                cv::circle(
                    im, { x - 25,actualY }, 8,
                    cv::Scalar(100, 100, 100),
                    cv::FILLED, cv::LINE_AA);

                if (std::isfinite(r.median))
                    cv::circle(
                        im, { x + 25,py(r.median) }, 9,
                        r.roi.color, cv::FILLED, cv::LINE_AA);
            }

            // Display the object name and number of valid blocks.
            int baseline = 0;

            cv::Size nameSize = cv::getTextSize(
                r.roi.name, cv::FONT_HERSHEY_SIMPLEX,
                .52, 1, &baseline);

            label(
                im, r.roi.name,
                { x - nameSize.width / 2,H - bottom + 34 },
                .52, ink);

            const std::string n = "n=" + std::to_string(r.valid);

            cv::Size nSize = cv::getTextSize(
                n, cv::FONT_HERSHEY_SIMPLEX,
                .46, 1, &baseline);

            label(
                im, n,
                { x - nSize.width / 2,H - bottom + 61 },
                .46, ink);
        }

        // Draw the legend or signed-error reference line.
        if (!errors) {
            cv::circle(
                im, { left + 10,H - 39 }, 7,
                cv::Scalar(100, 100, 100),
                cv::FILLED, cv::LINE_AA);

            label(
                im, "Measured",
                { left + 27,H - 34 }, .52, ink);

            cv::circle(
                im, { left + 195,H - 39 }, 7,
                cv::Scalar(0, 160, 240),
                cv::FILLED, cv::LINE_AA);

            label(
                im, "Estimated (object color)",
                { left + 212,H - 34 }, .52, ink);
        }
        else {
            cv::line(
                im, { left,py(0) }, { W - right,py(0) },
                ink, 2, cv::LINE_AA);

            label(
                im, "Error = estimated - measured",
                { left,H - 33 }, .52, ink);
        }

        if (!cv::imwrite((outDir / file).string(), im))
            throw std::runtime_error("Cannot save chart: " + file);
        };

    // Export both evaluation charts.
    save("distance_comparison.png", false);
    save("object_errors.png", true);
}


// Generates a side-by-side comparison of the reference image and depth map.
// The colorbar uses the same Turbo palette and metric normalization
// as the reconstructed depth map.
void drawDepthComparison(
    const fs::path& photo,
    const fs::path& depth,
    const fs::path& output)
{
    cv::Mat original = cv::imread(
        photo.string(), cv::IMREAD_COLOR);

    cv::Mat depthMap = cv::imread(
        depth.string(), cv::IMREAD_COLOR);

    if (original.empty() || depthMap.empty()) {
        std::cerr
            << "WARNING: comparison not generated. Missing photo or depth map: "
            << photo << " | " << depth << '\n';

        return;
    }

    // Metric calibration range and figure layout.
    const double minCm = 57.5, maxCm = 158.1;

    const int panelW = 900, panelH = 600,
        margin = 24, header = 70, footer = 20;

    const int legendW = 180;
    const int depthX = panelW + 2 * margin;

    // Preserve the discrete block colors using nearest-neighbor interpolation.
    cv::resize(
        original, original, cv::Size(panelW, panelH),
        0, 0, cv::INTER_AREA);

    cv::resize(
        depthMap, depthMap, cv::Size(panelW, panelH),
        0, 0, cv::INTER_NEAREST);

    cv::Mat canvas(
        header + panelH + footer,
        2 * panelW + 3 * margin + legendW,
        CV_8UC3, cv::Scalar(255, 255, 255));

    // Place the original image and reconstructed depth map.
    original.copyTo(canvas(cv::Rect(
        margin, header, panelW, panelH)));

    depthMap.copyTo(canvas(cv::Rect(
        depthX, header, panelW, panelH)));

    label(
        canvas, "Original focus-stack image",
        { margin,42 }, .8);

    label(
        canvas, "DfF depth map (calibrated)",
        { depthX,42 }, .8);

    // Generate the metric colorbar using OpenCV's Turbo palette.
    // Larger distances are displayed at the top.
    const int barX = depthX + panelW + 32,
        barY = header + 45;

    const int barW = 25, barH = 450;

    cv::Mat gray(barH, barW, CV_8UC1);

    for (int y = 0; y < barH; ++y) {
        const int level =
            cvRound(255.0 * (barH - 1 - y) / (barH - 1));

        gray.row(y).setTo(cv::Scalar(level));
    }

    cv::Mat turbo;

    cv::applyColorMap(gray, turbo, cv::COLORMAP_TURBO);

    turbo.copyTo(canvas(cv::Rect(
        barX, barY, barW, barH)));

    cv::rectangle(
        canvas, cv::Rect(barX, barY, barW, barH),
        cv::Scalar(70, 70, 70), 1);

    label(
        canvas, "Distance (cm)",
        { barX - 10,header + 24 }, .51);

    // Draw metric distance ticks along the colorbar.
    for (double d : {57.5, 75.0, 100.0, 125.0, 150.0, 158.1}) {
        const int y = barY +
            cvRound((maxCm - d) / (maxCm - minCm) * (barH - 1));

        cv::line(
            canvas, { barX + barW,y },
            { barX + barW + 7,y },
            cv::Scalar(65, 65, 65), 1, cv::LINE_AA);

        const std::string tick =
            fixedNumber(d, (d == 57.5 || d == 158.1) ? 1 : 0);

        label(
            canvas, tick,
            { barX + barW + 12,y + 5 }, .48);
    }

    // Explain colors that do not represent accepted metric distances.
    const int noteY = header + panelH - 56;

    cv::rectangle(
        canvas, cv::Rect(barX, noteY, 13, 13),
        cv::Scalar(0, 0, 0), cv::FILLED);

    label(
        canvas, "Invalid",
        { barX + 19,noteY + 12 }, .43);

    cv::rectangle(
        canvas, cv::Rect(barX, noteY + 23, 13, 13),
        cv::Scalar(110, 110, 110), cv::FILLED);

    label(
        canvas, "Out of range",
        { barX + 19,noteY + 35 }, .43);

    if (!cv::imwrite(output.string(), canvas))
        throw std::runtime_error("Cannot save depth comparison");
}


#include "controlled_experiment.h"


// Performs object-level evaluation and exports the corresponding results.
int evaluateScene(
    const fs::path& csv,
    const fs::path& photo,
    const fs::path& output,
    int testDataset){

    try {
        fs::create_directories(output);

        int cols = 0, rows = 0;

        auto blocks = loadBlocks(csv, cols, rows);

        // Select fixed evaluation ROIs for the chosen test dataset.
        // Coordinates are normalized using a 1488 x 992 preview.
        std::vector<ROI> rois;

        if (testDataset == 2)
        {
            rois = {
                {"Left bottle",65.0,102. / 1488,132. / 992,
                    315. / 1488,710. / 992,{255,160,55}},

                {"Calculator",93.0,851. / 1488,316. / 992,
                    1109. / 1488,725. / 992,{145,210,45}},

                {"Right bottle",114.5,1282. / 1488,222. / 992,
                    1450. / 1488,665. / 992,{60,210,255}},

                {"Card deck",128.0,496. / 1488,447. / 992,
                    719. / 1488,580. / 992,{60,160,255}}
            };
        }
        else if (testDataset == 3)
        {
            rois = {
                {"Spray 1",71.5,1160. / 1488,190. / 992,
                    1380. / 1488,920. / 992,{255,160,55}},

                {"Blue pen",83.5,830. / 1488,290. / 992,
                    875. / 1488,870. / 992,{145,210,45}},

                {"Spray 2",91.0,390. / 1488,310. / 992,
                    560. / 1488,840. / 992,{60,210,255}},

                {"Green pen",105.0,230. / 1488,365. / 992,
                    270. / 1488,810. / 992,{60,160,255}}
            };
        }
        else
        {
            throw std::runtime_error("Unknown test dataset");
        }

        std::vector<Result> results;

        // Create the object-level evaluation CSV.
        std::ofstream out(output / "object_evaluation.csv");

        if (!out)
            throw std::runtime_error("Cannot create output CSV");

        out << "Object,ActualCm,TotalBlocks,ValidBlocks,CoveragePercent,MedianEstimatedCm,MeanEstimatedCm,SdCm,MadCm,SignedErrorCm,AbsoluteErrorCm\n";

        out << std::setprecision(12);

        // Evaluate each object independently.
        for (const auto& r : rois) {
            Result e = evaluate(r, blocks, cols, rows);

            results.push_back(e);

            out << r.name << ','
                << r.actualCm << ','
                << e.total << ','
                << e.valid << ','
                << e.coverage << ','
                << e.median << ','
                << e.mean << ','
                << e.sd << ','
                << e.mad << ','
                << e.error << ','
                << std::abs(e.error) << '\n';

            std::cout << r.name << ": "
                << e.valid << "/" << e.total
                << " valid, median=" << e.median
                << " cm, error=" << e.error << " cm\n";
        }

        out.close();

        // Generate a binary mask of valid metric depth estimates.
        cv::Mat mask(rows, cols, CV_8UC1, cv::Scalar(0));

        for (const auto& b : blocks)
            if (b.valid)
                mask.at<uchar>(b.y, b.x) = 255;

        cv::imwrite(
            (output / "validity_mask.png").string(), mask);

        // Overlay the evaluation ROIs on the reference image.
        cv::Mat original = cv::imread(photo.string());

        if (original.empty()) {
            std::cerr
                << "WARNING: cannot load reference photo "
                << photo << "; ROI overlay not generated\n";
        }
        else {
            // Scale the normalized ROI coordinates to the source resolution.
            for (const auto& r : rois) {
                cv::Rect box(
                    cv::Point(
                        cvRound(r.x0 * original.cols),
                        cvRound(r.y0 * original.rows)),
                    cv::Point(
                        cvRound(r.x1 * original.cols),
                        cvRound(r.y1 * original.rows)));

                cv::rectangle(original, box, r.color, 3);

                cv::Point p(box.x, std::max(25, box.y - 9));

                label(
                    original,
                    r.name + " " +
                    std::to_string(r.actualCm) + " cm",
                    p, .6, r.color);
            }

            cv::imwrite(
                (output / "roi_visualization.png").string(),
                original);
        }

        // Generate the object-level evaluation charts.
        drawChart(results, output);

        // Use the original reconstructed depth map without recoloring.
        const fs::path depthMap =
            csv.parent_path() / "depth_map.png";

        drawDepthComparison(
            photo, depthMap,
            output / "photo_vs_depth_map.png");

        // Record evaluation settings and ROI coordinates for reproducibility.
        std::ofstream meta(output / "evaluation_parameters.txt");

        meta << "Charts: thin Hershey Simplex font; adaptive symmetric error axis.\n";
        meta << "Test dataset: " << testDataset << '\n';

        meta << "Input CSV: " << csv
            << "\nReference photo: " << photo
            << "\nBlock grid: " << cols << " x " << rows
            << "\nROI inclusion: block CENTER inside normalized rectangle"
            << "\nValid block: Valid==1 AND InCalibrationRange==1 AND finite positive DistanceCm"
            << "\nDistance estimate: median of valid block distances"
            << "\nSD: sample standard deviation (n-1); MAD: median absolute deviation (unscaled)"
            << "\nSigned error: estimated - actual"
            << "\nROIs are fixed and manually defined for evaluation; measured distances are from camera sensor.\n";

        for (const auto& r : rois)
            meta << r.name << " ROI: "
            << r.x0 << "," << r.y0 << ","
            << r.x1 << "," << r.y1 << "\n";

        std::cout << "Saved evaluation to " << output << '\n';

        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';

        return 1;
    }
}