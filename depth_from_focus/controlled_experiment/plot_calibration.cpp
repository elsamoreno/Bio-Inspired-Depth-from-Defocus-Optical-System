// Calibration figures for the controlled Depth-from-Focus experiment.
// Generates the fitted calibration curve, LOOCV predictions
// and signed prediction errors using C++17 and OpenCV 4.

#include <opencv2/opencv.hpp>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <iomanip>

namespace fs = std::filesystem;


// Stores a calibration sample and its fitted and LOOCV predictions.
struct Sample {
    double measured, index, fit, fitErr, cvPred, cvErr;
};


// Splits a CSV row into individual fields.
static std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> v;
    std::stringstream ss(s);
    std::string x;

    while (std::getline(ss, x, ','))
        v.push_back(x);

    return v;
}


// Loads calibration predictions and sorts them by measured distance.
static std::vector<Sample> readPredictions(const fs::path& p) {
    std::ifstream in(p);

    if (!in)
        throw std::runtime_error("Cannot open: " + p.string());

    std::string line;
    std::getline(in, line);

    std::vector<Sample> rows;

    while (std::getline(in, line)) {
        if (line.empty())
            continue;

        auto c = split(line);

        if (c.size() != 6)
            throw std::runtime_error(
                "Expected six columns in: " + p.string());

        Sample r{
            std::stod(c[0]),
            std::stod(c[1]),
            std::stod(c[2]),
            std::stod(c[3]),
            std::stod(c[4]),
            std::stod(c[5])
        };

        rows.push_back(r);
    }

    if (rows.size() < 3)
        throw std::runtime_error("Not enough calibration samples");

    std::sort(
        rows.begin(), rows.end(),
        [](const Sample& a, const Sample& b) {
            return a.measured < b.measured;
        });

    return rows;
}


// Loads the coefficients of the inverse-distance calibration model.
static std::pair<double, double> readModel(const fs::path& p) {
    std::ifstream in(p);

    if (!in)
        throw std::runtime_error("Cannot open: " + p.string());

    std::string line;
    std::getline(in, line);

    if (!std::getline(in, line))
        throw std::runtime_error("Empty model CSV");

    auto c = split(line);

    if (c.size() < 3 || c[0] != "inverse_distance_linear")
        throw std::runtime_error("Unexpected calibration model CSV");

    return { std::stod(c[1]), std::stod(c[2]) };
}


// Figure dimensions and plot margins in pixels.
static constexpr int W = 1400, H = 850,
L = 165, R = 65, T = 115, B = 165;


// Visualization colors in OpenCV BGR format.
static const cv::Scalar
INK(65, 65, 65),
GRID(222, 222, 222),
BLUE(215, 118, 44),
ORANGE(42, 145, 245),
WHITE(255, 255, 255);


// Draws anti-aliased text on a figure.
static void label(
    cv::Mat& im,
    const std::string& s,
    cv::Point p,
    double scale = 0.65,
    cv::Scalar col = INK,
    int thick = 1)
{
    cv::putText(
        im, s, p, cv::FONT_HERSHEY_SIMPLEX,
        scale, col, thick, cv::LINE_AA);
}


// Formats a numerical value with a fixed number of decimal places.
static std::string fmt(double x, int digits = 1) {
    std::ostringstream ss;

    ss << std::fixed << std::setprecision(digits) << x;

    return ss.str();
}


// Defines the numerical axis limits and coordinate transformation.
struct Axes {
    double xmin, xmax, ymin, ymax;

    // Converts plot coordinates into image pixel coordinates.
    cv::Point at(double x, double y) const {
        return cv::Point(
            L + cvRound(
                (x - xmin) / (xmax - xmin) * (W - L - R)),
            H - B - cvRound(
                (y - ymin) / (ymax - ymin) * (H - T - B)));
    }
};


// Creates a common figure layout with axes, grid lines and labels.
static cv::Mat base(
    const std::string& title,
    const std::string& xLabel,
    const std::string& yLabel,
    const Axes& a,
    double dx,
    double dy)
{
    cv::Mat im(H, W, CV_8UC3, WHITE);

    label(im, title, { L, 55 }, 0.90, INK, 1);

    // Draw horizontal grid lines and vertical-axis tick labels.
    for (double y = std::ceil(a.ymin / dy) * dy;
        y <= a.ymax + 1e-8; y += dy)
    {
        int py = a.at(a.xmin, y).y;

        cv::line(
            im, { L, py }, { W - R, py },
            GRID, 1, cv::LINE_AA);

        std::string txt = fmt(y, (dy < 1 ? 1 : 0));

        int tw = cv::getTextSize(
            txt, cv::FONT_HERSHEY_SIMPLEX,
            .57, 1, nullptr).width;

        label(im, txt, { L - 18 - tw, py + 6 }, .57);
    }

    // Draw horizontal-axis tick labels.
    for (double x = std::ceil(a.xmin / dx) * dx;
        x <= a.xmax + 1e-8; x += dx)
    {
        int px = a.at(x, a.ymin).x;

        label(
            im, fmt(x, dx < 1 ? 1 : 0),
            { px - 18, H - B + 34 }, .57);
    }

    // Draw the plot axes.
    cv::line(
        im, { L, T }, { L, H - B },
        INK, 2, cv::LINE_AA);

    cv::line(
        im, { L, H - B }, { W - R, H - B },
        INK, 2, cv::LINE_AA);

    // Center the horizontal-axis title.
    int tw = cv::getTextSize(
        xLabel, cv::FONT_HERSHEY_SIMPLEX,
        .68, 1, nullptr).width;

    label(im, xLabel, { (W - tw) / 2, H - 50 }, .68);

    // Generate the vertical-axis title using a rotated image patch.
    cv::Mat patch(55, 550, CV_8UC3, WHITE);

    label(patch, yLabel, { 12, 35 }, .68);

    cv::Mat rotated;

    cv::rotate(
        patch, rotated,
        cv::ROTATE_90_COUNTERCLOCKWISE);

    rotated.copyTo(im(cv::Rect(
        24, (H - rotated.rows) / 2,
        rotated.cols, rotated.rows)));

    return im;
}


// Draws a calibration sample or prediction marker.
static void point(
    cv::Mat& im,
    cv::Point p,
    cv::Scalar color,
    int rad = 7)
{
    cv::circle(
        im, p, rad, color,
        cv::FILLED, cv::LINE_AA);
}


#include "controlled_experiment.h"


// Generates calibration and cross-validation figures
// from the previously exported calibration results.
int plotCalibration(const fs::path& root) {
    try {
        const fs::path out = root / "figures";

        fs::create_directories(out);

        auto data = readPredictions(
            root / "calibration_predictions.csv");

        auto [a, b] = readModel(
            root / "calibration_model.csv");


        // Figure 1: Refined focus index versus measured distance.
        {
            Axes ax{ 55, 162, 36, 51 };

            cv::Mat im = base(
                "DfF calibration: focus index vs distance",
                "Measured distance (cm)",
                "Refined focus index",
                ax, 20, 2);

            cv::Point prev;
            bool have = false;

            // Sample the fitted inverse-distance model:
            // index = (1 / distance - a) / b.
            for (int k = 0; k <= 600; k++) {
                double d =
                    ax.xmin + (ax.xmax - ax.xmin) * k / 600.0;

                double idx = (1.0 / d - a) / b;

                // Skip model values outside the displayed axis range.
                if (idx < ax.ymin || idx > ax.ymax) {
                    have = false;
                    continue;
                }

                cv::Point p = ax.at(d, idx);

                if (have)
                    cv::line(
                        im, prev, p, ORANGE,
                        2, cv::LINE_AA);

                prev = p;
                have = true;
            }

            // Overlay the experimental calibration samples.
            for (const auto& s : data)
                point(im, ax.at(s.measured, s.index), BLUE);

            label(
                im,
                "Blue: calibration samples     Orange: fitted inverse-distance model",
                { L, H - 94 }, .56);

            cv::imwrite(
                (out / "calibration_curve.png").string(), im);
        }


        // Figure 2: LOOCV predictions versus measured distances.
        {
            Axes ax{ 50, 165, 50, 165 };

            cv::Mat im = base(
                "DfF calibration: measured vs LOOCV predicted",
                "Measured distance (cm)",
                "LOOCV predicted distance (cm)",
                ax, 20, 20);

            // Draw the ideal prediction line, y = x.
            cv::line(
                im, ax.at(50, 50), ax.at(165, 165),
                cv::Scalar(145, 145, 145),
                2, cv::LINE_AA);

            // Overlay the leave-one-out predictions.
            for (const auto& s : data)
                point(im, ax.at(s.measured, s.cvPred), BLUE);

            label(
                im,
                "Grey: ideal prediction (y = x)     Blue: leave-one-out prediction",
                { L, H - 94 }, .56);

            cv::imwrite(
                (out / "calibration_predictions.png").string(), im);
        }


        // Figure 3: Signed LOOCV errors versus measured distance.
        {
            Axes ax{ 50, 165, -6, 6 };

            cv::Mat im = base(
                "DfF calibration: leave-one-out errors",
                "Measured distance (cm)",
                "LOOCV signed error (cm)",
                ax, 20, 2);

            // Draw the zero-error reference line.
            cv::line(
                im, ax.at(ax.xmin, 0), ax.at(ax.xmax, 0),
                INK, 2, cv::LINE_AA);

            // Draw signed-error bars and numerical labels.
            for (const auto& s : data) {
                int x = ax.at(s.measured, 0).x;
                int y0 = ax.at(s.measured, 0).y;
                int y1 = ax.at(s.measured, s.cvErr).y;

                cv::rectangle(
                    im,
                    cv::Rect(
                        x - 17,
                        std::min(y0, y1),
                        34,
                        std::max(1, std::abs(y1 - y0))),
                    s.cvErr >= 0 ? ORANGE : BLUE,
                    cv::FILLED);

                std::string t =
                    (s.cvErr > 0 ? "+" : "") + fmt(s.cvErr, 2);

                label(
                    im, t,
                    { x - 25, y1 + (s.cvErr >= 0 ? -11 : 24) },
                    .47);
            }

            label(
                im,
                "Error = LOOCV predicted - measured",
                { L, H - 94 }, .56);

            cv::imwrite(
                (out / "calibration_loocv_errors.png").string(), im);
        }


        // Accumulate absolute and squared LOOCV errors.
        double absSum = 0, sqSum = 0;

        for (const auto& s : data) {
            absSum += std::abs(s.cvErr);
            sqSum += s.cvErr * s.cvErr;
        }

        // Report the fitted model and cross-validation metrics.
        std::cout << std::fixed << std::setprecision(4)
            << "Calibration model: d = 1 / ("
            << a << " + (" << b << ") * index)\n"
            << "LOOCV MAE: " << absSum / data.size()
            << " cm; RMSE: " << std::sqrt(sqSum / data.size())
            << " cm\n"
            << "Saved 3 figures in: " << out.string() << "\n";

        return 0;
    }
    catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';

        return 1;
    }
}