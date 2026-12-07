#pragma once

// OpenCV is an optional dependency. Fixed-range scans and automatic
// simulations build and run even when OpenCV is not installed.
#ifdef EOSMAN_HAVE_OPENCV

#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "CenterROI.h"
#include <algorithm>
#include <filesystem>
#include <stdexcept>

class SharpnessROI
{
public:
    void chooseFromImage(const std::filesystem::path& imagePath)
    {
        const cv::Mat image = cv::imread(imagePath.string(), cv::IMREAD_COLOR);
        if (image.empty())
        {
            throw std::runtime_error("Cannot open image for ROI selection: " +
                                     imagePath.string());
        }

        imageWidth_=image.cols; imageHeight_=image.rows;

        // Fit high-resolution DSLR images on a typical laptop display.
        const double scale = (std::min)({
            1.0, 1280.0 / image.cols, 800.0 / image.rows
        });
        cv::Mat preview;
        cv::resize(image, preview, {}, scale, scale, cv::INTER_AREA);

        const std::string window = "EOSMAN: select ROI, press Enter";
        const cv::Rect selected = cv::selectROI(window, preview, false, false);
        cv::destroyWindow(window);

        if (selected.width <= 0 || selected.height <= 0)
        {
            throw std::runtime_error("ROI selection cancelled or empty.");
        }

        roi_ = cv::Rect(
            static_cast<int>(selected.x / scale),
            static_cast<int>(selected.y / scale),
            (std::max)(1, static_cast<int>(selected.width / scale)),
            (std::max)(1, static_cast<int>(selected.height / scale))
        ) & cv::Rect(0, 0, image.cols, image.rows);

        if (roi_.width < 8 || roi_.height < 8)
        {
            throw std::runtime_error("ROI must be at least 8 by 8 pixels.");
        }
    }

    void chooseCenterFromImage(const std::filesystem::path& path)
    {
        const cv::Mat image=cv::imread(path.string(),cv::IMREAD_GRAYSCALE);
        if(image.empty()) throw std::runtime_error("Cannot decode central ROI image: "+path.string());
        imageWidth_=image.cols; imageHeight_=image.rows;
        const auto r=centerRect(image.cols,image.rows);
        roi_=cv::Rect(r.x,r.y,r.w,r.h);
    }

    int imageWidth() const { return imageWidth_; }
    int imageHeight() const { return imageHeight_; }

    double score(const std::filesystem::path& imagePath) const
    {
        const cv::Mat image = cv::imread(imagePath.string(), cv::IMREAD_GRAYSCALE);
        if (image.empty() || image.cols!=imageWidth_ || image.rows!=imageHeight_ ||
            (roi_ & cv::Rect(0, 0, image.cols, image.rows)) != roi_)
        {
            throw std::runtime_error("Image missing or ROI outside image: " +
                                     imagePath.string());
        }


    cv::Mat gray = image(roi_);

        // Identical Sobel-energy metric to calibration, including crop boundaries.
        cv::Mat gradient;
        cv::Sobel(gray, gradient, CV_64F, 1, 0, 3);
        double energy=cv::norm(gradient, cv::NORM_L2SQR);
        cv::Sobel(gray, gradient, CV_64F, 0, 1, 3);
        energy+=cv::norm(gradient, cv::NORM_L2SQR);
        return energy/static_cast<double>(gray.total());

    }

    int x() const { return roi_.x; }
    int y() const { return roi_.y; }
    int width() const { return roi_.width; }
    int height() const { return roi_.height; }

private:
    cv::Rect roi_{};
    int imageWidth_=0, imageHeight_=0;
};

#endif
