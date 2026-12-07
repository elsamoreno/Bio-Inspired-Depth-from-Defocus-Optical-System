#pragma once

#include <iostream>

#ifdef EOSMAN_HAVE_OPENCV
#include "CalibrationCore.h"
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace calibration {
inline FrameScore frameTenengrad(const fs::path& path, bool central)
{
    const cv::Mat gray = cv::imread(path.string(), cv::IMREAD_GRAYSCALE);
    if (gray.empty())
        throw std::runtime_error("Cannot decode image: " + path.string());

    // Same mean squared Sobel energy as the ROI-based Tenengrad metric.
    // Reuse a single gradient buffer rather than allocating three 24 MP matrices.
    const auto r=central?centerRect(gray.cols,gray.rows):CenterRect{0,0,gray.cols,gray.rows};
    const cv::Mat region=gray(cv::Rect(r.x,r.y,r.w,r.h));
    cv::Mat gradient;
    cv::Sobel(region, gradient, CV_64F, 1, 0, 3);
    double energy = cv::norm(gradient, cv::NORM_L2SQR);
    cv::Sobel(region, gradient, CV_64F, 0, 1, 3);
    energy += cv::norm(gradient, cv::NORM_L2SQR);
    return {energy / static_cast<double>(region.total()), gray.cols, gray.rows};
}
}
#endif

inline int runDistanceCalibration()
{
#ifdef EOSMAN_HAVE_OPENCV
    const std::filesystem::path root = std::filesystem::path("data") / "calibration";
    if (!std::filesystem::is_directory(root)) {
        std::cerr << "Missing data/calibration directory. Copy known-distance run folders there.\n";
        return 1;
    }
    std::cout << "Calibration ROI (1=central third, 2=full-frame legacy): ";
    int choice=0;
    if(!(std::cin>>choice)||(choice!=1&&choice!=2)) throw std::runtime_error("Invalid calibration ROI choice");
    const bool central=choice==1;
    std::cout << "\n--- Generate distance calibration ---\n"
              << (central?"Central-third":"Full-frame") << " full-resolution Tenengrad; no manual ROI or camera connection.\n";
    return calibration::calibrate(root, root / "results", [central](const auto& path){return calibration::frameTenengrad(path,central);},central);
#else
    std::cerr << "Distance calibration requires OpenCV. Reconfigure EOSMAN with EOSMAN_ENABLE_OPENCV_AUTO=ON.\n";
    return 1;
#endif
}
