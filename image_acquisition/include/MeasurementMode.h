#pragma once
#include "DistanceCalibration.h"
#include "CenterROI.h"
#include "FocusPeakInterpolation.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

// Only offer completed calibrations generated using the same fractional
// estimator and capture protocol. Older integer-only tables aren't compatible.
inline std::filesystem::path chooseMeasurementCalibration(bool central=false)
{
    namespace fs = std::filesystem;
    const fs::path root = fs::path("data") / "calibration" / "results";
    std::vector<fs::path> choices;
    if (fs::is_directory(root)) {
        for (const auto& entry : fs::directory_iterator(root)) {
            if (!entry.is_directory()) continue;
            const auto path = entry.path() / "calibration.csv";
            std::ifstream metadata(entry.path() / "calibration_model.txt");
            std::string line;
            bool fractional=false, metric=false, protocol=false;
            std::string roiMode="full_frame";
            while (std::getline(metadata,line)) {
                if (!line.empty() && line.back()=='\r') line.pop_back();
                if(line.rfind("roi_mode=",0)==0) roiMode=line.substr(9);
                fractional |= line=="peak_method=log_quadratic_3point";
                metric |= line=="sharpness_metric=tenengrad_sobel_3x3_mean_squared";
                protocol |= line=="protocol=12_large_near_61_medium_far_500_500ms";
            }
            if (roiMode!=(central?centerROIProtocol:"full_frame") || !fractional || !metric || !protocol || !fs::is_regular_file(path)) continue;
            try { DistanceCalibration check(path); choices.push_back(path); }
            catch (const std::exception& e) {
                std::cerr << "Ignoring invalid calibration " << path.string() << ": " << e.what() << '\n';
            }
        }
    }
    if (choices.empty()) throw std::runtime_error(central?"No central ROI calibration found. Run option 3, then choose central third.":"No compatible full-frame calibration found. Run option 3, then choose full-frame.");
    std::sort(choices.begin(),choices.end());
    std::cout << "\nAvailable "<<(central?"central ROI":"full-frame")<<" distance calibrations:\n";
    for (std::size_t i=0;i<choices.size();++i) {
        DistanceCalibration c(choices[i]);
        std::cout << i+1 << ": " << choices[i].parent_path().filename().string()
                  << " (" << c.minDistance() << "-" << c.maxDistance() << " mm)\n";
    }
    if (choices.size()==1) return choices.front();
    int choice=0;
    std::cout << "Select calibration: ";
    if (!(std::cin>>choice) || choice<1 || static_cast<std::size_t>(choice)>choices.size())
        throw std::runtime_error("Invalid calibration choice");
    return choices[choice-1];
}

// A central calibration is only valid at its recorded image resolution.
inline void checkCenterCalibrationResolution(const std::filesystem::path& table,int w,int h)
{
    std::ifstream in(table.parent_path()/"calibration_model.txt");
    int cw=0,ch=0; std::string line;
    while(std::getline(in,line)) {
        if(!line.empty()&&line.back()=='\r') line.pop_back();
        if(line.rfind("image_width=",0)==0) cw=std::stoi(line.substr(12));
        if(line.rfind("image_height=",0)==0) ch=std::stoi(line.substr(13));
    }
    if(cw<=0||ch<=0||cw!=w||ch!=h) throw std::runtime_error("Image resolution does not match central ROI calibration");
}

// Capture order is explicitly checked. Never interpolate a return/verification
// sample or a coarse/fine sample on a different step-size grid.
struct MediumPeak {
    int counter;
    double fractional;
};
inline MediumPeak estimateMediumPeak(const std::vector<std::pair<int,double>>& scores)
{
    if (scores.size()<3) throw std::runtime_error("Need at least three forward medium samples");
    std::size_t best=0;
    for (std::size_t i=0;i<scores.size();++i) {
        if (scores[i].first!=static_cast<int>(i) || !std::isfinite(scores[i].second) || scores[i].second<0)
            throw std::runtime_error("Invalid/non-contiguous forward medium scan");
        if (scores[i].second>scores[best].second) best=i;
    }
    if (best==0 || best+1>=scores.size()) throw std::runtime_error("Peak at scan boundary");
    for (std::size_t i=0;i<scores.size();++i)
        if (i!=best && scores[i].second==scores[best].second)
            throw std::runtime_error("Tied maximum sharpness scores");
    return {scores[best].first,interpolateLogFocusPeak(scores[best].first,
        scores[best-1].second,scores[best].second,scores[best+1].second)};
}
