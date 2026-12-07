#pragma once
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using CalibrationPoints = std::vector<std::pair<double,double>>;

// Fit 1/z = a + b*k, unweighted least squares in reciprocal distance.
struct ReciprocalDistanceModel {
    double a = 0, b = 0;
    double estimate(double k) const {
        const double inv = a + b*k;
        if (!std::isfinite(inv) || inv <= 0)
            throw std::runtime_error("Invalid reciprocal-distance prediction");
        return 1.0 / inv;
    }
};
inline ReciprocalDistanceModel fitReciprocalDistance(const CalibrationPoints& points) {
    if (points.size() < 2) throw std::runtime_error("Need at least two calibration points");
    double meanK=0, meanInv=0;
    for (auto [k,z]:points) {
        if (!std::isfinite(k) || !std::isfinite(z) || z<=0)
            throw std::runtime_error("Invalid calibration point");
        meanK+=k; meanInv+=1.0/z;
    }
    meanK/=points.size(); meanInv/=points.size();
    double variance=0, covariance=0;
    for(auto [k,z]:points) {
        variance+=(k-meanK)*(k-meanK);
        covariance+=(k-meanK)*(1.0/z-meanInv);
    }
    if (variance<=0) throw std::runtime_error("No variation in calibration counters");
    const double b=covariance/variance;
    const ReciprocalDistanceModel model{meanInv-b*meanK,b};
    if (!std::isfinite(model.a) || !std::isfinite(model.b) || model.b>=0)
        throw std::runtime_error("Reciprocal calibration must increase with focus counter");
    model.estimate(points.front().first);
    model.estimate(points.back().first);
    return model;
}

class DistanceCalibration {
public:
    explicit DistanceCalibration(const std::filesystem::path& path) {
        std::ifstream in(path);
        std::string line;
        if (!std::getline(in, line)) throw std::runtime_error("Cannot read calibration CSV");
        stripCR(line);
        if (line != "medium_counter,distance_mm") throw std::runtime_error("Unexpected calibration CSV header");
        while (std::getline(in, line)) {
            stripCR(line);
            if (line.empty()) continue;
            const auto comma = line.find(',');
            if (comma == std::string::npos || line.find(',',comma+1) != std::string::npos)
                throw std::runtime_error("Invalid calibration row");
            const double k = number(line.substr(0,comma));
            const double z = number(line.substr(comma+1));
            if (k < 0 || k > 61 || z <= 0 || (!points_.empty() &&
                (k <= points_.back().first || z <= points_.back().second)))
                throw std::runtime_error("Calibration must be strictly increasing and within scan protocol");
            points_.emplace_back(k,z);
        }
        if (points_.size()<2) throw std::runtime_error("Need at least two calibration points");
        reciprocal_=fitReciprocalDistance(points_);
    }
    double minCounter() const { return points_.front().first; }
    double maxCounter() const { return points_.back().first; }
    double minDistance() const { return points_.front().second; }
    double maxDistance() const { return points_.back().second; }
    const ReciprocalDistanceModel& reciprocalModel() const { return reciprocal_; }
    bool contains(double k) const { return std::isfinite(k) && k>=minCounter() && k<=maxCounter(); }
    double estimate(double k) const {
        checkRange(k);
        for (std::size_t i=1;i<points_.size();++i) {
            const auto [a,z0]=points_[i-1];
            const auto [b,z1]=points_[i];
            if (k<=b) return z0+(k-a)*(z1-z0)/(b-a);
        }
        throw std::logic_error("No calibration interval found");
    }
    double estimateReciprocal(double k) const { checkRange(k); return reciprocal_.estimate(k); }
private:
    void checkRange(double k) const {
        if (!contains(k)) throw std::out_of_range("Focus counter outside calibrated range; no distance estimate");
    }
    static void stripCR(std::string& s) { if (!s.empty() && s.back()=='\r') s.pop_back(); }
    static double number(const std::string& s) {
        std::size_t n=0;
        double d=std::stod(s,&n);
        if (n!=s.size() || !std::isfinite(d)) throw std::runtime_error("Invalid calibration number");
        return d;
    }
    CalibrationPoints points_;
    ReciprocalDistanceModel reciprocal_;
};
