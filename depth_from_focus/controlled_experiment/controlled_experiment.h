#pragma once
#include <filesystem>

namespace fs = std::filesystem;

// Configuration parameters for the controlled experiment.
struct Config
{
    fs::path base;           // Base directory of the experiment.
    int blockSize = 25;      // Square block size in pixels.
    double texture = 750, confidence = .15; // Validity thresholds.
    int testDataset = 2;
};


// Performs calibration and generates integer and refined depth models.
void calibrate(const Config& c);

// Estimates scene depth and records computational performance.
void estimate(const Config& c, int runs, bool warmup);

// Evaluates object-level depth accuracy and generates evaluation figures.
int evaluateScene(const fs::path& csv, const fs::path& photo, const fs::path& output, int testDataset);

// Generates calibration and leave-one-out cross-validation figures.
int plotCalibration(const fs::path& root);