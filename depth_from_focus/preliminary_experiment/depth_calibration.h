#pragma once
#include <opencv2/opencv.hpp>
#include <string>

// Parameters of the inverse-distance calibration model:

// 1 / d = a + b * i

// d: metric depth in centimeters.
// i: refined focus index.
// a, b: calibration coefficients.
// i1, i2: lower and upper calibrated focus indices.
// blockSize: block size used during calibration.
struct CalibrationModel { double a, b, i1, i2; int blockSize; };

// Manually select the checkerboard regions and save their pixel coordinates.
void selectCheckerboardROIs(const std::string& root, const std::string& out);

// Estimate the external calibration model from the two checkerboard stacks.
CalibrationModel calibrateCheckerboard(const std::string& root, const std::string& out, int blockSize = 50);

// Load a previously saved external calibration model.
CalibrationModel loadCalibration(const std::string& out);

// Convenience function for processing a scene using external calibration.
void calibrateDepthMap(const std::string& folder, const std::string& out, const CalibrationModel& model);

// Process the scene using internal calibration, external calibration,
// or both, while sharing the same refined focus-index estimation pipeline.
void processScene(const std::string& folder, const std::string& out,
    int blockSize, bool internal, const CalibrationModel* external = nullptr);
