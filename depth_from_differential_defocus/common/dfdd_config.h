#pragma once

namespace dfdd_config
{
    // Focus-stack indices used for the final DfDD image pair.
    // These are zero-based indices in the numerically sorted image vector.
    inline constexpr int kMinusIndex = 43;
    inline constexpr int kPlusIndex = 44;

    // Core DfDD processing parameters.
    inline constexpr int kGaussianKernelSize = 25;
    inline constexpr float kNumericalLaplacianThreshold = 1e-4f;
    inline constexpr double kFlatFraction = 0.15;
    inline constexpr double kKSigma = 2.5;

    // Calibration ROI used for the planar target.
    inline constexpr double kCalibrationRoiWidthFraction = 0.80;
    inline constexpr double kCalibrationRoiHeightFraction = 0.80;

    // Final metric calibration used in the report.
    // z_mm = a / (b + r)
    inline constexpr double kCalibrationA = 40774.842066;
    inline constexpr double kCalibrationB = 49.517546;

    // Experimentally established DfDD working range.
    inline constexpr double kMinDepthMm = 679.0;
    inline constexpr double kMaxDepthMm = 1079.0;
}
