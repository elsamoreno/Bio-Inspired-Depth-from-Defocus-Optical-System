#pragma once
#include <cmath>
#include <stdexcept>

// Fit a parabola to log(Tenengrad) at three consecutive, forward
// medium-step positions. Return a fractional commanded counter, NOT a
// physically measured lens position. Never extrapolate a non-local peak.
inline double interpolateLogFocusPeak(double k, double left,
                                     double center, double right)
{
    if (!std::isfinite(k) || !std::isfinite(left) ||
        !std::isfinite(center) || !std::isfinite(right) ||
        left <= 0 || center <= 0 || right <= 0 ||
        center <= left || center <= right)
        throw std::runtime_error("Sub-step peak needs three positive scores with a strict local maximum");
    const double a = std::log(left) - std::log(center);
    const double b = std::log(right) - std::log(center);
    const double denominator = 2.0 * (a + b);
    if (!std::isfinite(denominator) || denominator >= 0)
        throw std::runtime_error("Invalid log-peak curvature");
    const double offset = (a - b) / denominator;
    if (!std::isfinite(offset) || std::abs(offset) > 0.5)
        throw std::runtime_error("Sub-step peak outside neighbouring samples");
    return k + offset;
}
