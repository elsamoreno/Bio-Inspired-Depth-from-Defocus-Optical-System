#pragma once

#include "ICamera.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

// Camera-independent search. The callbacks are responsible for moving the
// lens, capturing the JPEG, computing a score, and logging every sample.
// This lets us test the controller without a Canon camera or OpenCV.
struct FocusSearchSample
{
    int imageIndex = -1;
    double score = 0.0;
};

struct FocusSearchLimits
{
    int largeSteps = 0;
    int mediumSteps = 61;
    int smallSteps = 0;
};

struct FocusSearchResult
{
    FocusSearchSample mediumBest;
    int captures = 0;
    FocusSearchSample finalBest;
    FocusStepSize finalStep = FocusStepSize::Small;
    int stepsPastFinalBest = 0;
    bool finalPassBracketed = false;
};

// A single forward scan avoids direction reversals after initial zeroing.
// Multi-stage searches would require a reverse move and are not supported.
template <typename Move, typename CaptureAndScore>
FocusSearchResult runAdaptiveFocusSearch(
    const FocusSearchSample& initial,
    const FocusSearchLimits& limits,
    Move move,
    CaptureAndScore captureAndScore)
{
    if (limits.largeSteps != 0 || limits.smallSteps != 0 ||
        limits.mediumSteps <= 0)
        throw std::invalid_argument("Forward-only search requires a positive medium budget and zero large/small budgets.");
    if (!std::isfinite(initial.score) || initial.score < 0)
        throw std::invalid_argument("Invalid initial sharpness score.");

    constexpr int requiredDeclines = 2;
    constexpr double meaningfulDecline = 0.5;
    FocusSearchResult output;
    output.captures = 1;
    output.finalBest = initial;
    output.finalStep = FocusStepSize::Medium;
    int bestPosition = 0;
    int declines = 0;
    for (int i = 1; i <= limits.mediumSteps; ++i)
    {
        move(FocusDirection::Far, FocusStepSize::Medium, 1);
        const auto sample = captureAndScore("medium", FocusStepSize::Medium);
        if (!std::isfinite(sample.score) || sample.score < 0)
            throw std::runtime_error("Sharpness score is not finite/nonnegative.");
        ++output.captures;
        if (sample.score > output.finalBest.score)
        {
            output.finalBest = sample;
            bestPosition = i;
            declines = 0;
        }
        else if (output.finalBest.score > 0 &&
                 sample.score < output.finalBest.score * (1.0 - meaningfulDecline))
            ++declines;
        else
            declines = 0;
        output.stepsPastFinalBest = i - bestPosition;
        if (declines >= requiredDeclines)
        {
            // A maximum at the initial frame has no left neighbour.
            output.finalPassBracketed = bestPosition > 0;
            break;
        }
    }
    output.mediumBest = output.finalBest;
    return output;
}
