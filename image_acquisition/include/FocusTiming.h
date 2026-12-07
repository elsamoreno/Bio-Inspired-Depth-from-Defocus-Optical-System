
#pragma once

#include <chrono>
#include <thread>
#include <stdexcept>

#include "ICamera.h"

struct FocusTiming {
    int commandIntervalMs = 1000;
    int settleMs = 1000;
};

inline void pauseMs(int milliseconds, bool enabled)
{
    if (enabled && milliseconds > 0) {
        std::this_thread::sleep_for(
            std::chrono::milliseconds(milliseconds)
        );
    }
}

inline void performFocusMovements(
    ICamera& camera,
    FocusDirection direction,
    FocusStepSize size,
    int movements,
    const FocusTiming& timing,
    bool applyDelays)
{
    if (movements < 0) {
        throw std::invalid_argument(
            "Movements cannot be negative"
        );
    }

    if (movements == 0) {
        return;
    }

    for (int i = 0; i < movements; ++i)
    {
        camera.moveFocus(direction, size, 1);

        // Delay between individual focus commands
        if (i < movements - 1) {
            pauseMs(
                timing.commandIntervalMs,
                applyDelays
            );
        }
    }

    // Wait for focusing to settle before capture
    pauseMs(timing.settleMs, applyDelays);
}
