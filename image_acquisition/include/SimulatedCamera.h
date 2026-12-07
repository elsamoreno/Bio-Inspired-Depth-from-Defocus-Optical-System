
#pragma once

#include <iostream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "ICamera.h"

class SimulatedCamera : public ICamera {
public:

    // Simulate focus movements
    void moveFocus(
        FocusDirection direction,
        FocusStepSize size,
        int movements = 1
    ) override
    {
        if (movements <= 0) {
            throw std::invalid_argument(
                "Movements must be positive"
            );
        }

        // Near decreases the counter; far increases it.
        int change =
            (direction == FocusDirection::Far)
            ? movements : -movements;

        switch (size)
        {
            case FocusStepSize::Small:
                smallPosition += change;
                break;

            case FocusStepSize::Medium:
                mediumPosition += change;
                break;

            case FocusStepSize::Large:
                largePosition += change;
                break;
        }

        std::cout << "[SIM] Focus moved "
                  << movements << " commands, "
                  << (direction == FocusDirection::Far
                      ? "far" : "near")
                  << "\n";
    }

    // Simulate an image capture
    CaptureResult capture(
        int imageIndex,
        const std::filesystem::path& outputDirectory
    ) override
    {
        (void)outputDirectory;

        std::ostringstream filename;

        filename << "focus_"
                 << std::setw(3)
                 << std::setfill('0')
                 << imageIndex
                 << ".jpg";

        std::cout << "[SIM] Capture: "
                  << filename.str()
                  << " (no image saved)\n";

        return {
            CaptureStatus::Simulated,
            {},
            ""
        };
    }

    // Relative focus counters
    int getSmallPosition() const {
        return smallPosition;
    }

    int getMediumPosition() const {
        return mediumPosition;
    }

    int getLargePosition() const {
        return largePosition;
    }

    // Display current counters
    void printPosition() const
    {
        std::cout << "\nRelative focus counters:\n";

        std::cout << "Small:  "
                  << smallPosition << "\n";

        std::cout << "Medium: "
                  << mediumPosition << "\n";

        std::cout << "Large:  "
                  << largePosition << "\n";
    }

private:
    int smallPosition = 0;
    int mediumPosition = 0;
    int largePosition = 0;
};
