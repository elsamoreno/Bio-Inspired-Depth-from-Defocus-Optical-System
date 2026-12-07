
#pragma once

#include <filesystem>
#include <string>


// Direction of lens movement
enum class FocusDirection {
    Near,
    Far
};

// Size of lens movement
enum class FocusStepSize {
    Small,
    Medium,
    Large
};

// Result of an image capture
enum class CaptureStatus {
    Simulated,
    Saved,
    Failed
};

struct CaptureResult {
    CaptureStatus status;
    std::filesystem::path savedFile;
    std::string error;
};

// Common interface for all camera implementations
class ICamera {
public:
    virtual ~ICamera() = default;

    // Move focus by a requested number of commands
    virtual void moveFocus(
        FocusDirection direction,
        FocusStepSize size,
        int movements
    ) = 0;

    // Capture an image and return its result
    virtual CaptureResult capture(
        int imageIndex,
        const std::filesystem::path& outputDirectory
    ) = 0;
};
