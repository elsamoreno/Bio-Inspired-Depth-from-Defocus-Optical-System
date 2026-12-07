
#pragma once

#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include "ICamera.h"


inline std::string csvEscape(const std::string& value)
{
    std::string result = "\"";

    for (char c : value) {
        if (c == '"') {
            result += "\"\"";
        } else {
            result += c;
        }
    }

    result += '"';
    return result;
}

class RunLogger {
public:
    explicit RunLogger(int distanceMm, bool measurement = false)
        : distanceMm_(distanceMm)
    {
        namespace fs = std::filesystem;

        if (!measurement && distanceMm <= 0) {
            throw std::invalid_argument(
                "Reference distance must be positive"
            );
        }

        // Parent folder for this reference distance
        fs::path base = measurement ? fs::path("data") / "measurement" :
            fs::path("data") / "reference" / (std::to_string(distanceMm) + "mm");

        fs::create_directories(base);

        // Generate a timestamp-based run name
        auto now = std::chrono::system_clock::now();
        std::time_t time =
            std::chrono::system_clock::to_time_t(now);

        std::tm utcTime{};
        if (gmtime_s(&utcTime, &time) != 0) {
            throw std::runtime_error(
                "Could not create run timestamp"
            );
        }

        std::ostringstream name;
        name << "run_"
             << std::put_time(&utcTime, "%Y%m%d");

        // Find a unique directory without overwriting old runs
        for (int suffix = 1; suffix < 1000; ++suffix) {
            std::string folderName = name.str();

            if (suffix > 0) {
                folderName += "_" + std::to_string(suffix);
            }

            fs::path candidate = base / folderName;

            if (fs::create_directory(candidate)) {
                runDirectory_ = candidate;
                break;
            }
        }

        if (runDirectory_.empty()) {
            throw std::runtime_error(
                "Could not create unique run directory"
            );
        }

        fs::create_directory(runDirectory_ / "images");

        csv_.open(runDirectory_ / "capture_results.csv");

        if (!csv_) {
            throw std::runtime_error(
                "Could not open CSV log"
            );
        }

        csv_ << "image_index,timestamp_unix_ms,"
            "reference_distance_mm,planned_filename,"
            "saved_filename,capture_status,"
            "focus_direction,step_size,requested_movements,"
            "small_counter,medium_counter,large_counter,error,"
            "focus_phase,zero_small_counter,zero_medium_counter,zero_large_counter\n";
    }

    const std::filesystem::path& directory() const {
        return runDirectory_;
    }


    bool recordCapture(
        int imageIndex,
        const CaptureResult& result,
        char direction,
        char stepSize,
        int requestedMovements,
        int smallCount,
        int mediumCount,
        int largeCount,
        int zeroSmallCount = 0,
        int zeroMediumCount = 0,
        int zeroLargeCount = 0,
        const std::string& focusPhase = "scan")
    {
        namespace fs = std::filesystem;

        auto now = std::chrono::system_clock::now();

        auto timestampMs =
            std::chrono::duration_cast<std::chrono::milliseconds>(
                now.time_since_epoch()
            ).count();

        // Expected relative image path
        std::ostringstream filename;

        filename << "images/focus_"
                << std::setfill('0')
                << std::setw(3)
                << imageIndex
                << ".jpg";

        const std::string plannedFile = filename.str();

        std::string savedFile;
        std::string status;
        std::string errorMessage;

        // Determine capture result
        switch (result.status)
        {
            case CaptureStatus::Simulated:
                status = "simulated";
                break;

            case CaptureStatus::Failed:
                status = "failed";
                errorMessage = result.error;
                break;

            case CaptureStatus::Saved:
            {
                // A successful capture must have a real file.
                if (result.savedFile.empty()) {
                    status = "failed";
                    errorMessage = "No saved file was reported";
                    break;
                }

                const fs::path expected =
                    fs::absolute(
                        runDirectory_ / plannedFile
                    ).lexically_normal();

                // CanonCamera already returns a path relative to the
                // working directory (data/reference/.../images/file.jpg).
                // Also accept paths relative to the run directory itself
                // (images/file.jpg) and fully absolute paths.
                fs::path actual =
                    fs::absolute(result.savedFile).lexically_normal();

                if (actual != expected &&
                    result.savedFile.is_relative())
                {
                    actual = fs::absolute(
                        runDirectory_ / result.savedFile
                    ).lexically_normal();
                }

                // Verify exact location and filename.
                std::error_code fileError;
                if (actual == expected &&
                    fs::is_regular_file(actual, fileError) &&
                    fs::file_size(actual, fileError) > 0 &&
                    !fileError)
                {
                    status = "saved";
                    savedFile = plannedFile;
                }
                else
                {
                    status = "failed";
                    errorMessage =
                        "Saved file missing or incorrect location";
                }

                break;
            }
        }

        const char* directionText =
            direction == 'n' ? "near" : "far";

        const char* stepText =
            stepSize == 's' ? "small" :
            stepSize == 'm' ? "medium" : "large";

        // Write exactly one row for this capture attempt.
        csv_ << imageIndex << ","
            << timestampMs << ","
            << (distanceMm_ > 0 ? std::to_string(distanceMm_) : std::string{}) << ","
            << csvEscape(plannedFile) << ","
            << csvEscape(savedFile) << ","
            << status << ","
            << directionText << ","
            << stepText << ","
            << requestedMovements << ","
            << smallCount << ","
            << mediumCount << ","
            << largeCount << ","
            << csvEscape(errorMessage) << ","
            << csvEscape(focusPhase) << ","
            << zeroSmallCount << ","
            << zeroMediumCount << ","
            << zeroLargeCount << "\n";

        csv_.flush();

        if (!csv_) {
            throw std::runtime_error(
                "Failed to write CSV record"
            );
        }

        // Tell the scanner whether it can continue.
        return status != "failed";
    }


private:
    int distanceMm_;
    std::filesystem::path runDirectory_;
    std::ofstream csv_;
};
