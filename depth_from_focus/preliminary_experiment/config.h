#pragma once
#include <filesystem>
#include <string>

// Centralized path configuration for the preliminary
// Depth from Focus experiment.
//
// All input datasets and generated results are organized
// relative to the project root directory.

namespace Config
{
    namespace fs = std::filesystem;

    // Project root directory.
    // The working directory must be set to the project folder.
    inline const fs::path ROOT_PATH = fs::current_path();

    // Main input and output directories.
    inline const fs::path DATA_PATH = ROOT_PATH / "datasets";
    inline const fs::path RESULTS_PATH = ROOT_PATH / "results";

    // Input focal stacks.
    inline const fs::path OBJECTS_PATH = DATA_PATH / "objects";
    inline const fs::path CHECKERBOARD_1M_PATH = DATA_PATH / "1m_f55_smallrange";
    inline const fs::path CHECKERBOARD_2M_PATH = DATA_PATH / "2m_f55_smallrange";

    // External checkerboard calibration results.
    inline const fs::path CALIBRATION_PATH =
        RESULTS_PATH / "preliminary_checkerboard_results";

    // Integrated metric depth estimation results.
    inline const fs::path INTEGRATED_PATH =
        RESULTS_PATH / "preliminary_integrated_results";

    // Depth map visualizations and colorbars.
    inline const fs::path COLORMAPS_PATH =
        RESULTS_PATH / "colormaps1";
}
