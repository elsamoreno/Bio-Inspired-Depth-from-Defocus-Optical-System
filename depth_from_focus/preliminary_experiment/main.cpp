#include "depth_calibration.h"
#include <iostream>
#include <filesystem>
#include <stdexcept>
#include "config.h"
#include "read_data.h"
#include "focus_measures.h"
#include "plot_results.h"
#include "depth_map.h"
#include "depth_postprocessing.h"
#include "depth_postprocessing_refined.h"
#include <fstream>
#include <vector>

// Entry point of the preliminary Depth from Focus experiment.

int main()
{
    // =================================================
    // EXPERIMENT CONFIGURATION
    // =================================================
    //
    // Select the experiment to execute:
    //
    // focus_comparison - Compare the four focus measures.
    // relative         - Generate relative depth maps.
    // filtered         - Filter integer depth indices.
    // refined          - Filter refined depth indices.
    // roi              - Select checkerboard ROIs.
    // calibration      - Perform external calibration.
    // processing       - External metric depth estimation.
    // internal         - Internal metric depth estimation.
    // both             - Internal and external estimation.

    const std::string mode = "both";

    // Block size in pixels (10, 25, 50 or 100).
    const int blockSize = 50;

    // =================================================
    // INPUT AND OUTPUT DIRECTORIES
    // =================================================

    // Root directory containing the preliminary focal stacks.
    const std::string root = Config::DATA_PATH.string();

    // Directory containing the checkerboard ROIs, calibration model,
    // calibration evaluation and performance measurements.
    const std::string calibrationOut = Config::CALIBRATION_PATH.string();

    try
    {
        if (blockSize <= 0)
            throw std::runtime_error("Invalid block size");

        // Store metric scene processing results in separate directories
        // for each block size to facilitate experimental comparison.
        const std::string out = (Config::INTEGRATED_PATH /
            ("bs_" + std::to_string(blockSize))).string();

        // Ensure that the required output directories exist.
        std::filesystem::create_directories(Config::RESULTS_PATH);
        std::filesystem::create_directories(calibrationOut);
        std::filesystem::create_directories(out);


        // -------------------------------------------------
        // FOCUS MEASURE COMPARISON
        // -------------------------------------------------

        // Evaluate the four focus measures over the complete
        // focal stack and export their normalized focus curves.
        if (mode == "focus_comparison")
        {
            auto imagePaths = getImagePaths(Config::OBJECTS_PATH.string());

            if (imagePaths.empty())
                throw std::runtime_error("No images found");

            // Store one focus score per image and focus measure.
            std::vector<double> laplacianScores;
            std::vector<double> tenengradScores;
            std::vector<double> modifiedLaplacianScores;
            std::vector<double> waveletScores;

            for (const auto& path : imagePaths)
            {
                cv::Mat image = cv::imread(path);

                if (image.empty())
                    throw std::runtime_error("Cannot read image: " + path);

                // Evaluate each focus measure on the complete image.
                laplacianScores.push_back(
                    laplacianFocusMeasure(image));

                tenengradScores.push_back(
                    tenengradFocusMeasure(image));

                modifiedLaplacianScores.push_back(
                    modifiedLaplacianFocusMeasure(image));

                waveletScores.push_back(
                    waveletFocusMeasure(image));
            }

            // Generate a comparison plot of the normalized focus curves.
            plotFocusComparison(
                laplacianScores,
                tenengradScores,
                modifiedLaplacianScores,
                waveletScores,
                (Config::RESULTS_PATH /
                    "focus_comparison.png").string()
            );
        }


        // -------------------------------------------------
        // RELATIVE DEPTH ESTIMATION
        // -------------------------------------------------

        // Generate block-based relative depth maps using
        // the four focus measures investigated in the experiment.
        else if (mode == "relative")
        {
            auto imagePaths = getImagePaths(Config::OBJECTS_PATH.string());

            if (imagePaths.empty())
                throw std::runtime_error("No images found");

            // Initialize the evaluation CSV with a common header.
            // Previous evaluation results are replaced when this mode
            // is executed again.
            {
                std::ofstream csv(
                    Config::RESULTS_PATH / "depth_evaluation.csv");

                if (!csv)
                    throw std::runtime_error("Cannot write evaluation CSV");

                csv << "Method,Object,DominantIndex,CoveragePercent,"
                    "ConsistencyPercent,MeanConfidence,"
                    "ValidBlocks,TotalBlocks\n";
            }

            // Focus measures available in the relative depth pipeline.
            const std::string methods[] = {
                "laplacian",
                "tenengrad",
                "modified_laplacian",
                "wavelet"
            };

            // Apply the same block size to all focus measures
            // to facilitate their comparison.
            for (const auto& method : methods)
            {
                generateDepthMap(
                    imagePaths,
                    blockSize,
                    (Config::RESULTS_PATH /
                        ("depth_map_" + method + "_" +
                            std::to_string(blockSize) + ".png")).string(),
                    method
                );
            }
        }


        // -------------------------------------------------
        // INTEGER DEPTH POST-PROCESSING
        // -------------------------------------------------

        // Apply spatial region-growing filtering to the integer
        // Tenengrad focus indices.
        //
        // The relative mode must be executed beforehand using
        // the same block size to generate the required input files.
        else if (mode == "filtered")
        {
            filterDepthMap(
                (Config::RESULTS_PATH /
                    "depth_indices_tenengrad.png").string(),

                (Config::RESULTS_PATH /
                    "depth_mask_tenengrad.png").string(),

                (Config::RESULTS_PATH /
                    "depth_map_tolerance_1.png").string(),

                blockSize,
                3,
                1
            );
        }


        // -------------------------------------------------
        // REFINED DEPTH POST-PROCESSING
        // -------------------------------------------------

        // Apply spatial region-growing filtering to the continuous
        // focus indices obtained through parabolic interpolation.
        //
        // The original confidence mask is used so that integer
        // and refined filtering can be evaluated independently.
        else if (mode == "refined")
        {
            filterRefinedDepthMap(
                (Config::RESULTS_PATH /
                    "depth_refined_tenengrad.csv").string(),

                (Config::RESULTS_PATH /
                    "depth_mask_tenengrad.png").string(),

                (Config::RESULTS_PATH /
                    "depth_map_filtered_refined_tenengrad.png").string(),

                blockSize,
                3,
                1.0
            );
        }


        // -------------------------------------------------
        // CHECKERBOARD ROI SELECTION
        // -------------------------------------------------

        // Manually select the checkerboard regions and save
        // their coordinates for subsequent external calibration.
        else if (mode == "roi")
        {
            selectCheckerboardROIs(root, calibrationOut);
        }


        // -------------------------------------------------
        // EXTERNAL CHECKERBOARD CALIBRATION
        // -------------------------------------------------

        // Estimate the inverse-distance calibration model
        // using the two checkerboard focal stacks.
        //
        // ROI selection must have been completed beforehand.
        else if (mode == "calibration")
        {
            calibrateCheckerboard(root, calibrationOut, blockSize);
        }


        // -------------------------------------------------
        // INTERNAL METRIC DEPTH ESTIMATION
        // -------------------------------------------------

        // Estimate metric depth using the internal scene-based
        // piecewise linear calibration.
        //
        // No external calibration model is required.
        else if (mode == "internal")
        {
            processScene(
                Config::OBJECTS_PATH.string(),
                out,
                blockSize,
                true
            );
        }


        // -------------------------------------------------
        // EXTERNAL AND COMBINED METRIC DEPTH ESTIMATION
        // -------------------------------------------------

        // Load the previously estimated external calibration model.
        //
        // In processing mode, only external calibration is applied.
        // In both mode, internal and external calibration share
        // the same focus estimation and spatial filtering pipeline.
        //
        // The calibration model must correspond to the selected
        // block size.
        else if (mode == "processing" || mode == "both")
        {
            const CalibrationModel model =
                loadCalibration(calibrationOut);

            processScene(
                Config::OBJECTS_PATH.string(),
                out,
                blockSize,
                mode == "both",
                &model
            );
        }


        // -------------------------------------------------
        // INVALID PROCESSING MODE
        // -------------------------------------------------

        // Reject unsupported processing modes.
        else
        {
            throw std::runtime_error(
                "Use focus_comparison, relative, filtered, refined, "
                "roi, calibration, processing, internal or both"
            );
        }


        // -------------------------------------------------
        // OUTPUT DIRECTORY
        // -------------------------------------------------

        // Display the output directory corresponding to
        // the selected processing mode.
        if (mode == "roi" || mode == "calibration")
        {
            std::cout << "Results: " << calibrationOut << '\n';
        }
        else if (mode == "internal" ||
            mode == "processing" ||
            mode == "both")
        {
            std::cout << "Results: " << out << '\n';
        }
        else
        {
            std::cout << "Results: "
                << Config::RESULTS_PATH.string() << '\n';
        }
    }

    catch (const std::exception& e)
    {
        // Report errors and return a non-zero exit status
        // if the selected experiment cannot be completed.
        std::cerr << e.what() << '\n';
        return 1;
    }

    // Return zero after successful execution.
    return 0;
}
