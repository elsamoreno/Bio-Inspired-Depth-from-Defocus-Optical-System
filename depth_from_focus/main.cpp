#include <opencv2/opencv.hpp>
#include <iostream>
#include <filesystem>
#include <vector>
#include <algorithm>
#include "focus_measures.h"
#include "read_data.h"
#include "plot_results.h"
#include "depth_map.h"
#include <fstream>
#include "depth_postprocessing.h"

namespace fs = std::filesystem;



#include <opencv2/opencv.hpp>
#include <iostream>

#include "dfdd.h"
#include "save_results_dfdd.h"


int main()
{
    std::string folderPath =
        "C:/Users/elsam/Pictures/digiCamControl/2m_f55_smallrange";

    std::string imagePlusName =
        "DSC_0116.jpg";

    std::string imageMinusName =
        "DSC_0118.jpg";

    std::string pathPlus =
        folderPath + "/" + imagePlusName;

    std::string pathMinus =
        folderPath + "/" + imageMinusName;

    // -----------------------------------------
    // Output folder
    // -----------------------------------------

    fs::path outputFolder =
        fs::path(folderPath) / "dfdd";

    fs::create_directories(outputFolder);

    // -----------------------------------------
    // Load images
    // -----------------------------------------

    cv::Mat imagePlus =
        cv::imread(pathPlus);

    cv::Mat imageMinus =
        cv::imread(pathMinus);

    if (imagePlus.empty() || imageMinus.empty())
    {
        std::cerr
            << "Could not load images.\n";

        return -1;
    }

   

    // -----------------------------------------
    // DfDD
    // -----------------------------------------

    const int gaussianKernelSize = 25;
    const float laplacianThreshold = 1e-4f;


    DfDDResult result =
        computeR(
            imagePlus,
            imageMinus,
            gaussianKernelSize,
            laplacianThreshold
        );


    // -----------------------------------------
    // Filtering and Masking
    // -----------------------------------------
    cv::Rect noiseROI(2800, 2000, 200, 200);  // inside a flat square

    NoiseStats noiseStats =
        computeNoiseStats(
            result.filteredLaplacian,
            noiseROI,
            3.0
        );

    result.validMask =
        cv::abs(result.filteredLaplacian)
    > noiseStats.threshold;



    // -----------------------------------------
    // Create experiment identifier
    // -----------------------------------------

    std::string plusStem =
        getImageStem(pathPlus);

    std::string minusStem =
        getImageStem(pathMinus);

    std::string pairName =
        plusStem + "_" + minusStem;



    saveRMatrix(
        (outputFolder /
            (pairName + "_r.yml")).string(),

        result.r,
        result.validMask
    );

    // -----------------------------------------
    // Save delta I
    // -----------------------------------------

    cv::imwrite(
        (
            outputFolder /
            (pairName + "_deltaI.png")
            ).string(),
        normalizeForDisplay(result.deltaI)
    );

    // -----------------------------------------
    // Save Laplacian
    // -----------------------------------------

    cv::imwrite(
        (
            outputFolder /
            (pairName + "_laplacian.png")
            ).string(),
        normalizeForDisplay(result.laplacian)
    );

    // -----------------------------------------
    // Save r with colour bar
    // -----------------------------------------

 

    const float rLimit = 5.0f;  // temporary, decide later

    cv::Mat rHeatmap =
        createSignedHeatmap(
            result.r,
            rLimit
        );

    rHeatmap.setTo(
        cv::Scalar(0, 0, 0),
        ~result.validMask
    );

    cv::Mat rWithBar =
        addColorBar(
            rHeatmap,
            -rLimit,
            rLimit
        );

    cv::imwrite(
        (
            outputFolder /
            (pairName + "_r.png")
            ).string(),
        rWithBar
    );

    // -----------------------------------------
    // ROI
    // -----------------------------------------

    cv::Rect roi(
        2250,
        1500,
        1500,
        1000
    );

    cv::Mat rROI =
        result.r(roi);

    cv::Mat maskROI =
        result.validMask(roi);

    RStats rStats =
        computeRStats(
            rROI,
            maskROI
        );

    std::cout
        << "Median r = "
        << rStats.median
        << "\n";

    std::cout
        << "MAD r = "
        << rStats.mad
        << "\n";

    std::cout
        << "Q1 r = "
        << rStats.q1
        << "\n";

    std::cout
        << "Q3 r = "
        << rStats.q3
        << "\n";

    std::cout
        << "Laplacian-supported pixels = "
        << rStats.validPercentage
        << " %\n";

    // -----------------------------------------
    // Save metrics
    // -----------------------------------------

    saveMetrics(
        (
            outputFolder /
            (pairName + "_metrics.txt")
            ).string(),

        imagePlusName,
        imageMinusName,

        gaussianKernelSize,

        noiseROI,
        roi,

        noiseStats,
        rStats
    );


    cv::Mat roiPreview = imagePlus.clone();

    // Main analysis ROI in green
    cv::rectangle(
        roiPreview,
        roi,
        cv::Scalar(0, 255, 0),
        10
    );

    cv::putText(
        roiPreview,
        "Analysis ROI",
        cv::Point(roi.x, roi.y - 20),
        cv::FONT_HERSHEY_SIMPLEX,
        1.5,
        cv::Scalar(0, 255, 0),
        3
    );

    // Noise ROI in red
    cv::rectangle(
        roiPreview,
        noiseROI,
        cv::Scalar(0, 0, 255),
        10
    );

    cv::putText(
        roiPreview,
        "Noise ROI",
        cv::Point(noiseROI.x, noiseROI.y - 20),
        cv::FONT_HERSHEY_SIMPLEX,
        1.5,
        cv::Scalar(0, 0, 255),
        3
    );

    // Save result
    cv::imwrite(
        (
            outputFolder /
            (pairName + "_ROIs.jpg")
            ).string(),
        roiPreview
    );

    cv::Mat validMaskDisplay;
    result.validMask.convertTo(validMaskDisplay, CV_8U, 255);

    cv::imwrite(
        (
            outputFolder /
            (pairName + "_validMask.png")
            ).string(),
        validMaskDisplay
    );

    return 0;
}