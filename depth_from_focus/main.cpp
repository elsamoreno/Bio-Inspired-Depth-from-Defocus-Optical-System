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

int use_roi = 0; // Flag to set if you want to use Region of Interest
namespace fs = std::filesystem;



int main()
{
    std::string folderPath = "C:/Users/isabe/Pictures/objects"; //Set your own path to the data

    std::vector<std::string> imagePaths;

    imagePaths = getImagePaths(folderPath);

    if (imagePaths.empty())
    {
        std::cerr << "No images found." << std::endl;
        return -1;
    }

    double bestFocusScore = -1.0;
    int bestImageIndex = -1;
    double bestTenengradScore = -1.0;
    int bestTenengradIndex = -1;
    double bestModifiedLaplacianScore = -1.0;
    int bestModifiedLaplacianIndex = -1;
    double bestWaveletScore = -1.0;
    int bestWaveletIndex = -1;

    std::vector<double> laplacianScores;
    std::vector<double> tenengradScores;
    std::vector<double> modifiedLaplacianScores;
    std::vector<double> waveletScores;

    /*for (int i = 0; i < imagePaths.size(); i++)
    {
        cv::Mat image = cv::imread(imagePaths[i]);

        if (image.empty())
        {
            std::cerr << "Could not load: "
                << imagePaths[i] << std::endl;
            continue;
        }

        double focusScore = 0.0;
        double tenengradScore = 0.0;
        double modifiedLaplacianScore = 0.0;
        double waveletScore = 0.0;*/

    //    if (use_roi) {
    //        //cv::Rect roi(1000, 1000, 1500, 2000); // Change roi location and dimensions as desired
    //        cv::Rect tapeROI(2137, 2944, 1290, 548); //tape
    //        cv::Rect bottleROI(3605, 121, 927, 3161);//bottle
    //        cv::Rect roi(1823, 2540, 774, 508);//mouse

    //        cv::Mat checkerboard = image(roi);

    //        focusScore =
    //            laplacianFocusMeasure(checkerboard);
    //        tenengradScore = 
    //            tenengradFocusMeasure(checkerboard);
    //        modifiedLaplacianScore = 
    //            modifiedLaplacianFocusMeasure(checkerboard);
    //        waveletScore = 
    //            waveletFocusMeasure(checkerboard);

    //        if (i == 0) {
    //            cv::rectangle(image, roi, cv::Scalar(0, 255, 0), 3);

    //            std::string outputPath = folderPath + "/roi_laplacian/roi_preview.jpg"; //This is for debugging, it will only work if you create the folder roi_laplacian in your folderPath

    //            cv::imwrite(outputPath, image);
    //        }

    //    }
    //    else {
    //        focusScore = laplacianFocusMeasure(image);
    //        tenengradScore = tenengradFocusMeasure(image);
    //        modifiedLaplacianScore = modifiedLaplacianFocusMeasure(image);
    //        waveletScore = waveletFocusMeasure(image);

    //    }

    //    laplacianScores.push_back(focusScore);
    //    tenengradScores.push_back(tenengradScore);
    //    modifiedLaplacianScores.push_back(modifiedLaplacianScore);
    //    waveletScores.push_back(waveletScore);

    //    std::cout << "Image " << i
    //        << " | Laplacian = " << focusScore
    //        << " | Tenengrad = " << tenengradScore
    //        << " | Modified Laplacian = " << modifiedLaplacianScore
    //        << " | WAV1 (Haar) = " << waveletScore
    //        << std::endl;

    //    if (focusScore > bestFocusScore)
    //    {
    //        bestFocusScore = focusScore;
    //        bestImageIndex = i;
    //    }

    //    if (tenengradScore > bestTenengradScore)
    //    {
    //        bestTenengradScore = tenengradScore;
    //        bestTenengradIndex = i;
    //    }

    //    if (modifiedLaplacianScore > bestModifiedLaplacianScore)
    //    {
    //        bestModifiedLaplacianScore = modifiedLaplacianScore;
    //        bestModifiedLaplacianIndex = i;
    //    }

    //    if (waveletScore > bestWaveletScore)
    //    {
    //        bestWaveletScore = waveletScore;
    //        bestWaveletIndex = i;
    //    }
    //}

    //std::cout << "\nSharpest image:" << std::endl;
    //std::cout << "Index: " << bestImageIndex << std::endl;
    //std::cout << "File: "
    //    << imagePaths[bestImageIndex] << std::endl;
    //std::cout << "Focus score: "
    //    << bestFocusScore << std::endl;

    //std::cout << "\nSharpest image (Tenengrad):" << std::endl;
    //std::cout << "Index: " << bestTenengradIndex << std::endl;
    //std::cout << "File: " << imagePaths[bestTenengradIndex] << std::endl;
    //std::cout << "Tenengrad score: " << bestTenengradScore << std::endl;

    //std::cout << "\nSharpest image (Modified Laplacian):" << std::endl;
    //std::cout << "Index: " << bestModifiedLaplacianIndex << std::endl;
    //std::cout << "File: " << imagePaths[bestModifiedLaplacianIndex] << std::endl;
    //std::cout << "Modified Laplacian score: "
    //    << bestModifiedLaplacianScore << std::endl;

    //std::cout << "\nSharpest image (WAV1 - Haar):" << std::endl;
    //std::cout << "Index: " << bestWaveletIndex << std::endl;
    //std::cout << "File: " << imagePaths[bestWaveletIndex] << std::endl;
    //std::cout << "Wavelet score: " << bestWaveletScore << std::endl;


    //std::string graphPath = folderPath + "/graphs/focus_comparison.png";
    //plotFocusComparison(
    //    laplacianScores,
    //    tenengradScores,
    //    modifiedLaplacianScores,
    //    waveletScores,
    //    graphPath
    //);


    std::string csvPath =
    "C:/Users/isabe/Pictures/depth_evaluation.csv";

    // Create a fresh CSV with a header
    {
        std::ofstream csv(csvPath);

        csv << "Method,Object,DominantIndex,CoveragePercent,"
            "ConsistencyPercent,MeanConfidence,"
            "ValidBlocks,TotalBlocks\n";
    }

   generateDepthMap(
        imagePaths, 50,
        "C:/Users/isabe/Pictures/depth_map_tenengrad_50.png",
        "tenengrad"
    );


    filterDepthMap(
        "C:/Users/isabe/Pictures/depth_indices_tenengrad.png",
        "C:/Users/isabe/Pictures/depth_mask_tenengrad.png",
        "C:/Users/isabe/Pictures/depth_map_tolerance_1.png",
        50,
        3,
        1
    );


    return 0;
}