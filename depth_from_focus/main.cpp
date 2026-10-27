#include <opencv2/opencv.hpp>
#include <iostream>
#include <filesystem>
#include <vector>
#include <algorithm>
#include "focus_measures.h"
#include "read_data.h"

int use_roi = 1; // Flag to set if you want to use Region of Interest
namespace fs = std::filesystem;



int main()
{
    std::string folderPath = "C:/Users/elsam/Pictures/digiCamControl/2m_f55_smallrange"; //Set your own path to the data

    std::vector<std::string> imagePaths;

    imagePaths = getImagePaths(folderPath);

    if (imagePaths.empty())
    {
        std::cerr << "No images found." << std::endl;
        return -1;
    }

    double bestFocusScore = -1.0;
    int bestImageIndex = -1;

    for (int i = 0; i < imagePaths.size(); i++)
    {
        cv::Mat image = cv::imread(imagePaths[i]);

        if (image.empty())
        {
            std::cerr << "Could not load: "
                << imagePaths[i] << std::endl;
            continue;
        }

        double focusScore = 0.0;

        if (use_roi) {
            cv::Rect roi(1700, 1000, 1500, 1000); // Change roi location and dimensions as desired
            
            cv::Mat checkerboard = image(roi);

            focusScore =
                laplacianFocusMeasure(checkerboard);

            if (i == 0) {
                cv::rectangle(image, roi, cv::Scalar(0, 255, 0), 3);

                std::string outputPath = folderPath + "/roi_laplacian/roi_preview.jpg"; //This is for debugging, it will only work if you create the folder roi_laplacian in your folderPath

                cv::imwrite(outputPath, image);
            }

        }
        else {
            focusScore = laplacianFocusMeasure(image);

        }

       
        std::cout << "Image " << i
            << " : " << imagePaths[i]
            << " | Focus score = "
            << focusScore << std::endl;

        if (focusScore > bestFocusScore)
        {
            bestFocusScore = focusScore;
            bestImageIndex = i;
        }
    }

    std::cout << "\nSharpest image:" << std::endl;
    std::cout << "Index: " << bestImageIndex << std::endl;
    std::cout << "File: "
        << imagePaths[bestImageIndex] << std::endl;
    std::cout << "Focus score: "
        << bestFocusScore << std::endl;

    return 0;
}