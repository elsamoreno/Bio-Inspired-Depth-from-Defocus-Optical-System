#include "controlled_experiment.h"
#include <iostream>
#include <exception>


int main()
{
    // Initialize the experiment configuration.
    Config c{ fs::current_path() };

    // Select the square block size in pixels.
    c.blockSize = 25;

    // Select the independent test dataset.
    c.testDataset = 3;
    // Select the independent test dataset:
    // 2 = Original scene Test Dataset 2 (bottles, calculator and card deck).
    // 3 = Additional scene Test Dataset 3 (cleaning sprays and pens).

    // Select the experimental stages to execute.
    const bool runCalibration = false;
    const bool runScene = true;

    // Configure the computational performance measurements.
    const int measuredRuns = 1;
    const bool warmup = false;

    try
    {
        // Calibrate the integer and refined depth models.
        if (runCalibration)
            calibrate(c);

        // Estimate scene depth, evaluate accuracy and measure performance.
        if (runScene)
            estimate(c, measuredRuns, warmup);

        std::cout << "Finished.\n";

        return 0;
    }
    catch (const std::exception& e)
    {
        // Report execution errors and return a failure status.
        std::cerr << "ERROR: " << e.what() << '\n';

        return 1;
    }
}