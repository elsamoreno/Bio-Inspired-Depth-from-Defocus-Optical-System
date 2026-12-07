# Controlled Experiment – Depth from Focus (DfF)

## Overview

This experiment implements a block-based Depth from Focus method for metric depth estimation using the Tenengrad focus measure.

It includes calibration, integer and refined depth estimation, object-level accuracy evaluation and computational performance analysis for block sizes of 25, 50 and 100 pixels. Two independent test scenes are available to evaluate the method using the same calibration models.

## Requirements

- C++17 or later.
- OpenCV 4.x.
- Microsoft Visual Studio with C++ development tools.

## Datasets

The datasets are stored externally (approximately 6 GB) and are not included in the GitHub repository.

**Download:** [Controlled Experiment Datasets](https://dtudk-my.sharepoint.com/:f:/g/personal/s253748_dtu_dk/IgBK6-wZwUQ5SJekhST2nL7LAQHzasw6uykSQ8TQkuRNFko)

**Access:** Sign in with your DTU account to access and download the dataset.

1. Download the datasets from the link above.
2. Create a `datasets/` folder in the controlled experiment project directory, if it does not already exist.
3. Extract the downloaded contents into `datasets/`, preserving the original directory structure and avoiding an additional enclosing folder.

The `datasets/` folder contains 11 calibration focus stacks and two independent test focus stacks:

- **Calibration Dataset 2:** newspaper target acquired at 11 known reference distances.
- **Test Dataset 2 (`4-items`):** original scene containing two bottles, a calculator and a card deck.
- **Test Dataset 3 (`test_dataset_3`):** additional scene containing two cleaning sprays and two pens.

Each focus stack contains 62 images, indexed from 0 to 61, with a resolution of 6000 × 4000 pixels. All stacks were acquired using the same standardized focus acquisition procedure.

## Configuration

The experiment settings can be modified in `main.cpp`:

```cpp
c.blockSize = 25;
c.testDataset = 3;

const bool runCalibration = true;
const bool runScene = true;

const int measuredRuns = 1;
const bool warmup = false;
```

- `blockSize`: select 25, 50 or 100 pixels.
- `testDataset`: select 2 for the original test scene or 3 for the additional test scene.
- `runCalibration`: generate the calibration models.
- `runScene`: perform depth estimation and evaluation for the selected test dataset.
- `measuredRuns`: number of performance measurements.
- `warmup`: enable an additional warm-up run.

The texture and confidence thresholds are defined in `controlled_experiment.h`.

The object reference distances and normalized evaluation ROIs for both test datasets are defined in `evaluation.cpp`.

## Experimental Configurations

- **Test Dataset 2:** block sizes of 25, 50 and 100 pixels.
- **Test Dataset 3:** block size of 25 pixels.

Both test datasets use the same calibration models for each corresponding block size and the same validity thresholds.

For computational benchmarking, set `measuredRuns = 3` and `warmup = true`. For scene evaluation without repeated performance measurements, set `measuredRuns = 1` and `warmup = false`.

## How to Run

1. Download and configure the datasets as described above.
2. Open the project in Visual Studio.
3. Configure OpenCV and enable C++17.
4. Set the working directory to `$(ProjectDir)` under **Project Properties → Debugging**.
5. Select the desired block size, test dataset and experiment settings in `main.cpp`.
6. Build and run using the **Debug x64** configuration.

To run scene estimation without repeating calibration, set `runCalibration = false`. Matching integer and refined calibration models must already exist for the selected block size.

The calibration models can be reused for both test datasets.

## Results

All outputs are automatically saved in:

```text
results/controlled_integrated/bs_<blockSize>/
```

The output directories are organized as follows:

```text
bs_<blockSize>/
    calibration/
    integer/
    refined/
    performance.csv
    test_dataset_3/
        integer/
        refined/
        performance.csv
```

The `calibration/` directory contains the shared calibration models and validation results.

The `integer/` and `refined/` directories in the block-size root contain the results for Test Dataset 2.

The `test_dataset_3/` directory contains the corresponding results for Test Dataset 3, preventing the original scene results from being overwritten.

The generated outputs include calibration models, validation metrics, depth maps, validity masks, ROI visualizations, object evaluation statistics, comparison figures and computational performance measurements.

## Project Context

Developed for the course **30330 – Image Analysis with Microcomputer** at the Technical University of Denmark (DTU), as part of a bio-inspired comparison of Depth from Focus and Depth from Differential Defocus.
