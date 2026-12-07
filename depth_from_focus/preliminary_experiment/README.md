# Preliminary Experiment – Depth from Focus (DfF)

## Overview

This experiment investigates block-based Depth from Focus using different focus measures, depth map filtering, quadratic focus-index refinement and metric depth calibration. It also evaluates object-level accuracy and computational performance for block sizes of 10, 25, 50 and 100 pixels.

## Requirements

- C++17 or later.
- OpenCV 4.x.
- Microsoft Visual Studio with C++ development tools.

## Dataset

The dataset is stored externally (approximately 200 MB) and is not included in the GitHub repository.

**Download:** [Preliminary Experiment Dataset](https://dtudk-my.sharepoint.com/:f:/g/personal/s253748_dtu_dk/IgD3jjx4oE7rSpDWPH8yb7HIAaCl_MxhAHHuDVpRIFr8lps)

**Access:** Sign in with your DTU account to access and download the dataset.

1. Download the dataset from the link above.
2. Create a `datasets/` folder in the preliminary experiment project directory, if it does not already exist.
3. Extract the downloaded contents into `datasets/`, preserving the original directory structure and avoiding an additional enclosing folder.

The `datasets/` folder contains the object scene (`objects`) and two checkerboard focus stacks (`1m_f55_smallrange` and `2m_f55_smallrange`).

## Configuration

The experiment settings can be modified in `main.cpp`:

```cpp
const std::string mode = "internal";
const int blockSize = 50;
```

Available modes:

- `focus_comparison`: compare focus measures.
- `relative`: generate relative depth maps.
- `filtered`: apply depth map filtering.
- `refined`: refine focus indices and filter the depth map.
- `roi`: inspect checkerboard regions of interest.
- `calibration`: generate the checkerboard calibration model.
- `internal`: estimate metric depth using internal scene calibration.
- `processing`: estimate depth using the external calibration model.
- `both`: run the combined processing option.

Shared dataset and output paths are defined in `config.h`.

## How to Run

1. Download and configure the dataset as described above.
2. Open the project in Visual Studio.
3. Configure OpenCV and enable C++17.
4. Set the working directory to `$(ProjectDir)` under **Project Properties → Debugging**.
5. Select the desired mode and block size in `main.cpp`.
6. Build and run.

The external calibration processing modes require an existing checkerboard calibration model.

## Results

Outputs are saved in the `results/` directory, including focus curves, depth maps, calibration results, object evaluation statistics and computational performance measurements, depending on the selected mode.

## Project Context

Developed for the course **30330 – Image Analysis with Microcomputer** at the Technical University of Denmark (DTU), as part of a bio-inspired comparison of Depth from Focus and Depth from Differential Defocus.
