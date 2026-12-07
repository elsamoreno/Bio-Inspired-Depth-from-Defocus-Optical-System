PRELIMINARY EXPERIMENT – DEPTH FROM FOCUS (DfF)

OVERVIEW
This experiment investigates block-based Depth from Focus using different focus measures, depth map filtering, quadratic focus-index refinement and metric depth calibration. It also evaluates object-level accuracy and computational performance for block sizes of 10, 25, 50 and 100 pixels.

REQUIREMENTS
- C++17 or later.
- OpenCV 4.x.
- Microsoft Visual Studio with C++ development tools.

DATASET
The datasets/ folder contains the object scene (objects) and two checkerboard focus stacks (1m_f55_smallrange and 2m_f55_smallrange).

CONFIGURATION
The experiment settings can be modified in main.cpp:

    const std::string mode = "internal";
    const int blockSize = 50;

Available modes:
- focus_comparison: compare focus measures.
- relative: generate relative depth maps.
- filtered: apply depth map filtering.
- refined: refine focus indices and filter the depth map.
- roi: inspect checkerboard regions of interest.
- calibration: generate the checkerboard calibration model.
- internal: estimate metric depth using internal scene calibration.
- processing: estimate depth using the external calibration model.
- both: run the combined processing option.

Shared dataset and output paths are defined in config.h.

HOW TO RUN
1. Open the project in Visual Studio.
2. Configure OpenCV and enable C++17.
3. Set the working directory to $(ProjectDir) under Project Properties > Debugging.
4. Select the desired mode and block size in main.cpp.
5. Build and run.

The external calibration processing modes require an existing checkerboard calibration model. 

RESULTS
Outputs are saved in the results/ directory, including focus curves, depth maps, calibration results, object evaluation statistics and computational performance measurements, depending on the selected mode.

PROJECT CONTEXT
Developed for the course 30330 – Image Analysis with Microcomputer at the Technical University of Denmark (DTU), as part of a bio-inspired comparison of Depth from Focus and Depth from Differential Defocus.