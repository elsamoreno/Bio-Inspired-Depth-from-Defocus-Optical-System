# Bio-Inspired Depth from Focus

Image Analysis with Microcomputer project.

## Goal

Estimate scene depth using Shape from Focus and Differential Defocus,
inspired by jumping spider vision.

## Current work

- Focal stack acquisition with DSLR + digiCamControl
- Laplacian focus measure
- Comparison of different focus ranges and focus steps
- Depth estimation from multi-object scenes

## Dependencies

- C++17
- OpenCV
- Microsoft Visual Studio

## Data

Raw focal-stack images are stored in the project Teams folder and are
not included in this repository.

## Structure

- `src/` - C++ source code
- `include/` - header files
- `results/` - generated results
- `data/` - information about datasets