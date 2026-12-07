# Bio-Inspired Passive Depth Estimation using Focus and  Differential Defocus

## Project Overview

This project investigates bio-inspired depth estimation techniques inspired by the visual system of jumping spiders, exploring how optical defocus and focus information can be used to estimate scene depth.

Two depth estimation approaches are implemented and experimentally compared:

- **Depth from Focus (DfF):** depth estimation based on focus measurements across an image stack.
- **Depth from Differential Defocus (DfDD):** depth estimation based on differential defocus information obtained from two images.

The project includes image acquisition, metric depth calibration, depth reconstruction, accuracy evaluation and computational performance analysis.

## Repository Structure

```text
Bio-Inspired-Depth-from-Defocus-Optical-System/
├── image_acquisition/
├── depth_from_focus/
│   ├── preliminary_experiment/
│   └── controlled_experiment/
├── depth_from_differential_defocus/
├── .gitignore
└── README.md
```

- **[Image Acquisition](./image_acquisition/):** image acquisition procedures and tools.
- **[Depth from Focus](./depth_from_focus/):** preliminary and controlled experiments implementing and evaluating DfF.
- **[Depth from Differential Defocus](./depth_from_differential_defocus/):** implementation and experimental evaluation of DfDD.

## Experimental Datasets

All experimental datasets acquired and used throughout this project are available in the following shared repository:

**[Download Experimental Datasets](https://dtudk.sharepoint.com/:f:/s/ImageAnalysisProject/IgAg61h4EyJsSZnA5WwUNa0vARxSJxPlvh3svkT3aDLwIB0)**

Access requires authentication with a DTU account.

Due to their size, the datasets are stored externally and are not included directly in this GitHub repository.

Dataset-specific descriptions, directory structures and setup instructions are provided in the README files of the corresponding experiments.

## Installation and Execution

Each implementation has its own requirements, configuration parameters and execution instructions.

Refer to the corresponding README files:

- [Image Acquisition](./image_acquisition/)
- [DfF – Preliminary Experiment](./depth_from_focus/preliminary_experiment/)
- [DfF – Controlled Experiment](./depth_from_focus/controlled_experiment/)
- [Depth from Differential Defocus](./depth_from_differential_defocus/)

## Project Context

Developed as part of the course **30330 – Image Analysis with Microcomputer** at the Technical University of Denmark (DTU).

## Authors

- Elsa Moreno Barragán
- Isabel Marín García
- Mathias Mouridsen

**Technical University of Denmark (DTU), 2026.**
