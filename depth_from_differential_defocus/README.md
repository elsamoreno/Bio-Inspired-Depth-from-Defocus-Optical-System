# Depth from Differential Defocus (DfDD)

Clean C++/OpenCV implementation of the DfDD processing pipeline used in the Image Analysis with Microcomputer project.

## Repository structure

```text
.
├── depth_from_differential_defocus.slnx
├── DfDD.Common.props
├── common/
│   ├── dfdd.cpp / dfdd.h
│   ├── dfdd_config.h
│   ├── image_utils.cpp / image_utils.h
│   └── visualization.cpp / visualization.h
├── dfdd_calibration/
│   └── main_calib.cpp
├── dfdd_test/
│   └── main_test.cpp
└── dfdd_benchmark/
    └── main_computational_benchmark.cpp
```

The Visual Studio solution contains exactly three executable projects:

- **dfdd_calibration** — extracts calibration measurements from known-distance focal stacks.
- **dfdd_test** — evaluates a test scene, estimates metric depth, and saves the validity/depth outputs.
- **dfdd_benchmark** — measures execution time, throughput, and peak working-set memory.

All processing functions are shared from `common/`; there is no fourth/legacy project.

## Visual Studio build

The supplied `.slnx` is configured for **x64** builds. Open
`depth_from_differential_defocus.slnx` in Visual Studio and build the desired project.

Shared OpenCV settings live in one file only: `DfDD.Common.props`.
The default configuration assumes:

```text
C:\opencv\build\include
C:\opencv\build\x64\vc16\lib
```

and links:

```text
Debug:   opencv_world500d.lib
Release: opencv_world500.lib
```

If OpenCV is installed elsewhere or uses a different library name, edit only `DfDD.Common.props`.

The project files currently use the `v145` platform toolset, matching the Visual Studio configuration used during development. If Visual Studio asks to retarget the projects, accepting the installed toolset is sufficient.

## Command-line usage

### Calibration

```text
dfdd_calibration <calibration_root> [output_csv]
```

Expected input layout:

```text
calibration_root/
├── 575/images/...
├── 679/images/...
└── ...
```

Distance-folder names are interpreted as millimetres.

### Test reconstruction

```text
dfdd_test <image_folder> [output_folder]
```

The program asks the user to select an analysis ROI and writes the validity mask,
depth visualization, selected ROI preview, and a CSV summary.

### Computational benchmark

```text
dfdd_benchmark <image_folder> [output_csv]
```

The benchmark performs two warm-up runs followed by five measured runs.

## Shared experimental configuration

The final experiment parameters are centralized in `common/dfdd_config.h`, including:

- DfDD image-pair indices: 43 and 44 (zero-based sorted stack indices)
- Gaussian kernel: 25
- flat-region fraction: 0.15
- robust validity threshold: 2.5 sigma
- calibration parameters: `a = 40774.842066`, `b = 49.517546`
- calibrated working range: 679–1079 mm

Keeping these values in a single header prevents calibration, testing, and benchmarking from silently using different configurations.

## Optional CMake build

A `CMakeLists.txt` is also included for environments where OpenCV is discoverable by CMake:

```bash
cmake -S . -B build
cmake --build build
```
