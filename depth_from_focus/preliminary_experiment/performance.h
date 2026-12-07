#pragma once
#include <chrono>
#include <fstream>
#include <string>
#include <stdexcept>
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#pragma comment(lib, "Psapi.lib")

// Store execution times for the individual processing stages
// and export computational performance measurements.
//
// All execution times are expressed in milliseconds.
// The Windows Process Status API (PSAPI) is used to retrieve
// the peak working set memory of the current process.

struct Performance {

    // Use a monotonic clock to measure elapsed execution time.
    using Clock = std::chrono::steady_clock;

    // Accumulated execution times for each processing stage.
    //
    // load: image path retrieval and image loading.
    // gray: grayscale conversion.
    // focus: block-based focus measure computation.
    // peak: discrete focus maximum selection.
    // filter: texture and confidence filtering.
    // refine: sub-index parabolic interpolation.
    // spatial: spatial region-growing filtering.
    // metric: conversion from focus indices to metric depth.
    // output: numerical and visualization exports.
    // roi: object or calibration ROI evaluation.
    // fit: calibration model fitting.
    double load = 0, gray = 0, focus = 0, peak = 0, filter = 0, refine = 0, spatial = 0, metric = 0, output = 0, roi = 0, fit = 0;

    // Return the elapsed time since the supplied starting time,
    // expressed in milliseconds.
    static double elapsed(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

    // Calculate the accumulated algorithm execution time.
    // Image loading and result export are excluded to distinguish
    // computational processing from input/output operations.
    double algorithm() const { return gray + focus + peak + filter + refine + spatial + metric + roi + fit; }

    // Append one performance measurement to the specified CSV file.
    //
    // mode: experiment or processing mode identifier.
    // total: total elapsed execution time in milliseconds.
    // frames: number of input images.
    // mp: total number of input megapixels.
    void save(const std::string& path, const std::string& mode, double total, int frames, double mp) const {

        // Initialize the Windows process memory counters.
        PROCESS_MEMORY_COUNTERS p{}; p.cb = sizeof(p);

        // Retrieve the peak working set of the current process
        // and convert its value from bytes to mebibytes (MiB).
        //
        // This is a process-wide peak measurement, not an isolated
        // measurement of the memory used by a particular stage.
        // Return -1 if the memory information cannot be retrieved.
        double ram = GetProcessMemoryInfo(GetCurrentProcess(), &p, sizeof(p)) ? p.PeakWorkingSetSize / 1048576.0 : -1;

        // Open the performance log in append mode to preserve
        // measurements from previous executions.
        std::ofstream f(path, std::ios::app); if (!f) throw std::runtime_error("Cannot write performance CSV");

        // Write the column header when the stream position is zero.
        if (f.tellp() == 0) f << "Mode,Frames,InputMP,LoadMs,GrayMs,FocusMs,ArgmaxMs,FilterMs,RefineMs,SpatialMs,MetricMs,ROIMs,FitMs,OutputMs,AlgorithmMs,TotalMs,PeakWorkingSetMiB,MPperSecond\n";

        // Export individual stage timings, accumulated algorithm time,
        // total execution time and peak process memory.
        //
        // Computational throughput is expressed in megapixels per second:
        //
        // throughput = 1000 * input megapixels / algorithm time (ms).
        //
        // Loading and output times are excluded from this calculation.
        // A zero throughput is reported if algorithm time is not positive.
        f << mode << ',' << frames << ',' << mp << ',' << load << ',' << gray << ',' << focus << ',' << peak << ',' << filter << ',' << refine << ',' << spatial << ',' << metric << ',' << roi << ',' << fit << ',' << output << ',' << algorithm() << ',' << total << ',' << ram << ',' << (algorithm() > 0 ? 1000 * mp / algorithm() : 0) << '\n';
    }
};
