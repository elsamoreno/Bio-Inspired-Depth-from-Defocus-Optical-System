#pragma once

#include <chrono>

// Windows-specific support for process memory measurements.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <psapi.h>

#pragma comment(lib,"Psapi.lib")
#endif


// Monotonic clock used for execution-time measurements.
using Clock = std::chrono::steady_clock;


// Returns the elapsed time in milliseconds since the given time point.
inline double ms(Clock::time_point t)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}


// Returns the process-lifetime peak working set in MiB.
// Returns -1 if the measurement is unavailable.
inline double peakMiB()
{
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS p{};
    p.cb = sizeof(p);

    if (GetProcessMemoryInfo(GetCurrentProcess(), &p, sizeof(p)))
        return p.PeakWorkingSetSize / 1048576.0;
#endif

    return -1;
}