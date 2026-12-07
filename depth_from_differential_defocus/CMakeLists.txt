cmake_minimum_required(VERSION 3.20)
project(depth_from_differential_defocus LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

set(DFDD_CORE
    common/dfdd.cpp
    common/image_utils.cpp
)

add_executable(dfdd_calibration
    dfdd_calibration/main_calib.cpp
    ${DFDD_CORE}
)

target_include_directories(dfdd_calibration PRIVATE common)
target_link_libraries(dfdd_calibration PRIVATE ${OpenCV_LIBS})

add_executable(dfdd_test
    dfdd_test/main_test.cpp
    ${DFDD_CORE}
    common/visualization.cpp
)

target_include_directories(dfdd_test PRIVATE common)
target_link_libraries(dfdd_test PRIVATE ${OpenCV_LIBS})

add_executable(dfdd_benchmark
    dfdd_benchmark/main_computational_benchmark.cpp
    ${DFDD_CORE}
)

target_include_directories(dfdd_benchmark PRIVATE common)
target_link_libraries(dfdd_benchmark PRIVATE ${OpenCV_LIBS})

if(WIN32)
    target_link_libraries(dfdd_benchmark PRIVATE Psapi)
endif()
