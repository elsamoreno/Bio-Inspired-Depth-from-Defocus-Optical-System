
cmake_minimum_required(VERSION 3.21)

project(EOSMAN LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Canon EDSDK installation
set(EDSDK_ROOT
    "C:/Users/messi/Documents/DTU/26e/EDSDKv132110W/Windows"
)

# Create the EOSMAN executable
add_executable(eosman
    src/main.cpp
)

target_include_directories(eosman PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

# Optional OpenCV support for real-camera ROI selection and sharpness scoring.
# The fixed scan and automatic simulation do not require OpenCV.
option(EOSMAN_ENABLE_OPENCV_AUTO "Enable OpenCV automatic real-image scoring" ON)
if(EOSMAN_ENABLE_OPENCV_AUTO)
    find_package(OpenCV QUIET COMPONENTS core imgproc imgcodecs highgui)
    if(OpenCV_FOUND)
        target_include_directories(eosman PRIVATE ${OpenCV_INCLUDE_DIRS})
        target_link_libraries(eosman PRIVATE ${OpenCV_LIBS})
        target_compile_definitions(eosman PRIVATE EOSMAN_HAVE_OPENCV=1)
        message(STATUS "EOSMAN OpenCV automatic scoring enabled")
    else()
        message(STATUS "EOSMAN OpenCV not found: fixed scans and simulated adaptive search remain available")
    endif()
endif()

# Camera-free unit test of the adaptive search controller (no OpenCV or SDK).
option(EOSMAN_BUILD_FOCUS_TESTS "Build adaptive focus search test" OFF)
if(EOSMAN_BUILD_FOCUS_TESTS)
    enable_testing()
    add_executable(eosman_focus_test tests/test_adaptive.cpp)
    target_include_directories(eosman_focus_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    )
    add_test(NAME eosman_adaptive_focus COMMAND eosman_focus_test)
    add_executable(eosman_calibration_test tests/test_calibration.cpp)
    target_include_directories(eosman_calibration_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    )
    add_test(NAME eosman_calibration COMMAND eosman_calibration_test)
endif()

# Find Canon's header files
target_include_directories(eosman PRIVATE
    "${EDSDK_ROOT}/EDSDK/Header"
)

# Link Canon's 64-bit library
target_link_libraries(eosman PRIVATE
    "${EDSDK_ROOT}/EDSDK_64/Library/EDSDK.lib"
)

# Copy SDK DLLs next to the executable after building
add_custom_command(TARGET eosman POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${EDSDK_ROOT}/EDSDK_64/Dll/EDSDK.dll"
        "$<TARGET_FILE_DIR:eosman>"

    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${EDSDK_ROOT}/EDSDK_64/Dll/EdsImage.dll"
        "$<TARGET_FILE_DIR:eosman>"

    VERBATIM
)

# Offline test: uses a fake EDSDK to exercise capture and logging without a camera.
# OFF by default; the production eosman target always uses Canon's real SDK.
option(EOSMAN_BUILD_MOCK_TESTS "Build camera-free mock capture tests" OFF)

if(EOSMAN_BUILD_MOCK_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_camera.cpp")
    enable_testing()
    add_executable(eosman_mock_test tests/test_camera.cpp)
    target_include_directories(eosman_mock_test PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/mock_sdk"
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    )
    add_test(NAME eosman_mock_capture COMMAND eosman_mock_test)
elseif(EOSMAN_BUILD_MOCK_TESTS)
    message(WARNING "Mock EDSDK tests requested but tests/test_camera.cpp is missing; skipping them")
endif()
