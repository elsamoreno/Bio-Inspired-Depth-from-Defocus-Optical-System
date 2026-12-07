#include <algorithm>
#include <fstream>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <chrono>
#include <thread>
#include <vector>
#include "EDSDK.h"
#include "CanonCamera.h"
#include "FocusTiming.h"
#include "ICamera.h"
#include "RunLogger.h"
#include "SimulatedCamera.h"
#include "AdaptiveFocusSearch.h"
#include "SharpnessROI.h"
#include "CalibrationMode.h"
#include "MeasurementMode.h"

// EDSDK must remain initialized until the CanonCamera object is destroyed.
class EdsdkRuntime
{
public:
    EdsdkRuntime()
    {
        const EdsError error = EdsInitializeSDK();
        if (error != EDS_ERR_OK)
        {
            std::ostringstream message;
            message << "EDSDK initialization failed: 0x"
                    << std::hex << error;
            throw std::runtime_error(message.str());
        }
    }

    ~EdsdkRuntime()
    {
        EdsTerminateSDK();
    }

    EdsdkRuntime(const EdsdkRuntime&) = delete;
    EdsdkRuntime& operator=(const EdsdkRuntime&) = delete;
};

// These are counts of focus commands accepted by the camera backend,
// NOT measurements of the lens's absolute physical focus position.
class TrackingCamera final : public ICamera
{
public:
    explicit TrackingCamera(ICamera& backend)
        : backend_(backend)
    {
    }

    void moveFocus(
        FocusDirection direction,
        FocusStepSize size,
        int movements
    ) override
    {
        if (movements < 0)
        {
            throw std::invalid_argument("Movements cannot be negative.");
        }

        // Count each successful command individually. If a later command
        // fails, the counters still reflect the commands accepted so far.
        for (int i = 0; i < movements; ++i)
        {
            backend_.moveFocus(direction, size, 1);

            const int delta =
                direction == FocusDirection::Far ? 1 : -1;

            switch (size)
            {
                case FocusStepSize::Small:
                    smallCounter_ += delta;
                    break;
                case FocusStepSize::Medium:
                    mediumCounter_ += delta;
                    break;
                case FocusStepSize::Large:
                    largeCounter_ += delta;
                    break;
            }
        }
    }

    CaptureResult capture(
        int imageIndex,
        const std::filesystem::path& outputDirectory
    ) override
    {
        return backend_.capture(imageIndex, outputDirectory);
    }

    int smallCounter() const { return smallCounter_; }
    int mediumCounter() const { return mediumCounter_; }
    int largeCounter() const { return largeCounter_; }

    // Call this immediately after initial homing. Subsequent counts report
    // only scan/search commands; zeroing remains independently visible.
    void markZeroComplete()
    {
        zeroSmall_ = smallCounter_;
        zeroMedium_ = mediumCounter_;
        zeroLarge_ = largeCounter_;
        smallCounter_ = 0;
        mediumCounter_ = 0;
        largeCounter_ = 0;
    }

    int zeroSmallCounter() const { return zeroSmall_; }
    int zeroMediumCounter() const { return zeroMedium_; }
    int zeroLargeCounter() const { return zeroLarge_; }

    void printCounters() const
    {
        std::cout << "\nZeroing command counters (near is negative):\n"
                  << "Small:  " << zeroSmall_ << "\n"
                  << "Medium: " << zeroMedium_ << "\n"
                  << "Large:  " << zeroLarge_ << "\n"
                  << "Scan/search command counters:\n"
                  << "Small:  " << smallCounter_ << "\n"
                  << "Medium: " << mediumCounter_ << "\n"
                  << "Large:  " << largeCounter_ << "\n";
    }

private:
    ICamera& backend_;
    int smallCounter_ = 0;
    int mediumCounter_ = 0;
    int largeCounter_ = 0;
    int zeroSmall_ = 0;
    int zeroMedium_ = 0;
    int zeroLarge_ = 0;
};

#ifdef EOSMAN_HAVE_OPENCV
// A separate preview used only to aim the camera. It deliberately does not
// take photos, choose an ROI, or change the focus scan/capture sequence.
bool showAimingLiveView(CanonCamera& camera, std::string& error, int stillWidth=0, int stillHeight=0)
{
    const bool central=stillWidth>0 && stillHeight>0;
    const std::string windowName = central?"EOSMAN - Center ROI (Enter/Q to start, Esc cancels)":"EOSMAN - Camera Live View (Q/Esc to close)";
    error.clear();

    bool alreadyClosed=false;
    const auto closeWindow = [&]() {
        if(alreadyClosed) return;
        // Closing the window with the X button may have destroyed it already.
        try { cv::destroyWindow(windowName); }
        catch (const cv::Exception&) {}
    };

    try
    {
        cv::namedWindow(windowName, cv::WINDOW_NORMAL);
        cv::resizeWindow(windowName, 960, 640);

        bool receivedFrame = false;
        const auto startupDeadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(20);

        for (;;)
        {
            std::vector<unsigned char> jpeg;
            const auto status = camera.downloadLiveViewFrame(jpeg, error);

            if (status == CanonCamera::LiveViewFrameStatus::Failed)
            {
                closeWindow();
                return false;
            }

            if (status == CanonCamera::LiveViewFrameStatus::Ready)
            {
                const cv::Mat encoded(1, static_cast<int>(jpeg.size()),
                                      CV_8UC1, jpeg.data());
                const cv::Mat frame = cv::imdecode(encoded, cv::IMREAD_COLOR);
                if (frame.empty())
                {
                    error = "Could not decode the Canon Live View JPEG.";
                    closeWindow();
                    return false;
                }

                if(central) {
                    // Match the still aspect ratio by a centred crop. The EVF may
                    // have a different field of view; verify on the actual still.
                    const double ratio=static_cast<double>(stillWidth)/stillHeight;
                    int w=frame.cols,h=frame.rows;
                    if(static_cast<double>(w)/h>ratio) w=static_cast<int>(h*ratio);
                    else h=static_cast<int>(w/ratio);
                    cv::Mat display=frame(cv::Rect((frame.cols-w)/2,(frame.rows-h)/2,w,h)).clone();
                    const auto r=centerRect(w,h);
                    cv::rectangle(display,cv::Rect(r.x,r.y,r.w,r.h),cv::Scalar(0,255,0),2);
                    cv::imshow(windowName,display);
                } else cv::imshow(windowName, frame);
                receivedFrame = true;
            }
            else if (!receivedFrame &&
                     std::chrono::steady_clock::now() >= startupDeadline)
            {
                error = "Timed out waiting for the first Live View frame.";
                closeWindow();
                return false;
            }

            // waitKey processes window events, including pressing Q/Esc.
            const int key = cv::waitKey(30);
            bool windowVisible = true;
            try
            {
                windowVisible =
                    cv::getWindowProperty(windowName, cv::WND_PROP_VISIBLE) >= 1;
            }
            catch (const cv::Exception&)
            {
                windowVisible = false;
            }
            if(!windowVisible) alreadyClosed=true;
            if(central && (key==27 || !windowVisible)) {
                error="Central ROI aiming cancelled."; closeWindow(); return false;
            }
            if (key == 'q' || key == 'Q' || key == 27 || !windowVisible ||
                (central && (key==13 || key==10 || key==32)))
            {
                if(central && !receivedFrame) {error="No Live View frame received.";closeWindow();return false;}
                break;
            }
        }

        closeWindow();
        return true;
    }
    catch (const cv::Exception& e)
    {
        error = std::string("OpenCV Live View window failed: ") + e.what();
        closeWindow();
        return false;
    }
}
#endif

int run()
{
    std::cout << "EOSMAN - Canon Camera Controller\n";
    std::cout << "--------------------------------\n";

    char openPreview = 'n';
    std::cout << "\nOpen Live View to aim the camera? (y/n): ";
    std::cin >> openPreview;
    if (!std::cin || (openPreview != 'y' && openPreview != 'Y' &&
                      openPreview != 'n' && openPreview != 'N'))
    {
        std::cerr << "Invalid Live View choice. Enter y or n.\n";
        return 1;
    }

    if (openPreview == 'y' || openPreview == 'Y')
    {
#ifdef EOSMAN_HAVE_OPENCV
        // Keep the preview session separate from the later reference run.
        // The camera must be destroyed before EdsTerminateSDK() executes.
        EdsdkRuntime previewSdk;
        CanonCamera previewCamera;
        std::string error;

        if (!previewCamera.connect(error))
        {
            std::cerr << "Cannot connect for Live View: " << error << "\n";
            return 1;
        }
        if (!previewCamera.startLiveView(error))
        {
            std::cerr << "Cannot start Canon Live View: " << error << "\n";
            return 1;
        }

        std::cout << "Connected: " << previewCamera.getCameraName() << "\n";
        std::cout << "Aim the camera using the Live View window. "
                     "Press Q or Esc (or close the window) when finished.\n";

        if (!showAimingLiveView(previewCamera, error))
        {
            std::cerr << "Live View preview failed: " << error << "\n";
            return 1;
        }

        previewCamera.disconnect();
        std::cout << "Live View closed. Continuing to EOSMAN setup.\n";
#else
        std::cout << "Live View preview requires OpenCV. "
                     "Continuing without preview.\n";
#endif
    }


    int runMode = 1;

    std::cout << "Run type (1=reference, "
                 "2=measurement (adaptive DFF), "
                 "3=generate distance calibration): ";
    std::cin >> runMode;

    if (!std::cin ||
        (runMode != 1 && runMode != 2 && runMode != 3))
    {
        std::cerr << "Invalid run type.\n";
        return 1;
    }

    if (runMode == 3)
    {
        return runDistanceCalibration();
    }

    int cameraMode = 1;
    std::cout << "\nCamera mode (1=simulation, 2=Canon): ";
    std::cin >> cameraMode;

    const bool useRealCamera = cameraMode == 2;

    const bool measurement = runMode == 2;
    bool centralROI=false;
    std::filesystem::path calibrationPath;
    std::unique_ptr<DistanceCalibration> distanceCalibration;
    if (measurement)
    {
        if (!useRealCamera)
        {
            std::cerr << "Calibrated measurement requires the real Canon camera; simulated focus is not a physical distance.\n";
            return 1;
        }
#ifndef EOSMAN_HAVE_OPENCV
        std::cerr << "Measurement requires OpenCV.\n";
        return 1;
#endif

    }

    int referenceMode = measurement ? 2 : 1;
    if (!measurement)
    {
        std::cout << "Reference method (1=fixed-range scan, "
                     "2=automatic sharpness search): ";
        std::cin >> referenceMode;
    }
    const bool automaticReference = referenceMode == 2;
    if(automaticReference && useRealCamera) {
        std::cout<<"ROI mode (1=fixed central ROI with Live View, 2=manual selection): ";
        int choice=0;
        if(!(std::cin>>choice)||(choice!=1&&choice!=2)) throw std::runtime_error("Invalid ROI mode");
        centralROI=choice==1;
    }
    if(measurement) {
        calibrationPath=chooseMeasurementCalibration(centralROI);
        distanceCalibration=std::make_unique<DistanceCalibration>(calibrationPath);
        std::cout<<"Using "<<calibrationPath.string()<<"\n"
                 <<"Keep the same camera, lens, focal length, aperture, resolution and exposure processing as calibration.\n";
        if(!centralROI) std::cout<<"WARNING: Manual ROI uses full-frame calibration; ROI-dependent bias is possible.\n";
    }

    // Reference and scan settings
    int distanceMm = 500;

    // Fixed-range reference defaults
    int imageCount = 62;
    int movementsPerImage = 1;
    char directionInput = 'f';
    char stepInput = 'm';

    FocusSearchLimits searchLimits;

    // Initial positioning always uses LARGE steps toward NEAR.
    int initialMovements = 12;
    constexpr char initialDirection = 'n';
    constexpr char initialStep = 'l';

    // Shared timing for initial positioning and scanning
    FocusTiming focusTiming{500, 500};
    int simulateDelaysInput = 0;

    if (!measurement)
    {
        std::cout << "\n--- Reference ---\n";
        std::cout << "Reference distance (mm): ";
        std::cin >> distanceMm;
    }
    else
    {
        distanceMm = 0; // unknown; never log a fictitious ground-truth distance
        std::cout << "\n--- Adaptive distance measurement ---\n";
    }

    if (!automaticReference)
    {
        // Fixed-range reference: use predefined settings
        std::cout << "\n--- Fixed-range reference ---\n";
        std::cout << "Using predefined settings:\n";
        std::cout << "Initial LARGE near movements: "
                  << initialMovements << "\n";
        std::cout << "Number of images: "
                  << imageCount << "\n";
        std::cout << "Movements between images: "
                  << movementsPerImage << "\n";
        std::cout << "Scan direction: FAR\n";
        std::cout << "Scan step size: MEDIUM\n";
        std::cout << "Command interval: "
                  << focusTiming.commandIntervalMs << " ms\n";
        std::cout << "Settling delay: "
                  << focusTiming.settleMs << " ms\n";
    }

    else
    {
        // Predefined adaptive search settings
        initialMovements = 12;

        searchLimits.largeSteps = 0;
        searchLimits.mediumSteps = 61;
        searchLimits.smallSteps = 0;

        focusTiming.commandIntervalMs = 500;
        focusTiming.settleMs = 500;

        std::cout << "\n--- Adaptive sharpness search ---\n";
        std::cout << "Initial LARGE near movements: "
                  << initialMovements << "\n";
        std::cout << "Maximum MEDIUM steps: "
                  << searchLimits.mediumSteps << "\n";
        std::cout << "Command interval: "
                  << focusTiming.commandIntervalMs << " ms\n";
        std::cout << "Settling delay: "
                  << focusTiming.settleMs << " ms\n";
        std::cout << (centralROI?"Aim using the fixed central ROI in Live View.\n":"Select ROI from the first captured image.\n");
    }


    if (!useRealCamera)
    {
        std::cout << "Simulate actual delays? (0=no, 1=yes): ";
        std::cin >> simulateDelaysInput;
    }

    const auto validDirection = [](char c) {
        return c == 'n' || c == 'f';
    };

    const auto validStep = [](char c) {
        return c == 's' || c == 'm' || c == 'l';
    };

    if (automaticReference &&
        (searchLimits.largeSteps != 0 ||
         searchLimits.mediumSteps <= 0 ||
         searchLimits.smallSteps != 0))
    {
        std::cerr << "Forward-only adaptive search requires medium steps only.\n";
        return 1;
    }

    if (!std::cin ||
        (cameraMode != 1 && cameraMode != 2) ||
        (referenceMode != 1 && referenceMode != 2) ||
        (!measurement && distanceMm <= 0) ||
        initialMovements < 0 || initialMovements > 100 ||
        (!automaticReference && (imageCount < 1 || imageCount > 200 ||
        movementsPerImage < 1 || movementsPerImage > 100 ||
        !validDirection(directionInput) || !validStep(stepInput))) ||
        (automaticReference && (
            searchLimits.largeSteps < 0 ||
            searchLimits.mediumSteps < 0 ||
            searchLimits.smallSteps < 0
        )) ||
        focusTiming.commandIntervalMs < 0 ||
        focusTiming.commandIntervalMs > 10000 ||
        focusTiming.settleMs < 0 ||
        focusTiming.settleMs > 10000 ||
        (simulateDelaysInput != 0 && simulateDelaysInput != 1))
    {
        std::cerr << "Invalid configuration. Use numbers only for delays.\n";
        return 1;
    }

#ifndef EOSMAN_HAVE_OPENCV
    if (useRealCamera && automaticReference)
    {
        std::cerr << "Real-camera automatic sharpness search requires "
                     "OpenCV. Configure OpenCV_DIR and rebuild first.\n";
        return 1;
    }
#endif

    const auto toDirection = [](char c) {
        return c == 'n' ? FocusDirection::Near : FocusDirection::Far;
    };

    const auto toStep = [](char c) {
        if (c == 's') return FocusStepSize::Small;
        if (c == 'l') return FocusStepSize::Large;
        return FocusStepSize::Medium;
    };

    // Declare the runtime BEFORE the camera backend so that the camera
    // disconnects before EdsTerminateSDK() is called.
    std::unique_ptr<EdsdkRuntime> sdkRuntime;
    std::unique_ptr<ICamera> backend;

    if (useRealCamera)
    {
        sdkRuntime = std::make_unique<EdsdkRuntime>();

        auto canon = std::make_unique<CanonCamera>();
        std::string error;

        if (!canon->connect(error))
        {
            std::cerr << "Could not connect Canon camera: "
                      << error << "\n";
            return 1;
        }

        std::cout << "Connected: " << canon->getCameraName() << "\n";

        if (!canon->startLiveView(error))
        {
            std::cerr << "Could not start Canon Live View: "
                    << error << "\n";
            return 1;
        }

        // Configure PC storage before starting the focus sequence.
        if (!canon->prepareCapture(error))
        {
            std::cerr << "Could not configure PC storage: "
                    << error << "\n";
            return 1;
        }

        std::cout << "PC storage configured.\n";

        // Allow the camera to settle after changing its settings.
        std::this_thread::sleep_for(
            std::chrono::milliseconds(1000)
        );

        backend = std::move(canon);
    }
    else
    {
        backend = std::make_unique<SimulatedCamera>();
    }

    TrackingCamera camera(*backend);
    const bool applyDelays =
        useRealCamera || simulateDelaysInput == 1;

    // The logger creates an independent run folder for this distance.
    RunLogger logger(distanceMm, measurement);

    {
        std::ofstream settings(logger.directory() / "scan_settings.txt");
        if (!settings)
        {
            throw std::runtime_error("Could not save scan settings.");
        }

        settings << "mode="
                 << (useRealCamera ? "canon" : "simulation") << "\n";
        settings << "run_type=" << (measurement ? "measurement" : "reference") << "\n";
        if (measurement)
        {
            settings << "measurement_method=adaptive_dff\n"
                     << "distance_calibration=" << calibrationPath.string() << "\n"
                     << "peak_method=log_quadratic_3point\n";
            // Freeze the exact table used, even if a future calibration changes.
            std::filesystem::copy_file(calibrationPath, logger.directory() / "calibration_used.csv");
            std::filesystem::copy_file(calibrationPath.parent_path() / "calibration_model.txt",
                                       logger.directory() / "calibration_model_used.txt");
        }
        else
        {
            settings << "reference_method=" << (automaticReference ? "automatic" : "fixed_range") << "\n";
            settings << "reference_distance_mm=" << distanceMm << "\n";
        }
        settings << "initial_movements=" << initialMovements << "\n";
        settings << "initial_direction=" << initialDirection << "\n";
        settings << "initial_step=" << initialStep << "\n";
        if (!automaticReference)
        {
            settings << "image_count=" << imageCount << "\n";
            settings << "movements_per_image=" << movementsPerImage << "\n";
            settings << "scan_direction=" << directionInput << "\n";
            settings << "scan_step=" << stepInput << "\n";
        }
        else
        {
            settings << "roi_mode="<<(useRealCamera?(centralROI?centerROIProtocol:"manual"):"simulation")<<"\n";
            settings << "adaptive_scan_direction=forward_only\nreturn_verification_performed=0\n";
            settings << "search_large_budget=" << searchLimits.largeSteps << "\n";
            settings << "search_medium_budget=" << searchLimits.mediumSteps << "\n";
            settings << "search_small_budget=" << searchLimits.smallSteps << "\n";
            settings << "sharpness_metric="
                     << (useRealCamera ? "tenengrad_sobel_3x3_mean_squared_roi"
                                      : "synthetic_simulation_only") << "\n";        }
        settings << "focus_timing_shared=1\n";

        // Keep existing field names for compatibility with earlier runs.
        settings << "initial_command_interval_ms="
                 << focusTiming.commandIntervalMs << "\n";
        settings << "initial_settling_ms="
                 << focusTiming.settleMs << "\n";
        settings << "scan_command_interval_ms="
                 << focusTiming.commandIntervalMs << "\n";
        settings << "scan_settling_ms="
                 << focusTiming.settleMs << "\n";
        settings << "simulation_delays_enabled="
                 << (!useRealCamera && applyDelays) << "\n";
        settings << "counter_meaning=accepted_relative_commands_not_absolute_lens_position\n";
        settings << "small_medium_large_counters=scan_only_exclude_initial_zeroing\n";
        settings << "zero_counters=initial_zeroing_only\n";

        if (!settings)
        {
            throw std::runtime_error("Could not write scan settings.");
        }
    }

    std::cout << "\nRun folder: "
              << logger.directory().string() << "\n";

    auto recordFailure = [&](int index, char direction,
                             char step, int movements,
                             const std::string& phase,
                             const std::string& message)
    {
        logger.recordCapture(
            index,
            {CaptureStatus::Failed, {}, message},
            direction,
            step,
            movements,
            camera.smallCounter(),
            camera.mediumCounter(),
            camera.largeCounter(),
            camera.zeroSmallCounter(),
            camera.zeroMediumCounter(),
            camera.zeroLargeCounter(),
            phase
        );
    };

    auto moveForImage = [&](int index, char direction,
                            char step, int movements,
                            const std::string& phase)
    {
        try
        {
            performFocusMovements(
                camera,
                toDirection(direction),
                toStep(step),
                movements,
                focusTiming,
                applyDelays
            );
        }
        catch (const std::exception& e)
        {
            recordFailure(index, direction, step, movements, phase,
                          std::string("Focus failed: ") + e.what());
            throw;
        }
    };

    auto captureAndLog = [&](int index, char direction,
                             char step, int movements,
                             const std::string& phase) -> CaptureResult
    {
        CaptureResult result{CaptureStatus::Failed, {}, ""};

        try
        {
            result = camera.capture(
                index,
                logger.directory() / "images"
            );
        }
        catch (const std::exception& e)
        {
            result.error = e.what();
        }

        const bool captureLogged = logger.recordCapture(
            index,
            result,
            direction,
            step,
            movements,
            camera.smallCounter(),
            camera.mediumCounter(),
            camera.largeCounter(),
            camera.zeroSmallCounter(),
            camera.zeroMediumCounter(),
            camera.zeroLargeCounter(),
            phase
        );

        if (!captureLogged)
        {
            throw std::runtime_error(
                "Capture " + std::to_string(index) +
                " failed; see capture_results.csv."
            );
        }

        // Give the Canon time to become ready for focusing
        // after completing an image capture.
        if (useRealCamera)
        {
            std::this_thread::sleep_for(
                std::chrono::milliseconds(500)
            );
        }

        return result;
    };

#ifdef EOSMAN_HAVE_OPENCV
    if(centralROI) {
        // Setup image is separate: never score it or put it in the scan CSV.
        const auto setup=backend->capture(0,logger.directory()/"aiming");
        if(setup.status!=CaptureStatus::Saved) throw std::runtime_error("Aiming capture failed: "+setup.error);
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        SharpnessROI initialGeometry;
        initialGeometry.chooseCenterFromImage(setup.savedFile);
        if(measurement) checkCenterCalibrationResolution(calibrationPath,initialGeometry.imageWidth(),initialGeometry.imageHeight());
        std::cout<<"Aim so the target completely fills the green central rectangle. Do not change zoom or aperture.\n"
                 <<"Enter/Q/Space to continue, Esc or X to cancel. Live View alignment is approximate; confirm on the still image.\n";
        auto& canon=static_cast<CanonCamera&>(*backend);
        std::string error;
        if(!canon.startLiveView(error) || !showAimingLiveView(canon,error,initialGeometry.imageWidth(),initialGeometry.imageHeight()))
            throw std::runtime_error("Central ROI aiming failed: "+error);
        if(!canon.prepareCapture(error)) throw std::runtime_error("Cannot prepare scan after aiming: "+error);
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
#endif

    // First image is captured after the fixed near/large positioning.
    moveForImage(0, initialDirection, initialStep, initialMovements,
                 "initial_zero");
    camera.markZeroComplete();
    const CaptureResult initialCapture = captureAndLog(
        0, initialDirection, initialStep, initialMovements, "initial_zero");

    bool adaptiveConfirmed = true;
    if (!automaticReference)
    {
        // Original fixed-range scan, including all existing camera options.
        for (int i = 1; i < imageCount; ++i)
        {
            moveForImage(i, directionInput, stepInput, movementsPerImage,
                         "scan");
            captureAndLog(i, directionInput, stepInput, movementsPerImage,
                          "scan");
        }

        std::cout << "\nFixed-range reference completed: " << imageCount
                  << (useRealCamera ? " saved images\n"
                                    : " simulated captures\n");
    }
    else
    {
#ifdef EOSMAN_HAVE_OPENCV
        SharpnessROI roi;
        if (useRealCamera)
        {
            if(centralROI) {
                roi.chooseCenterFromImage(initialCapture.savedFile);
                if(measurement) checkCenterCalibrationResolution(calibrationPath,roi.imageWidth(),roi.imageHeight());
                // Confirm exact still-image coverage without allowing ROI changes.
                const cv::Mat full=cv::imread(initialCapture.savedFile.string(),cv::IMREAD_COLOR);
                if(full.empty()) throw std::runtime_error("Cannot display initial scan image");
                const double scale=(std::min)({1.0,1280.0/full.cols,800.0/full.rows});
                cv::Mat preview; cv::resize(full,preview,{},scale,scale,cv::INTER_AREA);
                const cv::Rect box(static_cast<int>(roi.x()*preview.cols/double(full.cols)),static_cast<int>(roi.y()*preview.rows/double(full.rows)),
                    (std::max)(1,static_cast<int>(roi.width()*preview.cols/double(full.cols))), (std::max)(1,static_cast<int>(roi.height()*preview.rows/double(full.rows))));
                cv::rectangle(preview,box,cv::Scalar(0,255,0),2);
                const std::string name="EOSMAN - Actual scan image (Enter to accept, Esc to cancel)";
                cv::imshow(name,preview);
                std::cout<<"Confirm target coverage in the actual scan image (Enter/Space); Esc cancels.\n";
                bool accepted=false,closed=false;
                for(;;) {
                    const int key=cv::waitKey(30);
                    try {closed=cv::getWindowProperty(name,cv::WND_PROP_VISIBLE)<1;} catch(const cv::Exception&) {closed=true;}
                    if(closed||key==27) break;
                    if(key==13||key==10||key==32) {accepted=true;break;}
                }
                if(!closed) cv::destroyWindow(name);
                if(!accepted) throw std::runtime_error("Central ROI confirmation cancelled. Restart and re-aim.");
            } else {
                std::cout << "\nDraw the ROI around the target at one distance and press Enter.\n";
                roi.chooseFromImage(initialCapture.savedFile);
            }
            std::cout<<"ROI: x="<<roi.x()<<", y="<<roi.y()<<", width="<<roi.width()<<", height="<<roi.height()<<"\n";
        }
#endif

        std::ofstream scores(logger.directory() / "focus_scores.csv");
        if (!scores)
        {
            throw std::runtime_error("Cannot create focus_scores.csv.");
        }
        scores << "image_index,pass,step_size,sharpness_score,"
                  "roi_x,roi_y,roi_w,roi_h,"
                  "scan_small_counter,scan_medium_counter,scan_large_counter\n";
        scores << std::setprecision(8);

        auto measureSharpness = [&](const CaptureResult& result) -> double
        {
#ifndef EOSMAN_HAVE_OPENCV
            (void)result; // simulation needs no image decoder
#endif
            if (!useRealCamera)
            {
                // Deliberately synthetic: the simulated camera saves no JPEG.
                // Combined counts are ONLY a mock focus coordinate here.
                const double syntheticPosition =
                    25.0 * (camera.zeroLargeCounter() + camera.largeCounter()) +
                    4.0 * (camera.zeroMediumCounter() + camera.mediumCounter()) +
                    1.0 * (camera.zeroSmallCounter() + camera.smallCounter());
                // Put the synthetic peak inside the current 12-large/61-medium
                // protocol (near counter 45.25), not beyond the scan boundary.
                // This is only a simulation score, never a distance calibration.
                const double offset = (syntheticPosition + 119.0) / 8.0;
                return 1000.0 / (1.0 + offset * offset);
            }
#ifdef EOSMAN_HAVE_OPENCV
            return roi.score(result.savedFile);
#else
            throw std::runtime_error("OpenCV is required for real image scoring.");
#endif
        };

        auto logScore = [&](int index, const std::string& pass,
                            char step, double score)
        {
            scores << index << "," << pass << "," << step << ","
                   << score << ",";
#ifdef EOSMAN_HAVE_OPENCV
            if (useRealCamera)
            {
                scores << roi.x() << "," << roi.y() << ","
                       << roi.width() << "," << roi.height();
            }
            else
            {
                scores << ",,,"; // four empty ROI fields in simulation
            }
#else
            scores << ",,,"; // four empty ROI fields in simulation
#endif
            scores << "," << camera.smallCounter() << ","
                   << camera.mediumCounter() << ","
                   << camera.largeCounter() << "\n";
            scores.flush();
            if (!scores) throw std::runtime_error("Failed writing focus score.");

            std::cout << "[" << pass << "] image " << index
                      << " sharpness=" << score << "\n";
        };

        // Preserve scores and actual commanded counters from the forward scan only.
        std::vector<std::pair<int,double>> mediumScores;
        const bool mediumOnly = searchLimits.largeSteps==0 && searchLimits.smallSteps==0;
        const double initialScore = measureSharpness(initialCapture);
        if (mediumOnly) mediumScores.emplace_back(camera.mediumCounter(),initialScore);
        logScore(0, "initial_zero", 'l', initialScore);
        int nextImageIndex = 1;

        auto move = [&](FocusDirection direction, FocusStepSize size,
                        int movements)
        {
            performFocusMovements(camera, direction, size, movements,
                                  focusTiming, applyDelays);
        };

        auto captureScore = [&](const std::string& pass,
                                FocusStepSize size) -> FocusSearchSample
        {
            const char step = size == FocusStepSize::Large ? 'l'
                            : size == FocusStepSize::Medium ? 'm' : 's';
            const int index = nextImageIndex++;
            const CaptureResult result = captureAndLog(
                index, 'f', step, 1, pass);
            const double score = measureSharpness(result);
            logScore(index, pass, step, score);
            if (mediumOnly && size==FocusStepSize::Medium)
                mediumScores.emplace_back(camera.mediumCounter(),score);
            return {index, score};
        };

        const FocusSearchResult search = runAdaptiveFocusSearch(
            {0, initialScore}, searchLimits, move, captureScore);

        const FocusSearchSample best = search.finalBest;
        // The lens stays at the last forward sample. The peak comes from the
        // recorded forward scores, not from the current lens position.
        bool fractionalValid = false;
        MediumPeak fractionalPeak{};
        std::string fractionalError;
        try {
            fractionalPeak = estimateMediumPeak(mediumScores);
            if (fractionalPeak.counter != best.imageIndex ||
                fractionalPeak.counter + search.stepsPastFinalBest != camera.mediumCounter())
                throw std::runtime_error("Forward peak/capture counters do not agree");
            fractionalValid = true;
        } catch (const std::exception& e) { fractionalError = e.what(); }
        adaptiveConfirmed = search.finalPassBracketed && fractionalValid;

        std::ofstream result(logger.directory() / "focus_peak.txt");
        if (!result) throw std::runtime_error("Could not save focus_peak.txt.");
        result << "best_image_index=" << best.imageIndex << "\n"
               << "best_sharpness_score=" << best.score << "\n"
               << "search_direction=forward_only\n"
               << "return_near_commands=0\n"
               << "return_verification_performed=0\n"
               << "final_pass_bracketed_peak=" << search.finalPassBracketed << "\n"
               << "best_final_pass_image_index=" << best.imageIndex << "\n"
               << "best_final_pass_sharpness=" << best.score << "\n"
               << "final_medium_counter=" << camera.mediumCounter() << "\n"
               << "steps_past_peak=" << search.stepsPastFinalBest << "\n"
               << "peak_confirmed=" << adaptiveConfirmed << "\n"
               << "reference_image_index="
               << (adaptiveConfirmed ? best.imageIndex : -1) << "\n"
               << "search_images_evaluated=" << search.captures << "\n"
               << "evaluated_images=" << nextImageIndex << "\n"
               << "score_is_synthetic=" << (!useRealCamera) << "\n";
        if (mediumOnly)
        {
            result << "fractional_peak_valid=" << fractionalValid << "\n";
            if (fractionalValid)
                result << std::setprecision(15) << "peak_medium_counter=" << fractionalPeak.counter << "\n"
                       << "interpolated_medium_counter=" << fractionalPeak.fractional << "\n";
            else result << "fractional_peak_error=" << fractionalError << "\n";
        }
        std::cout << "\nBest "
                  << (useRealCamera ? "captured image" : "synthetic sample")
                  << ": " << best.imageIndex
                  << ", sharpness=" << best.score << "\n";
        std::cout << "Forward scan stopped at medium counter "
                  << camera.mediumCounter() << "; no return-to-peak capture.\n";
        if (adaptiveConfirmed)
        {
            std::cout << "Forward peak validation PASSED ("
                      << nextImageIndex << " total samples).\n";
        }
        else
        {
            std::cerr << "WARNING: Forward peak validation FAILED: "
                      << (!search.finalPassBracketed ? "Peak not bracketed by the required declines" : fractionalError)
                      << ". See focus_peak.txt.\n";
        }
        if (fractionalValid)
            std::cout << "Forward peak counter: " << fractionalPeak.counter
                      << " | interpolated: " << std::setprecision(10) << fractionalPeak.fractional << "\n";
        if (measurement)
        {
            std::ofstream measurementFile(logger.directory() / "measurement_result.txt");
            if (!measurementFile) throw std::runtime_error("Cannot create measurement_result.txt");
            measurementFile << std::setprecision(15)
                            << "calibration=" << calibrationPath.string() << "\n"
                            << "roi_mode="<<(centralROI?centerROIProtocol:"manual")<<"\n"
                            << "calibration_min_mm=" << distanceCalibration->minDistance() << "\n"
                            << "calibration_max_mm=" << distanceCalibration->maxDistance() << "\n"
                            << "peak_confirmed=" << adaptiveConfirmed << "\n"
                            << "return_verification_performed=0\n"
                            << "final_pass_bracketed_peak=" << search.finalPassBracketed << "\n"
                            << "final_medium_counter=" << camera.mediumCounter() << "\n"
                            << "fractional_peak_valid=" << fractionalValid << "\n";
            if (fractionalValid)
                measurementFile << "peak_medium_counter=" << fractionalPeak.counter << "\n"
                                << "interpolated_medium_counter=" << fractionalPeak.fractional << "\n";
            const bool valid=adaptiveConfirmed && fractionalValid && distanceCalibration->contains(fractionalPeak.fractional);
            std::cout << "\n--- Measurement results ---\n";
            if (valid)
            {
                const double linear=distanceCalibration->estimate(fractionalPeak.fractional);
                const double reciprocal=distanceCalibration->estimateReciprocal(fractionalPeak.fractional);
                const auto& model=distanceCalibration->reciprocalModel();
                measurementFile << "status=estimated\nprimary_model=reciprocal_distance\n"
                                << "estimated_distance_mm=" << reciprocal << "\n"
                                << "piecewise_linear_distance_mm=" << linear << "\n"
                                << "model_difference_mm=" << std::abs(reciprocal-linear) << "\n"
                                << "reciprocal_a=" << model.a << "\nreciprocal_b=" << model.b << "\n";
                std::cout << std::fixed << std::setprecision(1)
                          << "Estimated distance (reciprocal): " << reciprocal << " mm\n"
                          << "Piecewise linear comparison:     " << linear << " mm\n"
                          << "Calibration reference range:     " << distanceCalibration->minDistance()
                          << "-" << distanceCalibration->maxDistance() << " mm\n";
                std::cout << "Difference between models:       " << std::abs(reciprocal-linear) << " mm\n";
                std::cout << "Prototype estimate; independent distance accuracy is not established.\n";
            }
            else
            {
                const std::string reason = !search.finalPassBracketed ? "Forward peak not bracketed by the required declines" :
                    !fractionalValid ? fractionalError : "Focus counter outside calibrated range";
                measurementFile << "status=rejected\nreason=" << reason << "\n";
                std::cerr << "No distance reported: " << reason << "\n";
                adaptiveConfirmed=false;
            }
            if (!measurementFile) throw std::runtime_error("Failed writing measurement result");
        }
    }

    camera.printCounters();

    std::cout << "Results: " << logger.directory().string() << "\n";
    return adaptiveConfirmed ? 0 : 2;
}

int main()
{
    try
    {
        return run();
    }
    catch (const std::exception& e)
    {
        std::cerr << "\nEOSMAN stopped: " << e.what() << "\n";
        return 1;
    }
}
