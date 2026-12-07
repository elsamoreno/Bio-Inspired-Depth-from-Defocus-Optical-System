
#pragma once

#include "ICamera.h"
#include "EDSDK.h"

#include <string>
#include <sstream>
#include <stdexcept>
#include <filesystem>
#include <chrono>
#include <thread>
#include <mutex>
#include <iomanip>
#include <algorithm>
#include <cctype>
#include <system_error>
#include <vector>

class CanonCamera final : public ICamera
{
private:
    EdsCameraRef camera_ = nullptr;

    bool sessionOpen_ = false;
    bool liveViewEnabled_ = false;

    EdsUInt32 originalEvfOutput_ = 0;
    EdsUInt32 originalSaveTo_ = 0;
    bool captureSetupReady_ = false;

    std::string cameraName_;

    static std::string errorMessage(EdsError error)
    {
        std::ostringstream ss;

        ss << "EDSDK error 0x"
        << std::hex << error;

        switch (error)
        {
            case EDS_ERR_DEVICE_BUSY:
                ss << " (Camera is busy)";
                break;

            case EDS_ERR_TAKE_PICTURE_CARD_NG:
                ss << " (Camera storage/card error)";
                break;

            case EDS_ERR_TAKE_PICTURE_NO_CARD_NG:
                ss << " (No memory card detected)";
                break;

            case EDS_ERR_TAKE_PICTURE_CARD_PROTECT_NG:
                ss << " (Memory card is write-protected)";
                break;

            case EDS_ERR_TAKE_PICTURE_AF_NG:
                ss << " (Autofocus failed)";
                break;

            default:
                break;
        }

        return ss.str();
    }

    static EdsUInt32 focusCommand(
        FocusDirection direction,
        FocusStepSize stepSize
    )
    {
        if (direction == FocusDirection::Near)
        {
            switch (stepSize)
            {
                case FocusStepSize::Small:
                    return kEdsEvfDriveLens_Near1;

                case FocusStepSize::Medium:
                    return kEdsEvfDriveLens_Near2;

                case FocusStepSize::Large:
                    return kEdsEvfDriveLens_Near3;
            }
        }
        else if (direction == FocusDirection::Far)
        {
            switch (stepSize)
            {
                case FocusStepSize::Small:
                    return kEdsEvfDriveLens_Far1;

                case FocusStepSize::Medium:
                    return kEdsEvfDriveLens_Far2;

                case FocusStepSize::Large:
                    return kEdsEvfDriveLens_Far3;
            }
        }

        throw std::invalid_argument(
            "Invalid focus direction or step size."
        );
    }


    // State shared between capture() and the EDSDK callback.
    std::mutex transferMutex_;

    bool waitingForTransfer_ = false;
    bool transferFinished_ = false;
    bool transferSucceeded_ = false;

    std::filesystem::path pendingImagePath_;
    std::string transferError_;

    void downloadTransfer(EdsDirectoryItemRef item)
    {
        EdsDirectoryItemInfo info{};

        EdsError result = EdsGetDirectoryItemInfo(
            item,
            &info
        );

        if (result != EDS_ERR_OK)
        {
            EdsDownloadCancel(item);

            std::lock_guard<std::mutex> lock(transferMutex_);
            transferError_ = errorMessage(result);
            transferSucceeded_ = false;
            transferFinished_ = true;
            waitingForTransfer_ = false;
            return;
        }

        // We want JPEG images, not RAW files.
        std::string extension =
            std::filesystem::path(info.szFileName)
                .extension()
                .string();

        std::transform(
            extension.begin(),
            extension.end(),
            extension.begin(),
            [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            }
        );

        if (extension != ".jpg" && extension != ".jpeg")
        {
            EdsDownloadCancel(item);
            return;
        }

        std::lock_guard<std::mutex> lock(transferMutex_);

        if (!waitingForTransfer_)
        {
            EdsDownloadCancel(item);
            return;
        }

        EdsStreamRef stream = nullptr;

        // Download to a temporary file. A failed transfer must not leave a
        // truncated JPEG that could be mistaken for a successful capture.
        const std::filesystem::path temporaryPath =
            pendingImagePath_.string() + ".part";
        const std::string filename = temporaryPath.string();
        bool createdTemporaryFile = false;

        // CreateNew prevents overwriting an existing image.
        result = EdsCreateFileStream(
            filename.c_str(),
            kEdsFileCreateDisposition_CreateNew,
            kEdsAccess_ReadWrite,
            &stream
        );

        if (result == EDS_ERR_OK)
        {
            createdTemporaryFile = true;
            result = EdsDownload(
                item,
                info.size,
                stream
            );
        }

        if (result == EDS_ERR_OK)
        {
            result = EdsDownloadComplete(item);
        }
        else
        {
            EdsDownloadCancel(item);
        }

        if (stream != nullptr)
        {
            EdsRelease(stream);
        }

        if (result == EDS_ERR_OK)
        {
            std::error_code fileError;
            const bool nonempty =
                std::filesystem::is_regular_file(temporaryPath, fileError) &&
                std::filesystem::file_size(temporaryPath, fileError) > 0 &&
                !fileError;

            if (nonempty)
            {
                std::filesystem::rename(
                    temporaryPath, pendingImagePath_, fileError
                );
            }

            if (!nonempty || fileError)
            {
                transferError_ = fileError
                    ? "Could not finalize JPEG transfer: " + fileError.message()
                    : "JPEG transfer produced an empty temporary file.";
                result = 1;
            }
        }

        if (result != EDS_ERR_OK && createdTemporaryFile)
        {
            std::error_code cleanupError;
            std::filesystem::remove(temporaryPath, cleanupError);
        }

        transferSucceeded_ = (result == EDS_ERR_OK);
        transferFinished_ = true;
        waitingForTransfer_ = false;

        if (!transferSucceeded_ && transferError_.empty())
        {
            transferError_ = errorMessage(result);
        }
    }

    static EdsError EDSCALLBACK onObjectEvent(
        EdsObjectEvent event,
        EdsBaseRef object,
        EdsVoid* context
    )
    {
        auto* self = static_cast<CanonCamera*>(context);

        if (event == kEdsObjectEvent_DirItemRequestTransfer &&
            object != nullptr)
        {
            try
            {
                if (self != nullptr)
                {
                    self->downloadTransfer(
                        static_cast<EdsDirectoryItemRef>(object)
                    );
                }
                else
                {
                    EdsDownloadCancel(
                        static_cast<EdsDirectoryItemRef>(object)
                    );
                }
            }
            catch (const std::exception& e)
            {
                EdsDownloadCancel(
                    static_cast<EdsDirectoryItemRef>(object)
                );

                if (self != nullptr)
                {
                    std::lock_guard<std::mutex> lock(
                        self->transferMutex_
                    );

                    self->transferError_ = e.what();
                    self->transferSucceeded_ = false;
                    self->transferFinished_ = true;
                    self->waitingForTransfer_ = false;
                }
            }
        }

        if (object != nullptr)
        {
            EdsRelease(object);
        }

        return EDS_ERR_OK;
    }



public:
    enum class LiveViewFrameStatus
    {
        Ready,
        NotReady,
        Failed
    };

    CanonCamera() = default;

    CanonCamera(const CanonCamera&) = delete;
    CanonCamera& operator=(const CanonCamera&) = delete;

    ~CanonCamera() override
    {
        disconnect();
    }

    bool connect(std::string& error)
    {
        disconnect();
        error.clear();

        EdsCameraListRef cameraList = nullptr;

        EdsError result = EdsGetCameraList(&cameraList);

        if (result != EDS_ERR_OK)
        {
            error = errorMessage(result);
            return false;
        }

        EdsUInt32 cameraCount = 0;

        result = EdsGetChildCount(
            cameraList,
            &cameraCount
        );

        if (result != EDS_ERR_OK)
        {
            EdsRelease(cameraList);
            error = errorMessage(result);
            return false;
        }

        if (cameraCount == 0)
        {
            EdsRelease(cameraList);
            error = "No Canon camera detected.";
            return false;
        }

        result = EdsGetChildAtIndex(
            cameraList,
            0,
            &camera_
        );

        EdsRelease(cameraList);

        if (result != EDS_ERR_OK || camera_ == nullptr)
        {
            error = result != EDS_ERR_OK
                ? errorMessage(result)
                : "Camera reference was null.";

            disconnect();
            return false;
        }

        result = EdsOpenSession(camera_);

        if (result != EDS_ERR_OK)
        {
            error = errorMessage(result);
            disconnect();
            return false;
        }

        sessionOpen_ = true;

        // Register the image-transfer callback.
        result = EdsSetObjectEventHandler(
            camera_,
            kEdsObjectEvent_DirItemRequestTransfer,
            &CanonCamera::onObjectEvent,
            this
        );

        if (result != EDS_ERR_OK)
        {
            error = errorMessage(result);
            disconnect();
            return false;
        }

        EdsDeviceInfo deviceInfo{};

        result = EdsGetDeviceInfo(
            camera_,
            &deviceInfo
        );

        cameraName_ = result == EDS_ERR_OK
            ? deviceInfo.szDeviceDescription
            : "Unknown Canon camera";

        return true;
    }

    bool startLiveView(std::string& error)
    {
        error.clear();

        if (!sessionOpen_)
        {
            error = "No camera session is open.";
            return false;
        }

        if (liveViewEnabled_)
        {
            return true;
        }

        EdsUInt32 outputDevice = 0;

        EdsError result = EdsGetPropertyData(
            camera_,
            kEdsPropID_Evf_OutputDevice,
            0,
            sizeof(outputDevice),
            &outputDevice
        );

        if (result != EDS_ERR_OK)
        {
            error = errorMessage(result);
            return false;
        }

        originalEvfOutput_ = outputDevice;

        outputDevice |= kEdsEvfOutputDevice_PC;

        result = EdsSetPropertyData(
            camera_,
            kEdsPropID_Evf_OutputDevice,
            0,
            sizeof(outputDevice),
            &outputDevice
        );

        if (result != EDS_ERR_OK)
        {
            error = errorMessage(result);
            return false;
        }

        liveViewEnabled_ = true;
        return true;
    }

    // Download one Live View JPEG without taking a photograph. The caller
    // decides whether to display it; this class remains independent of OpenCV.
    LiveViewFrameStatus downloadLiveViewFrame(
        std::vector<unsigned char>& jpeg,
        std::string& error)
    {
        jpeg.clear();
        error.clear();

        if (!sessionOpen_ || !liveViewEnabled_)
        {
            error = "A connected camera with PC Live View is required.";
            return LiveViewFrameStatus::Failed;
        }

        EdsStreamRef stream = nullptr;
        EdsEvfImageRef evfImage = nullptr;

        const auto releaseResources = [&]() {
            if (evfImage != nullptr)
            {
                EdsRelease(evfImage);
                evfImage = nullptr;
            }
            if (stream != nullptr)
            {
                EdsRelease(stream);
                stream = nullptr;
            }
        };

        EdsError result = EdsCreateMemoryStream(0, &stream);
        if (result == EDS_ERR_OK)
        {
            result = EdsCreateEvfImageRef(stream, &evfImage);
        }
        if (result == EDS_ERR_OK)
        {
            result = EdsDownloadEvfImage(camera_, evfImage);
        }

        // Canon commonly needs a few attempts after enabling Live View.
        if (result == EDS_ERR_OBJECT_NOTREADY)
        {
            releaseResources();
            return LiveViewFrameStatus::NotReady;
        }

        EdsUInt64 byteCount = 0;
        EdsVoid* data = nullptr;
        if (result == EDS_ERR_OK)
        {
            result = EdsGetLength(stream, &byteCount);
        }
        if (result == EDS_ERR_OK)
        {
            result = EdsGetPointer(stream, &data);
        }

        if (result != EDS_ERR_OK)
        {
            error = "Cannot download Canon Live View: " +
                    errorMessage(result);
            releaseResources();
            return LiveViewFrameStatus::Failed;
        }

        // Guard against an empty or implausibly large frame before casting
        // to the int-sized buffer required by OpenCV's imdecode().
        if (data == nullptr || byteCount == 0 ||
            byteCount > 32ULL * 1024ULL * 1024ULL)
        {
            error = "Canon returned an empty or invalid Live View frame.";
            releaseResources();
            return LiveViewFrameStatus::Failed;
        }

        const auto* first = static_cast<const unsigned char*>(data);
        jpeg.assign(first, first + static_cast<std::size_t>(byteCount));
        releaseResources();
        return LiveViewFrameStatus::Ready;
    }

    void stopLiveView() noexcept
    {
        if (sessionOpen_ && liveViewEnabled_)
        {
            EdsSetPropertyData(
                camera_,
                kEdsPropID_Evf_OutputDevice,
                0,
                sizeof(originalEvfOutput_),
                &originalEvfOutput_
            );

            liveViewEnabled_ = false;
        }
    }

    void disconnect() noexcept
    {
        if (camera_ != nullptr)
        {
            EdsSetObjectEventHandler(
                camera_,
                kEdsObjectEvent_DirItemRequestTransfer,
                nullptr,
                nullptr
                );

            stopLiveView();

            if (sessionOpen_ && captureSetupReady_)
            {
                EdsSetPropertyData(
                    camera_,
                    kEdsPropID_SaveTo,
                    0,
                    sizeof(originalSaveTo_),
                    &originalSaveTo_
                );

                captureSetupReady_ = false;
            }

            if (sessionOpen_)
            {
                EdsCloseSession(camera_);
                sessionOpen_ = false;
            }

            EdsRelease(camera_);
            camera_ = nullptr;
        }

        cameraName_.clear();
        liveViewEnabled_ = false;
    }

    bool isConnected() const
    {
        return sessionOpen_;
    }

    const std::string& getCameraName() const
    {
        return cameraName_;
    }

    void moveFocus(
        FocusDirection direction,
        FocusStepSize stepSize,
        int movements
    ) override
    {
        if (!sessionOpen_)
        {
            throw std::runtime_error(
                "Cannot focus: camera not connected."
            );
        }

        if (!liveViewEnabled_)
        {
            throw std::runtime_error(
                "Cannot focus: Live View not enabled."
            );
        }

        if (movements < 0)
        {
            throw std::invalid_argument(
                "Movements cannot be negative."
            );
        }

        EdsUInt32 command = focusCommand(
            direction,
            stepSize
        );

        for (int i = 0; i < movements; ++i)
        {
            EdsError result = EdsSendCommand(
                camera_,
                kEdsCameraCommand_DriveLensEvf,
                command
            );

            if (result != EDS_ERR_OK)
            {
                throw std::runtime_error(
                    "Focus movement failed: " +
                    errorMessage(result)
                );
            }
        }
    }


    bool prepareCapture(std::string& error)
    {
        error.clear();

        if (!sessionOpen_)
        {
            error = "No camera session is open.";
            return false;
        }

        if (captureSetupReady_)
        {
            return true;
        }

        // Remember the camera's original save destination.
        EdsUInt32 currentSaveTo = 0;

        EdsError result = EdsGetPropertyData(
            camera_,
            kEdsPropID_SaveTo,
            0,
            sizeof(currentSaveTo),
            &currentSaveTo
        );

        if (result != EDS_ERR_OK)
        {
            error = errorMessage(result);
            return false;
        }

        // Tell the camera to send images to the computer.
        EdsUInt32 saveTo = kEdsSaveTo_Host;

        result = EdsSetPropertyData(
            camera_,
            kEdsPropID_SaveTo,
            0,
            sizeof(saveTo),
            &saveTo
        );

        if (result != EDS_ERR_OK)
        {
            error = errorMessage(result);
            return false;
        }

        // Tell the camera that the computer has storage available.
        EdsCapacity capacity = {
            0x7FFFFFFF,
            0x1000,
            1
        };

        result = EdsSetCapacity(
            camera_,
            capacity
        );

        if (result != EDS_ERR_OK)
        {
            // Attempt to restore the original destination.
            EdsSetPropertyData(
                camera_,
                kEdsPropID_SaveTo,
                0,
                sizeof(currentSaveTo),
                &currentSaveTo
            );

            error = errorMessage(result);
            return false;
        }

        originalSaveTo_ = currentSaveTo;
        captureSetupReady_ = true;

        return true;
    }



    
    CaptureResult capture(
        int imageIndex,
        const std::filesystem::path& outputDirectory
    ) override
    {
        if (!sessionOpen_)
        {
            return {
                CaptureStatus::Failed,
                {},
                "Camera not connected."
            };
        }

        if (imageIndex < 0)
        {
            return {
                CaptureStatus::Failed,
                {},
                "Invalid image index."
            };
        }

        std::string error;

        if (!prepareCapture(error))
        {
            return {
                CaptureStatus::Failed,
                {},
                "Capture setup failed: " + error
            };
        }

        try
        {
            std::filesystem::create_directories(
                outputDirectory
            );
        }
        catch (const std::exception& e)
        {
            return {
                CaptureStatus::Failed,
                {},
                e.what()
            };
        }

        // Generate focus_000.jpg, focus_001.jpg, etc.
        std::ostringstream filename;

        filename << "focus_"
                 << std::setfill('0')
                 << std::setw(3)
                 << imageIndex
                 << ".jpg";

        std::filesystem::path imagePath =
            outputDirectory / filename.str();

        // Preserve existing captures and inspect stale .part files manually.
        std::error_code pathError;
        const bool finalExists = std::filesystem::exists(imagePath, pathError);
        if (pathError)
        {
            return { CaptureStatus::Failed, {}, pathError.message() };
        }

        const std::filesystem::path partialPath = imagePath.string() + ".part";
        const bool partialExists = std::filesystem::exists(partialPath, pathError);
        if (pathError)
        {
            return { CaptureStatus::Failed, {}, pathError.message() };
        }
        if (finalExists || partialExists)
        {
            return {
                CaptureStatus::Failed,
                {},
                "Image filename already exists (or has a .part file): " +
                    imagePath.string()
            };
        }

        {
            std::lock_guard<std::mutex> lock(transferMutex_);

            pendingImagePath_ = imagePath;

            waitingForTransfer_ = true;
            transferFinished_ = false;
            transferSucceeded_ = false;
            transferError_.clear();
        }

        // Trigger the shutter without requesting autofocus.
        EdsError result = EdsSendCommand(
            camera_,
            kEdsCameraCommand_PressShutterButton,
            kEdsCameraCommand_ShutterButton_Completely_NonAF
        );

        // Always release the shutter button.
        EdsError releaseResult = EdsSendCommand(
            camera_,
            kEdsCameraCommand_PressShutterButton,
            kEdsCameraCommand_ShutterButton_OFF
        );

        if (result != EDS_ERR_OK ||
            releaseResult != EDS_ERR_OK)
        {
            std::lock_guard<std::mutex> lock(transferMutex_);

            waitingForTransfer_ = false;

            const bool pressFailed = (result != EDS_ERR_OK);

            const EdsError failedError =
                pressFailed ? result : releaseResult;

            const std::string operation =
                pressFailed ? "Shutter press" : "Shutter release";

            return {
                CaptureStatus::Failed,
                {},
                operation + " failed: " +
                    errorMessage(failedError)
            };
        }

        // Allow up to 30 seconds for the camera transfer.
        const auto deadline =
            std::chrono::steady_clock::now() +
            std::chrono::seconds(30);

        while (std::chrono::steady_clock::now() < deadline)
        {
            // Required for receiving EDSDK events
            // in a console application.
            result = EdsGetEvent();

            if (result != EDS_ERR_OK)
            {
                std::lock_guard<std::mutex> lock(
                    transferMutex_
                );

                waitingForTransfer_ = false;

                return {
                    CaptureStatus::Failed,
                    {},
                    "Event processing failed: " +
                        errorMessage(result)
                };
            }

            bool finished = false;
            bool succeeded = false;
            std::string transferError;

            {
                std::lock_guard<std::mutex> lock(
                    transferMutex_
                );

                finished = transferFinished_;
                succeeded = transferSucceeded_;
                transferError = transferError_;
            }

            if (finished)
            {
                std::error_code fileError;

                bool validFile =
                    succeeded &&
                    std::filesystem::is_regular_file(
                        imagePath, fileError
                    ) &&
                    std::filesystem::file_size(
                        imagePath, fileError
                    ) > 0 &&
                    !fileError;

                if (validFile)
                {
                    return {
                        CaptureStatus::Saved,
                        imagePath,
                        ""
                    };
                }

                return {
                    CaptureStatus::Failed,
                    {},
                    transferError.empty()
                        ? "JPEG transfer produced no valid file."
                        : transferError
                };
            }

            std::this_thread::sleep_for(
                std::chrono::milliseconds(25)
            );
        }

        {
            std::lock_guard<std::mutex> lock(transferMutex_);
            waitingForTransfer_ = false;
        }

        return {
            CaptureStatus::Failed,
            {},
            "Timed out waiting for JPEG transfer."
        };
    }

};
