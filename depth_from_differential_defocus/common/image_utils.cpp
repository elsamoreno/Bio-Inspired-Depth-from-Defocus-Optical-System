#include "image_utils.h"

#include <algorithm>
#include <cctype>
#include <optional>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

namespace
{
    bool isSupportedImage(const fs::path& path)
    {
        std::string extension = path.extension().string();
        std::transform(
            extension.begin(),
            extension.end(),
            extension.begin(),
            [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

        return extension == ".jpg"
            || extension == ".jpeg"
            || extension == ".png"
            || extension == ".bmp"
            || extension == ".tif"
            || extension == ".tiff";
    }

    std::optional<long long> lastNumberInStem(const fs::path& path)
    {
        const std::string stem = path.stem().string();

        std::size_t end = stem.size();
        while (end > 0 && !std::isdigit(static_cast<unsigned char>(stem[end - 1])))
            --end;

        if (end == 0)
            return std::nullopt;

        std::size_t begin = end;
        while (begin > 0 && std::isdigit(static_cast<unsigned char>(stem[begin - 1])))
            --begin;

        try
        {
            return std::stoll(stem.substr(begin, end - begin));
        }
        catch (...)
        {
            return std::nullopt;
        }
    }
}

std::vector<fs::path> getSortedImages(const fs::path& folder)
{
    if (!fs::exists(folder) || !fs::is_directory(folder))
        throw std::runtime_error("Image folder does not exist: " + folder.string());

    std::vector<fs::path> images;

    for (const auto& entry : fs::directory_iterator(folder))
    {
        if (entry.is_regular_file() && isSupportedImage(entry.path()))
            images.push_back(entry.path());
    }

    std::sort(
        images.begin(),
        images.end(),
        [](const fs::path& a, const fs::path& b)
        {
            const auto numberA = lastNumberInStem(a);
            const auto numberB = lastNumberInStem(b);

            if (numberA && numberB && *numberA != *numberB)
                return *numberA < *numberB;

            if (numberA && !numberB)
                return true;

            if (!numberA && numberB)
                return false;

            return a.filename().string() < b.filename().string();
        });

    return images;
}

cv::Rect createCentralROI(
    const cv::Size& imageSize,
    double widthFraction,
    double heightFraction)
{
    if (imageSize.width <= 0 || imageSize.height <= 0)
        throw std::invalid_argument("Invalid image size.");

    if (!(widthFraction > 0.0 && widthFraction <= 1.0)
        || !(heightFraction > 0.0 && heightFraction <= 1.0))
    {
        throw std::invalid_argument("ROI fractions must be in (0, 1].");
    }

    const int width = static_cast<int>(imageSize.width * widthFraction);
    const int height = static_cast<int>(imageSize.height * heightFraction);

    return cv::Rect(
        (imageSize.width - width) / 2,
        (imageSize.height - height) / 2,
        width,
        height);
}

cv::Rect selectAnalysisROI(
    const cv::Mat& image,
    const std::string& windowName)
{
    if (image.empty())
        throw std::invalid_argument("Cannot select an ROI from an empty image.");

    constexpr int maxWidth = 1400;
    constexpr int maxHeight = 900;

    const double scaleX = static_cast<double>(maxWidth) / image.cols;
    const double scaleY = static_cast<double>(maxHeight) / image.rows;
    const double scale = std::min({1.0, scaleX, scaleY});

    cv::Mat displayImage;
    cv::resize(image, displayImage, cv::Size(), scale, scale, cv::INTER_AREA);

    const cv::Rect displayROI = cv::selectROI(
        windowName,
        displayImage,
        false,
        false);

    cv::destroyWindow(windowName);

    if (displayROI.width <= 0 || displayROI.height <= 0)
        throw std::runtime_error("ROI selection cancelled or invalid.");

    cv::Rect originalROI(
        static_cast<int>(displayROI.x / scale),
        static_cast<int>(displayROI.y / scale),
        static_cast<int>(displayROI.width / scale),
        static_cast<int>(displayROI.height / scale));

    originalROI = originalROI & cv::Rect(0, 0, image.cols, image.rows);
    return originalROI;
}
