#pragma once

#include <opencv2/core.hpp>
#include <functional>

// Delivers image i's CV_32FC4 BGRA crop on demand. Both passes (seams, then
// blend) ask for one image at a time and drop it before asking for the next,
// so a source that reads from disk keeps memory independent of image count.
using CropSource = std::function<cv::Mat(int)>;
