#pragma once

#include "crop_source.h"

#include <opencv2/core.hpp>
#include <vector>

namespace blend {

// Multi-band blend of N float BGRA image crops using a label map.
// source: yields each CV_32FC4 crop, called at most once per image, only for
// images that own some territory; rects: each crop's placement in canvas
// coordinates (same size as the crop).
// label_map: canvas-sized CV_16UC1, 0=no image, 1..N=winning image (1-based).
// Returns canvas-sized CV_8UC4 BGRA.
cv::Mat multiBandBlend(const CropSource& source,
                       const std::vector<cv::Rect>& rects,
                       const cv::Mat& label_map, int num_bands = 5);

// Convenience for crops already in memory.
cv::Mat multiBandBlend(const std::vector<cv::Mat>& crops,
                       const std::vector<cv::Rect>& rects,
                       const cv::Mat& label_map, int num_bands = 5);

} // namespace blend
