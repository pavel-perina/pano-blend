#pragma once

#include <opencv2/core.hpp>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace tiffio {

// Sentinel for "position not specified" — offsets themselves may be any
// value, including negative (e.g. after a -f canvas shift).
inline constexpr int kNoPos = std::numeric_limits<int>::min();

struct TiffImage {
    cv::Mat     mat;            // CV_32FC4 float BGRA (image crop, NOT full canvas);
                                // empty from readTiffInfo
    int         width = 0;      // image size, set even when mat is not loaded
    int         height = 0;
    int         bits = 8;       // bits per sample in the file (8 or 16)
    int         x = 0;         // x offset in canvas (from tags or -xoff)
    int         y = 0;         // y offset in canvas (from tags or -yoff)
    int         canvas_w = 0;  // Pixar IMAGEFULLWIDTH tag (0 = not set)
    int         canvas_h = 0;  // Pixar IMAGEFULLLENGTH tag (0 = not set)
    bool        grayscale = false;  // true if source was grayscale (R=G=B internally)
    std::vector<uint8_t> icc;       // embedded ICC profile (empty = none)
    std::string path;
};

// Read a TIFF file and return it with placement metadata.
// Supports 8-bit and 16-bit, grayscale/gray+alpha/RGB/RGBA.
// All formats are converted to CV_32FC4 BGRA float [0,1].
// Grayscale images get R=G=B=gray and grayscale flag set.
// xoff / yoff: override position (may be negative); kNoPos means read from
// TIFF tags (default 0).
TiffImage readTiff(const std::string& path, int xoff = kNoPos, int yoff = kNoPos);

// Same checks and metadata as readTiff, but reads only the header (mat stays
// empty): placement is planned for all images before any pixels are loaded.
TiffImage readTiffInfo(const std::string& path, int xoff = kNoPos, int yoff = kNoPos);

// Compute full canvas dimensions from a set of images (headers are enough).
cv::Size canvasSize(const std::vector<TiffImage>& images);

// The ICC profile to embed in an RGB composite of |images|: the first one
// present. Pixels are never colour-converted, so |warning| is set when some
// image's profile differs (or is missing), or when the profile is not an RGB
// one (nothing is returned then — it would be invalid in an RGB file).
std::vector<uint8_t> outputIccProfile(const std::vector<TiffImage>& images,
                                      std::string& warning);

// Write a mat to a TIFF file (Deflate compressed with horizontal predictor,
// alpha-tagged).  Accepts CV_8U or CV_16U (written at that depth) or
// CV_32F (auto-converted to 8-bit) with 1, 3 or 4 channels.
// compression: 1=fastest … 9=smallest (zlib level; default 1 — the predictor
// recovers most of the ratio and higher levels cost seconds on big canvases).
// icc: ICC profile to embed (empty = none).
void writeTiff(const std::string& path, const cv::Mat& mat, int compression = 1,
               const std::vector<uint8_t>& icc = {});

} // namespace tiffio
