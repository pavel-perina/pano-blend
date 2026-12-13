#include "tiff_io.h"

#include <opencv2/imgproc.hpp>
#include <tiffio.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace tiffio {

// Register Pixar private tags so libtiff doesn't warn about them.
static void registerPixarTags(TIFF* tif) {
    // field_name must be non-const char* per the C struct definition.
    static char kFW[] = "PixarImageFullWidth";
    static char kFH[] = "PixarImageFullLength";
    static const TIFFFieldInfo info[] = {
        { 33300, 1, 1, TIFF_LONG, FIELD_CUSTOM, 1, 0, kFW },
        { 33301, 1, 1, TIFF_LONG, FIELD_CUSTOM, 1, 0, kFH },
    };
    TIFFMergeFieldInfo(tif, info, 2);
}

namespace {

struct TiffCloser { void operator()(TIFF* t) const { TIFFClose(t); } };
using TiffPtr = std::unique_ptr<TIFF, TiffCloser>;

TiffPtr openTiff(const std::string& path) {
    TiffPtr tif(TIFFOpen(path.c_str(), "r"));
    if (!tif) throw std::runtime_error("Cannot open: " + path);
    registerPixarTags(tif.get());
    return tif;
}

struct Header {
    uint32_t w = 0, h = 0;
    uint16_t spp = 1, bps = 8, photo = PHOTOMETRIC_MINISBLACK;
    bool is_gray = false, has_alpha = false;
};

// Read and validate the layout: everything decodeRow() cannot handle is
// rejected here with a clear error instead of being silently misread.
Header readHeader(TIFF* tif, const std::string& path) {
    Header hd;
    TIFFGetField(tif, TIFFTAG_IMAGEWIDTH,      &hd.w);
    TIFFGetField(tif, TIFFTAG_IMAGELENGTH,     &hd.h);
    TIFFGetField(tif, TIFFTAG_SAMPLESPERPIXEL, &hd.spp);
    TIFFGetField(tif, TIFFTAG_BITSPERSAMPLE,   &hd.bps);
    TIFFGetField(tif, TIFFTAG_PHOTOMETRIC,     &hd.photo);

    if (hd.bps != 8 && hd.bps != 16)
        throw std::runtime_error(std::format(
            "'{}': {}-bit not supported (only 8 and 16)", path, hd.bps));
    if (TIFFIsTiled(tif))
        throw std::runtime_error(std::format(
            "'{}': tiled TIFF not supported (strip layout only)", path));
    uint16_t planar = PLANARCONFIG_CONTIG;
    TIFFGetFieldDefaulted(tif, TIFFTAG_PLANARCONFIG, &planar);
    if (planar != PLANARCONFIG_CONTIG && hd.spp > 1)
        throw std::runtime_error(std::format(
            "'{}': planar (separate-channel) TIFF not supported", path));
    uint16_t sample_fmt = SAMPLEFORMAT_UINT;
    TIFFGetFieldDefaulted(tif, TIFFTAG_SAMPLEFORMAT, &sample_fmt);
    if (sample_fmt != SAMPLEFORMAT_UINT && sample_fmt != SAMPLEFORMAT_VOID)
        throw std::runtime_error(std::format(
            "'{}': sample format {} not supported (unsigned integer only)",
            path, sample_fmt));

    hd.is_gray = (hd.photo == PHOTOMETRIC_MINISBLACK || hd.photo == PHOTOMETRIC_MINISWHITE);
    const bool is_rgb = (hd.photo == PHOTOMETRIC_RGB);
    if (!hd.is_gray && !is_rgb)
        throw std::runtime_error(std::format(
            "'{}': photometric {} not supported", path, hd.photo));
    hd.has_alpha = (hd.is_gray && hd.spp >= 2) || (is_rgb && hd.spp >= 4);
    return hd;
}

// One scanline of T samples → float BGRA [0,1] (gray becomes B=G=R).
template <class T>
void decodeRow(const T* src, cv::Vec4f* row, const Header& hd) {
    constexpr float scale = 1.0f / static_cast<float>(std::numeric_limits<T>::max());
    const bool invert = hd.photo == PHOTOMETRIC_MINISWHITE;  // alpha stays
    for (uint32_t x = 0; x < hd.w; ++x, src += hd.spp) {
        if (hd.is_gray) {
            float g = src[0] * scale;
            if (invert) g = 1.0f - g;
            row[x] = {g, g, g, hd.has_alpha ? src[1] * scale : 1.0f};
        } else {
            row[x] = {src[2] * scale, src[1] * scale, src[0] * scale,
                      hd.has_alpha ? src[3] * scale : 1.0f};
        }
    }
}

TiffImage describe(TIFF* tif, const Header& hd, const std::string& path,
                   int xoff, int yoff) {
    float    tx = 0.0f, ty = 0.0f, xres = 1.0f, yres = 1.0f;
    uint32_t canvas_w = 0, canvas_h = 0;
    TIFFGetField(tif, TIFFTAG_XPOSITION,   &tx);
    TIFFGetField(tif, TIFFTAG_YPOSITION,   &ty);
    TIFFGetField(tif, TIFFTAG_XRESOLUTION, &xres);
    TIFFGetField(tif, TIFFTAG_YRESOLUTION, &yres);
    TIFFGetField(tif, 33300, &canvas_w);
    TIFFGetField(tif, 33301, &canvas_h);

    TiffImage result;
    result.width     = static_cast<int>(hd.w);
    result.height    = static_cast<int>(hd.h);
    result.bits      = hd.bps;
    result.x         = (xoff != kNoPos) ? xoff : static_cast<int>(std::round(tx * xres));
    result.y         = (yoff != kNoPos) ? yoff : static_cast<int>(std::round(ty * yres));
    result.canvas_w  = static_cast<int>(canvas_w);
    result.canvas_h  = static_cast<int>(canvas_h);
    result.grayscale = hd.is_gray;
    uint32_t icc_size = 0;
    void*    icc_data = nullptr;
    if (TIFFGetField(tif, TIFFTAG_ICCPROFILE, &icc_size, &icc_data) && icc_data) {
        const auto* bytes = static_cast<const uint8_t*>(icc_data);
        result.icc.assign(bytes, bytes + icc_size);
    }
    result.path      = path;
    return result;
}

} // namespace

TiffImage readTiffInfo(const std::string& path, int xoff, int yoff) {
    const TiffPtr tif = openTiff(path);
    return describe(tif.get(), readHeader(tif.get(), path), path, xoff, yoff);
}

TiffImage readTiff(const std::string& path, int xoff, int yoff) {
    TiffPtr tif = openTiff(path);
    const Header hd = readHeader(tif.get(), path);
    TiffImage result = describe(tif.get(), hd, path, xoff, yoff);
    result.mat.create(result.height, result.width, CV_32FC4);

    // Strips are compressed independently, so they decode in parallel; a TIFF
    // handle is not thread-safe, hence one per worker range.
    uint32_t rps = hd.h;
    TIFFGetFieldDefaulted(tif.get(), TIFFTAG_ROWSPERSTRIP, &rps);
    rps = std::clamp(rps, 1u, std::max(hd.h, 1u));
    const int strips = static_cast<int>((hd.h + rps - 1) / rps);
    tif.reset();

    std::atomic<bool> failed{false};
    cv::parallel_for_(cv::Range(0, strips), [&](const cv::Range& range) {
        const TiffPtr t(TIFFOpen(path.c_str(), "r"));
        if (!t) { failed = true; return; }
        // uint16_t storage keeps the 16-bit view of the scanline aligned.
        std::vector<uint16_t> buf(static_cast<size_t>(TIFFScanlineSize(t.get())) / 2 + 1);
        const uint32_t y1 = std::min<uint32_t>(hd.h, static_cast<uint32_t>(range.end) * rps);
        for (uint32_t y = static_cast<uint32_t>(range.start) * rps; y < y1; ++y) {
            if (TIFFReadScanline(t.get(), buf.data(), y) < 0) { failed = true; return; }
            cv::Vec4f* row = result.mat.ptr<cv::Vec4f>(static_cast<int>(y));
            if (hd.bps == 16) decodeRow(buf.data(), row, hd);
            else              decodeRow(reinterpret_cast<const uint8_t*>(buf.data()), row, hd);
        }
    }, cv::getNumThreads());
    if (failed)
        throw std::runtime_error(std::format("'{}': error reading pixel data", path));
    return result;
}

cv::Size canvasSize(const std::vector<TiffImage>& images) {
    for (const auto& img : images) {
        if (img.canvas_w > 0 && img.canvas_h > 0)
            return { img.canvas_w, img.canvas_h };
    }
    int w = 0, h = 0;
    for (const auto& img : images) {
        w = std::max(w, img.x + img.width);
        h = std::max(h, img.y + img.height);
    }
    return { w, h };
}

std::vector<uint8_t> outputIccProfile(const std::vector<TiffImage>& images,
                                      std::string& warning) {
    const auto src = std::ranges::find_if(
        images, [](const TiffImage& im) { return !im.icc.empty(); });
    if (src == images.end()) return {};

    // ICC header: bytes 16..19 hold the profile's colour space signature.
    if (src->icc.size() < 128 ||
        !std::equal(src->icc.begin() + 16, src->icc.begin() + 20, "RGB ")) {
        warning = std::format("'{}': ICC profile is not an RGB profile, not copied "
                              "to the output", src->path);
        return {};
    }
    for (const TiffImage& im : images)
        if (im.icc != src->icc) {
            warning = std::format(
                "'{}' {} '{}'; colours are not converted and the output gets the latter's",
                im.path, im.icc.empty() ? "has no ICC profile, unlike"
                                        : "has a different ICC profile than", src->path);
            break;
        }
    return src->icc;
}

void writeTiff(const std::string& path, const cv::Mat& mat, int compression,
               const std::vector<uint8_t>& icc) {
    // CV_32F [0,1] → 8-bit; CV_8U/CV_16U pass through at their native depth
    // (16-bit is used for label maps and 16-bit panoramas).
    cv::Mat u8;
    if (mat.depth() == CV_32F)
        mat.convertTo(u8, CV_8U, 255.0);
    else if (mat.depth() == CV_8U || mat.depth() == CV_16U)
        u8 = mat;
    else
        throw std::runtime_error("writeTiff: unsupported depth (want 8U/16U/32F): " + path);

    const int ch   = u8.channels();
    const int bits = (u8.depth() == CV_16U) ? 16 : 8;

    TIFF* tif = TIFFOpen(path.c_str(), "w");
    if (!tif)
        throw std::runtime_error("Cannot write: " + path);

    TIFFSetField(tif, TIFFTAG_IMAGEWIDTH,      static_cast<uint32_t>(u8.cols));
    TIFFSetField(tif, TIFFTAG_IMAGELENGTH,     static_cast<uint32_t>(u8.rows));
    TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, static_cast<uint16_t>(ch));
    TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE,   static_cast<uint16_t>(bits));
    TIFFSetField(tif, TIFFTAG_PHOTOMETRIC,     ch >= 3 ? PHOTOMETRIC_RGB : PHOTOMETRIC_MINISBLACK);
    TIFFSetField(tif, TIFFTAG_COMPRESSION,     COMPRESSION_ADOBE_DEFLATE);
    TIFFSetField(tif, TIFFTAG_ZIPQUALITY,      compression);
    TIFFSetField(tif, TIFFTAG_PREDICTOR,       PREDICTOR_HORIZONTAL);
    TIFFSetField(tif, TIFFTAG_PLANARCONFIG,    PLANARCONFIG_CONTIG);
    TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP,    TIFFDefaultStripSize(tif, 0));

    if (ch == 4 || ch == 2) {
        uint16_t extra[] = { EXTRASAMPLE_UNASSALPHA };
        TIFFSetField(tif, TIFFTAG_EXTRASAMPLES, 1, extra);
    }

    if (!icc.empty())
        TIFFSetField(tif, TIFFTAG_ICCPROFILE, static_cast<uint32_t>(icc.size()), icc.data());

    // OpenCV stores color as BGR(A); TIFF expects RGB(A). Swapped one row at a
    // time, so no second copy of the whole canvas is needed.
    cv::Mat row;
    bool ok = true;
    for (int y = 0; y < u8.rows && ok; ++y) {
        if (ch == 4)      cv::cvtColor(u8.row(y), row, cv::COLOR_BGRA2RGBA);
        else if (ch == 3) cv::cvtColor(u8.row(y), row, cv::COLOR_BGR2RGB);
        else              u8.row(y).copyTo(row);
        ok = TIFFWriteScanline(tif, row.ptr(), static_cast<uint32_t>(y)) >= 0;
    }
    ok = TIFFFlush(tif) && ok;
    TIFFClose(tif);
    if (!ok) throw std::runtime_error("Error writing (disk full?): " + path);
}

} // namespace tiffio
