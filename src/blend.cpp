#include "blend.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/stitching/detail/blenders.hpp>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <limits>
#include <vector>

namespace blend {

// Fixed-point scale of the CV_16S values fed to MultiBandBlender.  Its 16S
// path truncates toward zero at every level — feed() accumulates
// static_cast<short>(src * w), and normalizeUsingWeightMap divides by
// (w + 1e-5), so even w == 1 drops every coefficient by one unit.  At 0..255
// that is a whole 8-bit level per pyramid level: a single image round-trips
// ~1 level darker with ±11 noise at 5 levels (white -> 250 at 7).  ×64 makes
// a unit 1/64 level (exact round-trip in tests); 255·64 = 16320 leaves 2×
// int16 headroom for Laplacian overshoot, ×128 would leave none.
static constexpr double kFixedScale = 64.0;

// Fill non-present (transparent) pixels of a fed crop with their nearest
// present colour.  MultiBandBlender builds the image's Laplacian pyramid over
// the whole fed rect — transparent pixels arrive as black (0,0,0) and, at
// coarse pyramid levels, that black bleeds across the mask boundary and
// darkens the valid pixels beside it (the dark halo where a seam meets an
// image's transparent edge).  These hole pixels are masked out of the blend
// weight, so their value only needs to match the boundary instead of black.
//
// Only holes within `band` px of a valid pixel can bleed into the pyramid
// (reach ≈ 4·2^num_bands px — see call site), and the nearest valid pixel to
// a hole always borders a hole, so the distance-transform sources are just
// those boundary pixels: the colour table stays perimeter-sized instead of
// one entry per valid pixel (hundreds of MB on large crops).
static void fillHoles(cv::Mat& bgr, const cv::Mat& present, int band) {
    cv::Mat invalid;
    cv::bitwise_not(present, invalid);              // 255 at holes, 0 at valid
    cv::Mat grown, boundary;
    cv::dilate(invalid, grown, cv::Mat());          // 3x3: holes + 8-neighbours
    cv::bitwise_and(grown, present, boundary);      // valid pixels bordering a hole
    if (cv::countNonZero(boundary) == 0) return;    // no holes

    // labels[px] = label of the nearest boundary pixel, dist[px] in pixels.
    cv::Mat not_boundary, dist, labels;
    cv::bitwise_not(boundary, not_boundary);
    cv::distanceTransform(not_boundary, dist, labels, cv::DIST_L2, 3,
                          cv::DIST_LABEL_PIXEL);

    double max_label = 0.0;
    cv::minMaxLoc(labels, nullptr, &max_label);
    std::vector<cv::Vec3f> colour(static_cast<size_t>(max_label) + 1);

    for (int y = 0; y < bgr.rows; ++y) {
        const int32_t*   lab = labels.ptr<int32_t>(y);
        const uint8_t*   bnd = boundary.ptr<uint8_t>(y);
        const cv::Vec3f* px  = bgr.ptr<cv::Vec3f>(y);
        for (int x = 0; x < bgr.cols; ++x)
            if (bnd[x]) colour[lab[x]] = px[x];
    }
    for (int y = 0; y < bgr.rows; ++y) {
        const int32_t* lab = labels.ptr<int32_t>(y);
        const uint8_t* pr  = present.ptr<uint8_t>(y);
        const float*   d   = dist.ptr<float>(y);
        cv::Vec3f*     px  = bgr.ptr<cv::Vec3f>(y);
        for (int x = 0; x < bgr.cols; ++x)
            if (!pr[x] && d[x] <= static_cast<float>(band)) px[x] = colour[lab[x]];
    }
}

// Fixed-point blend result + coverage mask → BGRA at T's full range. Goes
// straight to the output so no canvas-sized intermediates are needed.
template <class T>
static cv::Mat composeOutput(const cv::Mat& bgr_16s, const cv::Mat& mask) {
    constexpr int   kMax   = std::numeric_limits<T>::max();
    constexpr float kScale = static_cast<float>(kMax / (255.0 * kFixedScale));
    cv::Mat out(bgr_16s.size(), CV_MAKETYPE(cv::DataType<T>::depth, 4));
    cv::parallel_for_(cv::Range(0, out.rows), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const cv::Vec3s* src = bgr_16s.ptr<cv::Vec3s>(y);
            const uint8_t*   m   = mask.ptr<uint8_t>(y);
            cv::Vec<T, 4>*   dst = out.ptr<cv::Vec<T, 4>>(y);
            for (int x = 0; x < out.cols; ++x) {
                for (int c = 0; c < 3; ++c)
                    dst[x][c] = cv::saturate_cast<T>(src[x][c] * kScale);
                dst[x][3] = static_cast<T>(m[x] ? kMax : 0);
            }
        }
    });
    return out;
}

cv::Mat multiBandBlend(const std::vector<cv::Mat>& crops,
                       const std::vector<cv::Rect>& rects,
                       const cv::Mat& label_map, int num_bands, int depth) {
    CV_Assert(rects.size() == crops.size());
    return multiBandBlend([&](int i) { return crops[i]; }, rects, label_map,
                          num_bands, depth);
}

cv::Mat multiBandBlend(const CropSource& source,
                       const std::vector<cv::Rect>& rects,
                       const cv::Mat& label_map, int num_bands, int depth) {
    CV_Assert(depth == CV_8U || depth == CV_16U);
    const int N = static_cast<int>(rects.size());
    const cv::Rect canvas_rect(0, 0, label_map.cols, label_map.rows);

    cv::detail::MultiBandBlender blender(/*try_gpu=*/false, num_bands);
    blender.prepare(canvas_rect);

    for (int i = 0; i < N; ++i) {
        // Crop-local view of the part that lies on the canvas.
        const cv::Rect on_canvas = rects[i] & canvas_rect;
        if (on_canvas.empty()) continue;
        // Territory mask: 255 where this image (1-based index i+1) wins
        cv::Mat territory;
        cv::compare(label_map(on_canvas), i + 1, territory, cv::CMP_EQ);
        // Weight 0 everywhere would contribute nothing: skip the load.
        if (cv::countNonZero(territory) == 0) continue;

        cv::Mat img = source(i);
        CV_Assert(img.size() == rects[i].size() && img.type() == CV_32FC4);
        img = img(cv::Rect(on_canvas.tl() - rects[i].tl(), on_canvas.size()));

        // Presence mask: where this image has opaque pixels
        cv::Mat alpha;
        cv::extractChannel(img, alpha, 3);
        cv::Mat present = alpha > 0.5f;

        // Final mask: image must be present AND own the territory
        cv::Mat mask;
        cv::bitwise_and(territory, present, mask);

        // Feed only the opaque bounding rect — each feed builds a pyramid
        // over the fed rect, so padded feeds would cost more than needed.
        const cv::Rect roi = cv::boundingRect(present);
        if (roi.empty()) continue;

        // Convert float BGRA [0,1] → CV_16SC3 [0,255·kFixedScale], filling transparent
        // pixels with the nearest valid colour first (no black-halo bleed).
        cv::Mat bgr, bgr_16s;
        cv::cvtColor(img(roi), bgr, cv::COLOR_BGRA2BGR);
        img.release();
        // Pyramid reach ≈ 4·2^num_bands px (radius-2 kernel accumulated across
        // levels; 4× is empirically exact, 2× leaks). 8× = 2× safety margin.
        // int64: 8<<29 overflows int at the CLI's maximum --levels.
        const int reach = static_cast<int>(
            std::min<int64_t>(int64_t{8} << num_bands, INT_MAX));
        fillHoles(bgr, present(roi), reach);
        bgr.convertTo(bgr_16s, CV_16SC3, 255.0 * kFixedScale);
        bgr.release();

        blender.feed(bgr_16s, mask(roi), on_canvas.tl() + roi.tl());
    }

    cv::Mat dst_bgr, dst_mask;
    blender.blend(dst_bgr, dst_mask);  // CV_16SC3 + CV_8UC1

    return depth == CV_16U ? composeOutput<uint16_t>(dst_bgr, dst_mask)
                           : composeOutput<uint8_t>(dst_bgr, dst_mask);
}

} // namespace blend
