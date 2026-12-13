#include "labelmap.h"
#include "seam.h"

#include <cstdint>
#include <limits>
#include <print>

namespace labelmap {

// cv::Rect::area() is int and overflows on gigapixel-scale boxes.
static int64_t interArea(const cv::Rect& a, const cv::Rect& b) {
    const cv::Rect r = a & b;
    return static_cast<int64_t>(r.width) * r.height;
}

static double dist2(const cv::Rect& r, double cx, double cy) {
    const double dx = r.x + r.width  / 2.0 - cx;
    const double dy = r.y + r.height / 2.0 - cy;
    return dx * dx + dy * dy;
}

std::vector<int> placementOrder(const std::vector<cv::Rect>& rects) {
    const int N = static_cast<int>(rects.size());
    std::vector<int> order;
    order.reserve(N);
    if (N == 0) return order;

    double cx = 0.0, cy = 0.0;
    for (const auto& r : rects) {
        cx += r.x + r.width / 2.0;
        cy += r.y + r.height / 2.0;
    }
    cx /= N;
    cy /= N;

    std::vector<bool>    placed(N, false);
    std::vector<int64_t> best(N, 0);  // max overlap area vs the placed set

    while (static_cast<int>(order.size()) < N) {
        int pick = -1;
        for (int j = 0; j < N; ++j)
            if (!placed[j] && best[j] > 0 && (pick < 0 || best[j] > best[pick]))
                pick = j;
        if (pick < 0) {
            // First image, or a disconnected component: restart from the
            // remaining image closest to the global centroid.
            double bd = 0.0;
            for (int j = 0; j < N; ++j) {
                if (placed[j]) continue;
                const double d = dist2(rects[j], cx, cy);
                if (pick < 0 || d < bd) { pick = j; bd = d; }
            }
        }
        placed[pick] = true;
        order.push_back(pick);
        for (int j = 0; j < N; ++j)
            if (!placed[j])
                best[j] = std::max(best[j], interArea(rects[pick], rects[j]));
    }
    return order;
}

// Mosaic storage ↔ float BGRA [0,1]. Decoding multiplies by the same constant
// readTiff uses, so a sample survives the round trip bit for bit.
template <class T>
static void storePixel(cv::Mat& mosaic, int y, int x, const cv::Vec4f& px) {
    constexpr float kMax = static_cast<float>(std::numeric_limits<T>::max());
    auto& dst = mosaic.ptr<cv::Vec<T, 4>>(y)[x];
    for (int c = 0; c < 4; ++c) dst[c] = cv::saturate_cast<T>(px[c] * kMax);
}

template <class T>
static cv::Mat decodeView(const cv::Mat& stored) {
    constexpr float kScale = 1.0f / static_cast<float>(std::numeric_limits<T>::max());
    cv::Mat out(stored.size(), CV_32FC4);
    cv::parallel_for_(cv::Range(0, stored.rows), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            const T* src = stored.ptr<T>(y);
            float*   dst = out.ptr<float>(y);
            for (int i = 0; i < stored.cols * 4; ++i) dst[i] = src[i] * kScale;
        }
    });
    return out;
}

cv::Mat accumulate(const std::vector<cv::Mat>& crops,
                   const std::vector<cv::Rect>& rects,
                   cv::Size canvas,
                   const std::vector<int>& order,
                   bool grayscale,
                   const StepCallback& on_step) {
    CV_Assert(crops.size() == rects.size());
    return accumulate([&](int i) { return crops[i]; }, rects, canvas, order,
                      grayscale, on_step);
}

cv::Mat accumulate(const CropSource& source,
                   const std::vector<cv::Rect>& rects,
                   cv::Size canvas,
                   const std::vector<int>& order,
                   bool grayscale,
                   const StepCallback& on_step,
                   int mosaic_depth) {
    const size_t N = rects.size();
    CV_Assert(N > 0 && order.size() == N);
    CV_Assert(mosaic_depth == CV_8U || mosaic_depth == CV_16U || mosaic_depth == CV_32F);
    const cv::Rect canvas_rect(0, 0, canvas.width, canvas.height);

    cv::Mat label(canvas, CV_16UC1, cv::Scalar(0));
    // Hard-cut composite of original pixels: each pixel holds its current
    // owner's value, so a newcomer is always cut against exactly the content
    // it will neighbour. The only full-canvas image buffer — never blended.
    cv::Mat mosaic(canvas, CV_MAKETYPE(mosaic_depth, 4), cv::Scalar(0, 0, 0, 0));

    auto load = [&](int idx) {
        cv::Mat crop = source(idx);
        CV_Assert(crop.size() == rects[idx].size() && crop.type() == CV_32FC4);
        return crop;
    };

    // Give idx's opaque pixels to idx where |mask| says newcomer (everywhere
    // when mask is empty). |img| (and mask) have their origin at |tl| on the
    // canvas.
    auto claim = [&](int idx, const cv::Mat& img, cv::Point tl, const cv::Mat& mask) {
        const cv::Rect roi = cv::Rect(tl, img.size()) & canvas_rect;
        cv::parallel_for_(cv::Range(roi.y, roi.y + roi.height), [&](const cv::Range& range) {
            for (int y = range.start; y < range.end; ++y) {
                const cv::Vec4f* src = img.ptr<cv::Vec4f>(y - tl.y);
                const uint8_t*   m   = mask.empty() ? nullptr : mask.ptr<uint8_t>(y - tl.y);
                uint16_t*        lbl = label.ptr<uint16_t>(y);
                for (int x = roi.x; x < roi.x + roi.width; ++x) {
                    const cv::Vec4f& px = src[x - tl.x];
                    if (px[3] <= 0.5f) continue;
                    if (m && m[x - tl.x] != 255) continue;
                    if (mosaic_depth == CV_8U)       storePixel<uint8_t>(mosaic, y, x, px);
                    else if (mosaic_depth == CV_16U) storePixel<uint16_t>(mosaic, y, x, px);
                    else                             mosaic.ptr<cv::Vec4f>(y)[x] = px;
                    lbl[x] = static_cast<uint16_t>(idx + 1);
                }
            }
        });
    };

    if (!(rects[order[0]] & canvas_rect).empty())
        claim(order[0], load(order[0]), rects[order[0]].tl(), {});

    for (size_t k = 1; k < N; ++k) {
        const int idx = order[k];
        if ((rects[idx] & canvas_rect).empty()) continue;  // entirely off-canvas

        // Pixel overlap with the mosaic can only occur where the newcomer's
        // box intersects an already-placed box — union those intersections
        // and compute the error there only.
        cv::Rect overlap;
        for (size_t p = 0; p < k; ++p)
            overlap |= (rects[order[p]] & rects[idx]);
        overlap &= canvas_rect;
        if (overlap.empty()) {
            // Disconnected from everything placed so far: no cut to make,
            // the newcomer just claims its own coverage.
            claim(idx, load(idx), rects[idx].tl(), {});
            continue;
        }
        std::println("  Seam {}/{}: image {} vs mosaic", k, N - 1, idx);

        // Seam work happens on a view of the canvas: the newcomer's box plus
        // a kCoarseScale ring so single-image territory survives the coarse
        // downsample and anchors the cut's hard T-weights.
        constexpr int m = seam::kCoarseScale;
        const cv::Rect view = cv::Rect(rects[idx].x - m, rects[idx].y - m,
                                       rects[idx].width + 2 * m,
                                       rects[idx].height + 2 * m) & canvas_rect;

        // Place the newcomer crop into a view-sized image.
        cv::Mat newcomer(view.size(), CV_32FC4, cv::Scalar(0, 0, 0, 0));
        const cv::Rect on_canvas = rects[idx] & canvas_rect;
        load(idx)(cv::Rect(on_canvas.tl() - rects[idx].tl(), on_canvas.size()))
            .copyTo(newcomer(cv::Rect(on_canvas.tl() - view.tl(), on_canvas.size())));

        const cv::Mat mosaic_view =
            mosaic_depth == CV_8U  ? decodeView<uint8_t>(mosaic(view)) :
            mosaic_depth == CV_16U ? decodeView<uint16_t>(mosaic(view)) : mosaic(view);

        cv::Mat err(view.size(), CV_32FC1, cv::Scalar(seam::kNoOverlap));
        cv::Mat err_roi = err(cv::Rect(overlap.tl() - view.tl(), overlap.size()));
        seam::computeError(mosaic_view(cv::Rect(overlap.tl() - view.tl(), overlap.size())),
                           newcomer(cv::Rect(overlap.tl() - view.tl(), overlap.size())),
                           err_roi, grayscale);

        const cv::Mat mask = seam::findSeam(mosaic_view, newcomer, err);
        if (on_step)
            on_step({static_cast<int>(k), idx, view, err, mask, mosaic_view, newcomer});
        claim(idx, newcomer, view.tl(), mask);
    }
    return label;
}

} // namespace labelmap
