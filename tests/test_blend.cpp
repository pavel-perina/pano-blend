#include "blend.h"
#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>

// Synthetic-data regression tests for blend::multiBandBlend. Everything is
// generated in-memory at small sizes — no test images needed.

// Dark-halo regression (fillHoles): a white pair where one image has a
// transparent wedge inside its bounding rect. Transparent pixels enter the
// Laplacian pyramid as black; without nearest-colour hole filling that black
// bleeds across the mask boundary and darkens opaque output near the
// seam/edge junction (observed 254 -> ~197 before the fix).
TEST(MultiBandBlend, NoDarkHaloAtTransparentEdge) {
    const int   W = 400, H = 240;
    const float v = 254.0f / 255.0f;

    // Crops + placement: img1 covers x < 300, img2 covers x >= 100 with a
    // transparent wedge at its top-left corner (canvas coordinates).
    const cv::Rect r1(0, 0, 300, H), r2(100, 0, 300, H);
    cv::Mat img1(r1.size(), CV_32FC4, cv::Scalar(v, v, v, 1.0f));
    cv::Mat img2(r2.size(), CV_32FC4, cv::Scalar(v, v, v, 1.0f));
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < r2.width; ++x)
            if (x + y < 120) img2.at<cv::Vec4f>(y, x) = {0, 0, 0, 0};

    // Label map consistent with coverage: image 2 wins where present and
    // x >= 150, image 1 wins elsewhere it is present.
    auto in1 = [&](int x, int y) { return r1.contains(cv::Point{x, y}); };
    auto in2 = [&](int x, int y) {
        return r2.contains(cv::Point{x, y}) && !((x - r2.x) + y < 120);
    };
    cv::Mat label(H, W, CV_16UC1, cv::Scalar(0));
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            if (in2(x, y) && (x >= 150 || !in1(x, y))) label.at<uint16_t>(y, x) = 2;
            else if (in1(x, y))                        label.at<uint16_t>(y, x) = 1;
        }

    const cv::Mat out = blend::multiBandBlend({img1, img2}, {r1, r2}, label);
    ASSERT_EQ(out.type(), CV_8UC4);
    ASSERT_EQ(out.size(), label.size());

    int min_opaque = 255, dark = 0;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const cv::Vec4b p = out.at<cv::Vec4b>(y, x);
            if (p[3] == 0) continue;
            for (int c = 0; c < 3; ++c) {
                min_opaque = std::min<int>(min_opaque, p[c]);
                if (p[c] < 250) ++dark;
            }
        }
    EXPECT_EQ(dark, 0) << "darkest opaque value: " << min_opaque;
}

// 16-bit label-map regression: with a uint8 label map, image index 256+
// wrapped (label 257 -> 1) and its territory silently vanished from the
// composite. A 20x15 grid of tile crops exercises labels beyond 255; the
// probed tile is interior, so pyramid weight support is complete and its
// colour survives intact.
TEST(MultiBandBlend, LabelsAbove255Survive) {
    const int cols = 20, rows = 15, tile = 16;   // N = 300
    const int W = cols * tile, H = rows * tile;
    const float v = 200.0f / 255.0f;

    std::vector<cv::Mat>  crops(cols * rows);
    std::vector<cv::Rect> rects(cols * rows);
    cv::Mat label(H, W, CV_16UC1, cv::Scalar(0));
    for (int i = 0; i < cols * rows; ++i) {
        rects[i] = cv::Rect((i % cols) * tile, (i / cols) * tile, tile, tile);
        crops[i] = cv::Mat(tile, tile, CV_32FC4, cv::Scalar(v, v, v, 1.0f));
        label(rects[i]).setTo(cv::Scalar(i + 1));
    }

    const cv::Mat out = blend::multiBandBlend(crops, rects, label);
    ASSERT_EQ(out.type(), CV_8UC4);

    // image index 256 (label 257) is the first one a uint8 map lost;
    // grid position (row 12, col 16) — interior.
    const int cx = (256 % cols) * tile + tile / 2;
    const int cy = (256 / cols) * tile + tile / 2;
    const cv::Vec4b p = out.at<cv::Vec4b>(cy, cx);
    EXPECT_EQ(p[3], 255) << "territory of image 257 missing from composite";
    // Failure mode under test is catastrophic (transparent/black pixel, ~0);
    // MultiBandBlender itself loses ~2% on small synthetic feeds, so the
    // colour check is a wide-tolerance sanity bound, not an accuracy claim.
    EXPECT_NEAR(p[0], 200, 20);
    EXPECT_NEAR(p[1], 200, 20);
    EXPECT_NEAR(p[2], 200, 20);
}

// Pyramid split/merge identity: with nothing to blend (one image, or two
// identical copies under an arbitrary label map) the Laplacian decomposition
// and reconstruction must give the input back. MultiBandBlender's CV_16S path
// truncates at every level; fed at plain 0..255 this came out ~1 level dark
// with max error 11 at 5 levels (white -> 250 at 7). See kFixedScale.
TEST(MultiBandBlend, PyramidRoundTripIsIdentity) {
    const int W = 200, H = 120;
    cv::Mat img(H, W, CV_32FC4);
    cv::RNG rng(1234);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            cv::Vec4f& p = img.at<cv::Vec4f>(y, x);
            for (int c = 0; c < 3; ++c) p[c] = rng.uniform(0, 256) / 255.0f;
            p[3] = 1.0f;
        }
    cv::Mat flat(H, W, CV_32FC4, cv::Scalar(77 / 255.0, 128 / 255.0, 1.0, 1.0));

    const cv::Rect r(0, 0, W, H);
    cv::Mat one(H, W, CV_16UC1, cv::Scalar(1)), checker = one.clone();
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            if ((x / 37 + y / 23) & 1) checker.at<uint16_t>(y, x) = 2;

    auto maxErr = [&](const cv::Mat& out, const cv::Mat& ref) {
        int worst = 0;
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < 3; ++c)
                    worst = std::max(worst, std::abs(
                        out.at<cv::Vec4b>(y, x)[c] -
                        cvRound(ref.at<cv::Vec4f>(y, x)[c] * 255.0f)));
        return worst;
    };
    for (int levels : {1, 5, 7}) {
        EXPECT_EQ(maxErr(blend::multiBandBlend({img}, {r}, one, levels), img), 0)
            << "single noise image, levels " << levels;
        EXPECT_EQ(maxErr(blend::multiBandBlend({flat}, {r}, one, levels), flat), 0)
            << "single flat image, levels " << levels;
        EXPECT_LE(maxErr(blend::multiBandBlend({img, img}, {r, r}, checker, levels), img), 1)
            << "identical pair, checker labels, levels " << levels;
    }
}

// Blown-out sky must stay pure white across a seam. Two overlapping crops of
// the same clipped-sky-over-dark-hill scene, with the seam running through the
// clipped area: before kFixedScale the whole sky came out grey and blotchy
// (mean 253, darkest 245 at 5 levels), worst around the seam and the hill.
TEST(MultiBandBlend, BlownOutSkyStaysWhiteAcrossSeam) {
    const int W = 900, H = 500;
    cv::Mat scene(H, W, CV_32FC4);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            cv::Vec4f& p = scene.at<cv::Vec4f>(y, x);
            if (y > 360 + 30 * std::sin(x / 70.0)) {    // textured dark hill
                const float n = static_cast<float>(
                    0.12 + 0.05 * std::sin(x * 0.9) * std::sin(y * 0.7));
                p = {n * 0.6f, n * 1.3f, n, 1.0f};
            } else {                                    // sky with clipped glow
                const double d = std::hypot(x - 450.0, y - 130.0);
                const float g = static_cast<float>(
                    1.3 * std::exp(-d * d / (2 * 230.0 * 230.0)));
                p = {std::min(1.0f, 0.75f + g), std::min(1.0f, 0.5f + g),
                     std::min(1.0f, 0.3f + g), 1.0f};
            }
        }

    const cv::Rect r1(0, 0, 560, H), r2(340, 0, 560, H);
    cv::Mat label(H, W, CV_16UC1, cv::Scalar(1));
    for (int y = 0; y < H; ++y)
        for (int x = 450 + static_cast<int>(50 * std::sin(y / 40.0)); x < W; ++x)
            label.at<uint16_t>(y, x) = 2;

    const cv::Mat out = blend::multiBandBlend(
        {scene(r1).clone(), scene(r2).clone()}, {r1, r2}, label, 5);

    int clipped = 0, not_white = 0, darkest = 255;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const cv::Vec4f& s = scene.at<cv::Vec4f>(y, x);
            if (s[0] < 1.0f || s[1] < 1.0f || s[2] < 1.0f) continue;
            ++clipped;
            const cv::Vec4b& p = out.at<cv::Vec4b>(y, x);
            const int v = std::min({p[0], p[1], p[2]});
            darkest = std::min(darkest, v);
            if (v < 255) ++not_white;
        }
    ASSERT_GT(clipped, 100000);     // the scene really has a blown-out area
    EXPECT_EQ(not_white, 0) << "darkest blown-out pixel: " << darkest;
}

// 16-bit output must carry real precision, not widened 8-bit values: a smooth
// ramp blended with itself across a seam has to come back well within half an
// 8-bit step (128/65535) and keep thousands of distinct levels.
TEST(MultiBandBlend, SixteenBitOutputKeepsFineTones) {
    const int W = 900, H = 300;
    cv::Mat ramp(H, W, CV_32FC4);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const float v = static_cast<float>(y * W + x) / (W * H - 1);
            ramp.at<cv::Vec4f>(y, x) = {v, v, v, 1.0f};
        }
    const cv::Rect r1(0, 0, 560, H), r2(340, 0, 560, H);
    cv::Mat label(H, W, CV_16UC1, cv::Scalar(1));
    label.colRange(450, W).setTo(2);

    const cv::Mat out = blend::multiBandBlend(
        {ramp(r1).clone(), ramp(r2).clone()}, {r1, r2}, label, 5, CV_16U);
    ASSERT_EQ(out.type(), CV_16UC4);

    std::vector<bool> seen(65536, false);
    double worst = 0;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const cv::Vec4w& p = out.at<cv::Vec4w>(y, x);
            ASSERT_EQ(p[3], 65535);
            seen[p[0]] = true;
            worst = std::max(worst, std::abs(
                p[0] - ramp.at<cv::Vec4f>(y, x)[0] * 65535.0));
        }
    EXPECT_LT(worst, 128);
    EXPECT_GT(std::count(seen.begin(), seen.end(), true), 10000);
}
