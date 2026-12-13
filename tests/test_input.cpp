#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

#include "tiff_io.h"
#include <gtest/gtest.h>

// tiffio::readTiff returns CV_32FC4 BGRA float [0,1].
// Vec4f channels: [0]=B  [1]=G  [2]=R  [3]=A

static tiffio::TiffImage load_p1() {
    return tiffio::readTiff(TEST_DATA_DIR "/p1.tif");
}

static tiffio::TiffImage load_p2() {
    return tiffio::readTiff(TEST_DATA_DIR "/p2.tif");
}

// Helper: compare float channel to expected uint8 value (±1 for rounding)
static void expectChannel(float actual, int expected_u8) {
    int actual_u8 = static_cast<int>(std::round(actual * 255.0f));
    EXPECT_NEAR(actual_u8, expected_u8, 1);
}

TEST(InputP1, LoadsSuccessfully) {
    auto img = load_p1();
    ASSERT_FALSE(img.mat.empty());
    EXPECT_EQ(img.mat.cols,      405);
    EXPECT_EQ(img.mat.rows,      240);
    EXPECT_EQ(img.mat.channels(),  4);
    EXPECT_EQ(img.mat.depth(),   CV_32F);
}

TEST(InputP1, TopLeftPixelIsOpaque) {
    auto img = load_p1();
    ASSERT_FALSE(img.mat.empty());
    auto px = img.mat.at<cv::Vec4f>(0, 0);
    expectChannel(px[2], 15);   // R
    expectChannel(px[1], 18);   // G
    expectChannel(px[0], 23);   // B
    expectChannel(px[3], 255);  // A — fully opaque
}

TEST(InputP1, TopRightPixelIsTransparent) {
    auto img = load_p1();
    ASSERT_FALSE(img.mat.empty());
    auto px = img.mat.at<cv::Vec4f>(0, 404);
    expectChannel(px[3], 0);    // A — fully transparent
}

TEST(InputP2, LoadsSuccessfully) {
    auto img = load_p2();
    ASSERT_FALSE(img.mat.empty());
    EXPECT_EQ(img.mat.cols,      405);
    EXPECT_EQ(img.mat.rows,      240);
    EXPECT_EQ(img.mat.channels(),  4);
    EXPECT_EQ(img.mat.depth(),   CV_32F);
}

TEST(InputP2, TopLeftPixelIsTransparent) {
    auto img = load_p2();
    ASSERT_FALSE(img.mat.empty());
    auto px = img.mat.at<cv::Vec4f>(0, 0);
    expectChannel(px[3], 0);    // A — p2 starts at x=85, so x=0 is empty
}

TEST(InputP2, TopRightPixelIsOpaque) {
    auto img = load_p2();
    ASSERT_FALSE(img.mat.empty());
    auto px = img.mat.at<cv::Vec4f>(0, 404);
    expectChannel(px[2],  3);   // R
    expectChannel(px[1],  2);   // G
    expectChannel(px[0],  8);   // B
    expectChannel(px[3], 255);  // A — fully opaque
}

// Header-only read: same metadata as the full read, no pixels.
TEST(ReadTiffInfo, MatchesFullReadWithoutPixels) {
    const auto info = tiffio::readTiffInfo(TEST_DATA_DIR "/p2.tif");
    const auto full = tiffio::readTiff(TEST_DATA_DIR "/p2.tif");
    EXPECT_TRUE(info.mat.empty());
    EXPECT_EQ(info.width,  full.mat.cols);
    EXPECT_EQ(info.height, full.mat.rows);
    EXPECT_EQ(info.bits,   8);
    EXPECT_EQ(info.x, full.x);
    EXPECT_EQ(info.y, full.y);
    EXPECT_EQ(info.grayscale, full.grayscale);
}

// ICC profiles: survive write + read, and the choice for the composite warns
// whenever the inputs do not all agree (pixels are never colour-converted).
TEST(IccProfile, RoundTripsAndWarnsOnMismatch) {
    const auto profile = [](const std::string& space, uint8_t fill) {
        std::vector<uint8_t> p(200, fill);
        std::copy(space.begin(), space.end(), p.begin() + 16);
        return p;
    };
    const auto a = profile("RGB ", 1), b = profile("RGB ", 2), g = profile("GRAY", 1);

    const std::string path =
        (std::filesystem::temp_directory_path() / "pano-blend-icc-test.tif").string();
    tiffio::writeTiff(path, cv::Mat(4, 4, CV_16UC4, cv::Scalar::all(65535)), 1, a);
    EXPECT_EQ(tiffio::readTiffInfo(path).icc, a);
    std::filesystem::remove(path);

    const auto choose = [](const std::vector<std::vector<uint8_t>>& iccs, bool& warned) {
        std::vector<tiffio::TiffImage> images(iccs.size());
        for (size_t i = 0; i < iccs.size(); ++i) images[i].icc = iccs[i];
        std::string warning;
        const auto out = tiffio::outputIccProfile(images, warning);
        warned = !warning.empty();
        return out;
    };
    bool warned = false;
    EXPECT_EQ(choose({a, a}, warned), a);                          EXPECT_FALSE(warned);
    EXPECT_TRUE(choose({{}, {}}, warned).empty());                 EXPECT_FALSE(warned);
    EXPECT_EQ(choose({a, b}, warned), a);                          EXPECT_TRUE(warned);
    EXPECT_EQ(choose({{}, a}, warned), a);                         EXPECT_TRUE(warned);
    EXPECT_TRUE(choose({g, g}, warned).empty());                   EXPECT_TRUE(warned);
}
