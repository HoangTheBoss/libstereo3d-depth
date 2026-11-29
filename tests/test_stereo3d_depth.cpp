#include "stereo3d/stereo_depth.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <thread>
#include <vector>

#define TEST_CHECK(cond)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__,       \
                         __LINE__, #cond);                                     \
            return 1;                                                          \
        }                                                                      \
    } while (0)

namespace {

void draw_panning_scene(std::vector<uint8_t> &rgb, int w, int h, int tick,
                        bool draw_hud) {
    rgb.resize(static_cast<size_t>(w) * h * 3);
    const int shift_x = tick * 5;
    const int shift_y = tick * 2;

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const int wx = x + shift_x;
            const int wy = y + shift_y;
            const size_t i = (static_cast<size_t>(y) * w + x) * 3;
            const int checker = (((wx / 16) + (wy / 16)) & 1) ? 1 : 0;
            rgb[i + 0] =
                static_cast<uint8_t>(40 + 80 * checker + ((wx * 7) & 63));
            rgb[i + 1] =
                static_cast<uint8_t>(50 + 70 * (1 - checker) + ((wy * 5) & 63));
            rgb[i + 2] = static_cast<uint8_t>(90 + (((wx + wy) * 3) & 63));

            if (draw_hud) {
                if (y >= 8 && y < 20 && x >= 10 && x < 70) {
                    const bool border =
                        (y == 8 || y == 19 || x == 10 || x == 69);
                    rgb[i + 0] = border ? 250 : 210;
                    rgb[i + 1] = border ? 250 : 40;
                    rgb[i + 2] = border ? 250 : 40;
                }
                const int cx = w / 2;
                const int cy = h / 2;
                if ((std::abs(x - cx) <= 1 && std::abs(y - cy) <= 7) ||
                    (std::abs(y - cy) <= 1 && std::abs(x - cx) <= 7)) {
                    rgb[i + 0] = 250;
                    rgb[i + 1] = 250;
                    rgb[i + 2] = 250;
                }
            }
        }
    }
}

void draw_foreground_scene_bgra(std::vector<uint8_t> &bgra, int w, int h,
                                int offset) {
    bgra.resize(static_cast<size_t>(w) * h * 4);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = (static_cast<size_t>(y) * w + x) * 4;
            const bool fg = std::abs(x - (w / 2 + offset)) < w / 5 &&
                            std::abs(y - h / 2) < h / 4;
            if (fg) {
                bgra[i + 0] = 35;  // B
                bgra[i + 1] = 190; // G
                bgra[i + 2] = 240; // R
            } else {
                const bool stripe = (((x + y + offset) / 24) & 1) == 0;
                bgra[i + 0] = stripe ? 150 : 45;
                bgra[i + 1] = static_cast<uint8_t>((y * 140) / h + 30);
                bgra[i + 2] = stripe ? 50 : 30;
            }
            bgra[i + 3] = 255;
        }
    }
}

} // namespace

int main() {
    // 1. Mode parsing & virtual-display resolution decoupling.
    {
        using stereo3d::StereoMode;
        TEST_CHECK(stereo3d::parse_stereo_mode("off") == StereoMode::Off);
        TEST_CHECK(stereo3d::parse_stereo_mode("rgbd_half") ==
                   StereoMode::RgbdHalf);
        TEST_CHECK(stereo3d::parse_stereo_mode("rgbd_full") ==
                   StereoMode::RgbdFull);
        TEST_CHECK(stereo3d::parse_stereo_mode("sbs_half") ==
                   StereoMode::SbsHalf);
        TEST_CHECK(stereo3d::parse_stereo_mode("sbs_full") ==
                   StereoMode::SbsFull);
        TEST_CHECK(stereo3d::parse_stereo_mode("native_half") ==
                   StereoMode::NativeHalf);
        TEST_CHECK(std::string(stereo3d::stereo_mode_name(
                       StereoMode::NativeHalf)) == "native_half");
        TEST_CHECK(stereo3d::stereo_mode_uses_ai_depth(StereoMode::RgbdHalf));
        TEST_CHECK(!stereo3d::stereo_mode_uses_ai_depth(StereoMode::NativeHalf));

        const auto r1 = stereo3d::compute_render_resolution(
            800, 240, StereoMode::RgbdHalf, 2);
        TEST_CHECK(r1.width == 800 && r1.height == 480);

        const auto r2 = stereo3d::compute_render_resolution(
            3840, 1080, StereoMode::RgbdFull, 1);
        TEST_CHECK(r2.width == 1920 && r2.height == 1080);

        const auto r3 = stereo3d::compute_render_resolution(
            3840, 1080, StereoMode::SbsFull, 1);
        TEST_CHECK(r3.width == 1920 && r3.height == 1080);

        const auto r3_scaled = stereo3d::compute_render_resolution(
            800, 240, StereoMode::SbsFull, 2);
        TEST_CHECK(r3_scaled.width == 800 && r3_scaled.height == 480);

        const auto r4 = stereo3d::compute_render_resolution(
            1920, 1080, StereoMode::SbsHalf, 2);
        TEST_CHECK(r4.width == 1920 && r4.height == 1080);

        const auto r5_2x = stereo3d::compute_render_resolution(
            800, 240, StereoMode::NativeHalf, 2);
        TEST_CHECK(r5_2x.width == 800 && r5_2x.height == 480);

        const auto r5_3x = stereo3d::compute_render_resolution(
            800, 240, StereoMode::NativeHalf, 3);
        TEST_CHECK(r5_3x.width == 1200 && r5_3x.height == 720);
    }

    // 2. Static-HUD detector: builds mask on static overlays during motion,
    //    ignores paused still scenes, and decays rapidly when HUD vanishes.
    {
        const int w = 200;
        const int h = 120;
        stereo3d::StaticHudDetector detector;
        std::vector<uint8_t> rgb;
        std::vector<float> alpha;

        // First: paused/still scene for 60 ticks must NOT trigger HUD detection.
        draw_panning_scene(rgb, w, h, 0, false);
        for (int t = 0; t < 60; ++t) {
            detector.update_rgb24(rgb.data(), w, h, 1.0f / 30.0f, true, 0.85f,
                                  alpha);
        }
        for (float v : alpha) {
            TEST_CHECK(v < 0.15f);
        }

        // Next: panning background + fixed corner HUD + center crosshair.
        detector.reset();
        for (int t = 0; t < 62; ++t) {
            draw_panning_scene(rgb, w, h, t, true);
            detector.update_rgb24(rgb.data(), w, h, 1.0f / 30.0f, true, 0.85f,
                                  alpha);
        }

        const float corner_hud = alpha[static_cast<size_t>(14) * w + 40];
        const float crosshair_hud =
            alpha[static_cast<size_t>(h / 2) * w + (w / 2)];
        const float moving_bg = alpha[static_cast<size_t>(90) * w + 150];
        std::printf("[test_stereo3d_depth] hud corner=%.3f crosshair=%.3f bg=%.3f\n",
                    corner_hud, crosshair_hud, moving_bg);

        TEST_CHECK(corner_hud > 0.65f);
        TEST_CHECK(crosshair_hud > 0.65f);
        TEST_CHECK(moving_bg < 0.15f);

        // Next: hide HUD while background continues panning -> decays < 0.15 in <= 0.5s.
        for (int t = 62; t < 77; ++t) {
            draw_panning_scene(rgb, w, h, t, false);
            detector.update_rgb24(rgb.data(), w, h, 1.0f / 30.0f, true, 0.85f,
                                  alpha);
        }
        TEST_CHECK(alpha[static_cast<size_t>(14) * w + 40] < 0.15f);
        TEST_CHECK(alpha[static_cast<size_t>(h / 2) * w + (w / 2)] < 0.15f);
    }

    // 3. Guided-filter edge snapping + HUD flattening through compose_stereo_bgra.
    {
        const int sw = 400;
        const int sh = 64;
        std::vector<uint8_t> src_bgra(static_cast<size_t>(sw) * sh * 4, 0);
        for (int y = 0; y < sh; ++y) {
            for (int x = 0; x < sw; ++x) {
                const uint8_t c = (x >= 200) ? 230 : 25;
                const size_t i = (static_cast<size_t>(y) * sw + x) * 4;
                src_bgra[i + 0] = c;
                src_bgra[i + 1] = c;
                src_bgra[i + 2] = c;
                src_bgra[i + 3] = 255;
            }
        }
        stereo3d::DepthHudFrame dh;
        dh.width = sw;
        dh.height = sh;
        dh.rg8.resize(static_cast<size_t>(sw) * sh * 2, 0);
        for (int y = 0; y < sh; ++y) {
            for (int x = 0; x < sw; ++x) {
                float d = 0.9f;
                if (x < 194) {
                    d = 0.1f;
                } else if (x < 206) {
                    d = 0.1f + 0.8f * static_cast<float>(x - 194) / 12.0f;
                }
                const size_t pi = static_cast<size_t>(y) * sw + x;
                dh.rg8[pi * 2 + 0] =
                    static_cast<uint8_t>(std::lround(d * 255.0f));
                // Force top-left block to pure static HUD (alpha = 255)
                dh.rg8[pi * 2 + 1] = (x < 40 && y < 24) ? 255 : 0;
            }
        }
        std::vector<uint8_t> dst(static_cast<size_t>(sw * 2) * sh * 4, 0);
        stereo3d::compose_stereo_bgra(
            src_bgra.data(), sw, sh, sw * 4, &dh, stereo3d::StereoMode::RgbdHalf,
            0.035f, 0.50f, 0.50f, dst.data(), sw * 2, sh, sw * 8);
        const int mid = sh / 2;
        const int left_edge = dst[(mid * (sw * 2) + sw + 199) * 4];
        const int right_edge = dst[(mid * (sw * 2) + sw + 200) * 4];
        const int hud_px = dst[(8 * (sw * 2) + sw + 20) * 4];
        std::printf("[test_stereo3d_depth] guided left=%d right=%d hud=%d\n",
                    left_edge, right_edge, hud_px);
        TEST_CHECK(left_edge < 95);
        TEST_CHECK(right_edge > 150);
        TEST_CHECK(right_edge - left_edge > 60);
        TEST_CHECK(std::abs(hud_px - 128) <= 4);
    }

    // 4. Live AsyncDepthEngine with ncnn Vulkan dpt256 + compose_stereo_bgra
    //    (verifies percentile range, 30 Hz pacing, RgbdHalf & SbsHalf outputs).
    {
        stereo3d::AsyncDepthEngine engine;
        stereo3d::EngineConfig cfg;
        cfg.depth_fps = 30;
        cfg.hud_flatten = true;
        cfg.hud_strength = 0.85f;
        cfg.use_gpu = true;
        cfg.input_max_dim = 256;

        std::string status;
        TEST_CHECK(engine.init(cfg, status));
        TEST_CHECK(engine.is_ready());
        std::printf("[test_stereo3d_depth] engine backend=%s (%s)\n",
                    engine.backend_name().c_str(), status.c_str());

        const int src_w = 800;
        const int src_h = 480;
        std::vector<uint8_t> src_bgra;
        stereo3d::DepthHudFrame frame;
        int updates = 0;

        for (int i = 0; i < 48; ++i) {
            draw_foreground_scene_bgra(src_bgra, src_w, src_h, (i * 3) % 60);
            engine.submit_frame(src_bgra.data(), src_w, src_h, src_w * 4, true);
            if (engine.fetch_latest_rg8(frame)) {
                ++updates;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(16));
        }

        const auto wait_end =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
        while (updates < 10 && std::chrono::steady_clock::now() < wait_end) {
            if (engine.fetch_latest_rg8(frame)) {
                ++updates;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }

        std::printf("[test_stereo3d_depth] updates=%d dims=%dx%d period=%.1fms jitter=%.1fms\n",
                    updates, frame.width, frame.height, frame.avg_period_ms,
                    frame.jitter_ms);
        TEST_CHECK(updates >= 10);
        TEST_CHECK(frame.width > 0 && frame.height > 0);
        TEST_CHECK(frame.rg8.size() ==
                   static_cast<size_t>(frame.width) * frame.height * 2);
        TEST_CHECK(frame.avg_period_ms >= 25.0 && frame.avg_period_ms <= 65.0);

        std::vector<uint8_t> depths;
        depths.reserve(static_cast<size_t>(frame.width) * frame.height);
        for (size_t i = 0; i < depths.capacity(); ++i) {
            depths.push_back(frame.rg8[i * 2]);
        }
        std::sort(depths.begin(), depths.end());
        const int p02 = depths[static_cast<size_t>(0.02 * (depths.size() - 1))];
        const int p98 = depths[static_cast<size_t>(0.98 * (depths.size() - 1))];
        std::printf("[test_stereo3d_depth] depth p02=%d p98=%d\n", p02, p98);
        TEST_CHECK(p98 - p02 > 40);

        std::vector<uint8_t> dst_rgbd(800 * 240 * 4, 0);
        stereo3d::compose_stereo_bgra(
            src_bgra.data(), src_w, src_h, src_w * 4, &frame,
            stereo3d::StereoMode::RgbdHalf, 0.035f, 0.50f, 0.50f,
            dst_rgbd.data(), 800, 240, 800 * 4);
        TEST_CHECK(dst_rgbd[3] == 255);
        TEST_CHECK(dst_rgbd[(120 * 800 + 410) * 4 + 0] ==
                   dst_rgbd[(120 * 800 + 410) * 4 + 1]);
        TEST_CHECK(dst_rgbd[(120 * 800 + 410) * 4 + 1] ==
                   dst_rgbd[(120 * 800 + 410) * 4 + 2]);

        std::vector<uint8_t> dst_sbs(800 * 240 * 4, 0);
        stereo3d::compose_stereo_bgra(
            src_bgra.data(), src_w, src_h, src_w * 4, &frame,
            stereo3d::StereoMode::SbsHalf, 0.035f, 0.50f, 0.50f,
            dst_sbs.data(), 800, 240, 800 * 4);
        TEST_CHECK(dst_sbs[3] == 255);
        TEST_CHECK(dst_sbs[(120 * 800 + 600) * 4 + 3] == 255);

        // Static-frame reuse path: repeating the exact same frame keeps valid depth.
        const auto seq_before_static = frame.seq;
        for (int i = 0; i < 4; ++i) {
            engine.submit_frame(src_bgra.data(), src_w, src_h, src_w * 4, true);
            std::this_thread::sleep_for(std::chrono::milliseconds(35));
        }
        stereo3d::DepthHudFrame static_frame;
        TEST_CHECK(engine.fetch_latest_rg8(static_frame));
        TEST_CHECK(static_frame.seq >= seq_before_static);
        TEST_CHECK(static_frame.rg8.size() ==
                   static_cast<size_t>(static_frame.width) * static_frame.height * 2);

        engine.shutdown();
    }

    std::printf("[test_stereo3d_depth] ALL TESTS PASSED\n");
    return 0;
}
