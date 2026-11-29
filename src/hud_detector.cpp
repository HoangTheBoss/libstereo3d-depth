#include "hud_detector.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace stereo3d::detail {

namespace {
inline float smoothstep01(float edge0, float edge1, float x) {
    if (edge1 <= edge0) {
        return x >= edge1 ? 1.0f : 0.0f;
    }
    const float t = std::clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
} // namespace

void HudDetector::reset() {
    width_ = 0;
    height_ = 0;
    prev_rgb_.clear();
    prev_luma_.clear();
    cur_luma_.clear();
    persist_.clear();
    dilated_.clear();
}

void HudDetector::update(const uint8_t *rgb, int w, int h, float dt_sec,
                         bool enabled, float strength,
                         std::vector<float> &hud_alpha_out) {
    if (rgb == nullptr || w <= 0 || h <= 0) {
        return;
    }
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
    const float clamped_strength = std::clamp(strength, 0.0f, 1.0f);

    if (!enabled || clamped_strength <= 0.0f) {
        hud_alpha_out.assign(n, 0.0f);
        if (width_ != w || height_ != h) {
            reset();
        }
        return;
    }

    cur_luma_.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t *p = rgb + i * 3;
        cur_luma_[i] =
            (0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2]) * (1.0f / 255.0f);
    }

    if (width_ != w || height_ != h || prev_rgb_.size() != n * 3 ||
        prev_luma_.size() != n || persist_.size() != n) {
        width_ = w;
        height_ = h;
        prev_rgb_.assign(rgb, rgb + n * 3);
        prev_luma_ = cur_luma_;
        persist_.assign(n, 0.0f);
        hud_alpha_out.assign(n, 0.0f);
        return;
    }

    double sum_mad = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum_mad += std::fabs(cur_luma_[i] - prev_luma_[i]);
    }
    const float global_mad = static_cast<float>(sum_mad / static_cast<double>(n));
    const float dt = std::clamp(dt_sec, 0.005f, 0.25f);

    if (global_mad > 0.30f) {
        for (size_t i = 0; i < n; ++i) {
            persist_[i] *= 0.25f;
        }
    } else if (global_mad > 0.015f) {
        for (int y = 0; y < h; ++y) {
            const int ym = std::max(0, y - 1);
            const int yp = std::min(h - 1, y + 1);
            const size_t row = static_cast<size_t>(y) * w;
            const size_t row_m = static_cast<size_t>(ym) * w;
            const size_t row_p = static_cast<size_t>(yp) * w;

            for (int x = 0; x < w; ++x) {
                const size_t idx = row + static_cast<size_t>(x);
                const uint8_t *c = rgb + idx * 3;
                const uint8_t *p = prev_rgb_.data() + idx * 3;
                const float px_diff =
                    static_cast<float>(std::abs(int(c[0]) - int(p[0])) +
                                       std::abs(int(c[1]) - int(p[1])) +
                                       std::abs(int(c[2]) - int(p[2]))) *
                    (1.0f / (3.0f * 255.0f));

                const int xm = std::max(0, x - 1);
                const int xp = std::min(w - 1, x + 1);
                const float grad = 0.5f * (std::fabs(cur_luma_[row + xp] -
                                                     cur_luma_[row + xm]) +
                                           std::fabs(cur_luma_[row_p + x] -
                                                     cur_luma_[row_m + x]));

                float v = persist_[idx];
                if (px_diff < 0.025f && grad > 0.04f) {
                    v += dt * 0.85f;
                } else if (px_diff < 0.015f) {
                    v += dt * 0.45f;
                } else if (px_diff > 0.05f) {
                    v -= dt * 3.0f;
                } else {
                    v -= dt * 0.30f;
                }
                persist_[idx] = std::clamp(v, 0.0f, 1.0f);
            }
        }
    }

    std::memcpy(prev_rgb_.data(), rgb, n * 3);
    prev_luma_.swap(cur_luma_);

    hud_alpha_out.resize(n);
    dilated_.resize(n);
    const float inv_w = 1.0f / static_cast<float>(w);
    const float inv_h = 1.0f / static_cast<float>(h);

    for (int y = 0; y < h; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) * inv_h;
        const bool y_border = (v < 0.18f || v > 0.82f);
        const bool y_cross = std::fabs(v - 0.5f) <= 0.045f;
        const size_t row = static_cast<size_t>(y) * w;

        for (int x = 0; x < w; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) * inv_w;
            const bool border = y_border || (u < 0.18f || u > 0.82f);
            const bool crosshair =
                y_cross && (std::fabs(u - 0.5f) <= 0.045f);
            const float prior = (border || crosshair) ? 1.0f : 0.80f;
            const size_t idx = row + static_cast<size_t>(x);
            hud_alpha_out[idx] =
                smoothstep01(0.25f, 0.85f, persist_[idx]) * prior;
        }
    }

    // 3x3 max dilation to cover 1px anti-aliased text/crosshair fringes.
    for (int y = 0; y < h; ++y) {
        const int y0 = std::max(0, y - 1);
        const int y1 = std::min(h - 1, y + 1);
        for (int x = 0; x < w; ++x) {
            const int x0 = std::max(0, x - 1);
            const int x1 = std::min(w - 1, x + 1);
            float m = 0.0f;
            for (int yy = y0; yy <= y1; ++yy) {
                const size_t r = static_cast<size_t>(yy) * w;
                for (int xx = x0; xx <= x1; ++xx) {
                    m = std::max(m, hud_alpha_out[r + static_cast<size_t>(xx)]);
                }
            }
            dilated_[static_cast<size_t>(y) * w + static_cast<size_t>(x)] = m;
        }
    }

    // 3x3 box blur scaled by caller strength.
    for (int y = 0; y < h; ++y) {
        const int y0 = std::max(0, y - 1);
        const int y1 = std::min(h - 1, y + 1);
        for (int x = 0; x < w; ++x) {
            const int x0 = std::max(0, x - 1);
            const int x1 = std::min(w - 1, x + 1);
            float sum = 0.0f;
            int cnt = 0;
            for (int yy = y0; yy <= y1; ++yy) {
                const size_t r = static_cast<size_t>(yy) * w;
                for (int xx = x0; xx <= x1; ++xx) {
                    sum += dilated_[r + static_cast<size_t>(xx)];
                    ++cnt;
                }
            }
            hud_alpha_out[static_cast<size_t>(y) * w + static_cast<size_t>(x)] =
                std::clamp((sum / static_cast<float>(cnt)) * clamped_strength,
                           0.0f, 1.0f);
        }
    }
}

} // namespace stereo3d::detail
