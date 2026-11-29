#include "image_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace stereo3d::detail {

namespace {
inline float clamp01(float v) { return std::clamp(v, 0.0f, 1.0f); }
} // namespace

void downscale_4ch_to_rgb24(const uint8_t *src, int src_w, int src_h,
                            int src_stride, bool src_is_bgr, uint8_t *dst_rgb,
                            int dst_w, int dst_h) {
    if (src == nullptr || dst_rgb == nullptr || src_w <= 0 || src_h <= 0 ||
        dst_w <= 0 || dst_h <= 0) {
        return;
    }

    if (src_stride <= 0) {
        src_stride = src_w * 4;
    }

    const int r_off = src_is_bgr ? 2 : 0;
    const int g_off = 1;
    const int b_off = src_is_bgr ? 0 : 2;

    // Direct 1:1 unpack when GPU already downscaled the readback target.
    if (src_w == dst_w && src_h == dst_h) {
        for (int y = 0; y < dst_h; ++y) {
            const uint8_t *row = src + static_cast<size_t>(y) * src_stride;
            uint8_t *dst = dst_rgb + static_cast<size_t>(y) * dst_w * 3;
            for (int x = 0; x < dst_w; ++x) {
                const uint8_t *p = row + static_cast<size_t>(x) * 4;
                dst[0] = p[r_off];
                dst[1] = p[g_off];
                dst[2] = p[b_off];
                dst += 3;
            }
        }
        return;
    }

    // Fast path for exact 2x2 box downscale (e.g. 800x480 -> 400x240).
    if (src_w == dst_w * 2 && src_h == dst_h * 2) {
        for (int y = 0; y < dst_h; ++y) {
            const uint8_t *row0 = src + static_cast<size_t>(y * 2) * src_stride;
            const uint8_t *row1 = row0 + src_stride;
            uint8_t *dst = dst_rgb + static_cast<size_t>(y) * dst_w * 3;
            for (int x = 0; x < dst_w; ++x) {
                const uint8_t *p00 = row0 + static_cast<size_t>(x * 2) * 4;
                const uint8_t *p10 = p00 + 4;
                const uint8_t *p01 = row1 + static_cast<size_t>(x * 2) * 4;
                const uint8_t *p11 = p01 + 4;

                dst[0] = static_cast<uint8_t>(
                    (p00[r_off] + p10[r_off] + p01[r_off] + p11[r_off] + 2) >>
                    2);
                dst[1] = static_cast<uint8_t>(
                    (p00[g_off] + p10[g_off] + p01[g_off] + p11[g_off] + 2) >>
                    2);
                dst[2] = static_cast<uint8_t>(
                    (p00[b_off] + p10[b_off] + p01[b_off] + p11[b_off] + 2) >>
                    2);
                dst += 3;
            }
        }
        return;
    }

    // General area-box downscale for arbitrary resolutions.
    for (int dy = 0; dy < dst_h; ++dy) {
        const int sy0 = (dy * src_h) / dst_h;
        const int sy1 = std::max(sy0 + 1, ((dy + 1) * src_h) / dst_h);
        uint8_t *dst = dst_rgb + static_cast<size_t>(dy) * dst_w * 3;

        for (int dx = 0; dx < dst_w; ++dx) {
            const int sx0 = (dx * src_w) / dst_w;
            const int sx1 = std::max(sx0 + 1, ((dx + 1) * src_w) / dst_w);

            int sum_r = 0;
            int sum_g = 0;
            int sum_b = 0;
            int count = 0;

            for (int sy = sy0; sy < sy1; ++sy) {
                const uint8_t *row = src + static_cast<size_t>(sy) * src_stride;
                for (int sx = sx0; sx < sx1; ++sx) {
                    const uint8_t *p = row + static_cast<size_t>(sx) * 4;
                    sum_r += p[r_off];
                    sum_g += p[g_off];
                    sum_b += p[b_off];
                    ++count;
                }
            }

            dst[0] = static_cast<uint8_t>(sum_r / count);
            dst[1] = static_cast<uint8_t>(sum_g / count);
            dst[2] = static_cast<uint8_t>(sum_b / count);
            dst += 3;
        }
    }
}

void resize_depth_bilinear(const float *src, int src_w, int src_h, float *dst,
                           int dst_w, int dst_h) {
    if (src == nullptr || dst == nullptr || src_w <= 0 || src_h <= 0 ||
        dst_w <= 0 || dst_h <= 0) {
        return;
    }
    if (src_w == dst_w && src_h == dst_h) {
        std::copy(src, src + static_cast<size_t>(src_w) * src_h, dst);
        return;
    }

    for (int dy = 0; dy < dst_h; ++dy) {
        const float fy =
            (dst_h > 1) ? (static_cast<float>(dy) * (src_h - 1)) / (dst_h - 1)
                        : 0.0f;
        const int y0 = static_cast<int>(fy);
        const int y1 = std::min(y0 + 1, src_h - 1);
        const float wy = fy - static_cast<float>(y0);

        for (int dx = 0; dx < dst_w; ++dx) {
            const float fx =
                (dst_w > 1)
                    ? (static_cast<float>(dx) * (src_w - 1)) / (dst_w - 1)
                    : 0.0f;
            const int x0 = static_cast<int>(fx);
            const int x1 = std::min(x0 + 1, src_w - 1);
            const float wx = fx - static_cast<float>(x0);

            const float v00 = src[static_cast<size_t>(y0) * src_w + x0];
            const float v10 = src[static_cast<size_t>(y0) * src_w + x1];
            const float v01 = src[static_cast<size_t>(y1) * src_w + x0];
            const float v11 = src[static_cast<size_t>(y1) * src_w + x1];

            const float top = v00 + wx * (v10 - v00);
            const float bot = v01 + wx * (v11 - v01);
            dst[static_cast<size_t>(dy) * dst_w + dx] = top + wy * (bot - top);
        }
    }
}

void box_mean_separable(const float *src, float *dst, std::vector<float> &tmp,
                        std::vector<float> &prefix, int w, int h, int radius) {
    tmp.resize(static_cast<size_t>(w) * h);
    prefix.resize(static_cast<size_t>(std::max(w, h) + 1));

    for (int y = 0; y < h; ++y) {
        const float *src_row = src + static_cast<size_t>(y) * w;
        float *tmp_row = tmp.data() + static_cast<size_t>(y) * w;
        prefix[0] = 0.0f;
        for (int x = 0; x < w; ++x) {
            prefix[x + 1] = prefix[x] + src_row[x];
        }
        for (int x = 0; x < w; ++x) {
            const int x0 = std::max(0, x - radius);
            const int x1 = std::min(w - 1, x + radius);
            tmp_row[x] = (prefix[x1 + 1] - prefix[x0]) /
                         static_cast<float>(x1 - x0 + 1);
        }
    }

    std::vector<float> &col_sum = prefix;
    col_sum.assign(static_cast<size_t>(w), 0.0f);
    const int init_y1 = std::min(h - 1, radius);
    for (int y = 0; y <= init_y1; ++y) {
        const float *trow = tmp.data() + static_cast<size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            col_sum[x] += trow[x];
        }
    }

    for (int y = 0; y < h; ++y) {
        const int y0 = std::max(0, y - radius);
        const int y1 = std::min(h - 1, y + radius);
        const float inv_cnt = 1.0f / static_cast<float>(y1 - y0 + 1);
        float *dst_row = dst + static_cast<size_t>(y) * w;
        for (int x = 0; x < w; ++x) {
            dst_row[x] = col_sum[x] * inv_cnt;
        }

        if (y + 1 < h) {
            const int add_y = y + 1 + radius;
            const int sub_y = y - radius;
            if (add_y < h) {
                const float *arow = tmp.data() + static_cast<size_t>(add_y) * w;
                for (int x = 0; x < w; ++x) {
                    col_sum[x] += arow[x];
                }
            }
            if (sub_y >= 0) {
                const float *srow = tmp.data() + static_cast<size_t>(sub_y) * w;
                for (int x = 0; x < w; ++x) {
                    col_sum[x] -= srow[x];
                }
            }
        }
    }
}

void DepthTemporalSmoother::reset() {
    width_ = 0;
    height_ = 0;
    has_bounds_ = false;
    ema_low_ = 0.0f;
    ema_high_ = 1.0f;
    smoothed_.clear();
}

void DepthTemporalSmoother::process(const float *raw_depth, int w, int h,
                                    std::vector<float> &out_depth,
                                    float min_alpha,
                                    float scene_cut_threshold,
                                    float dt_sec) {
    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (raw_depth == nullptr || n == 0) {
        return;
    }

    out_depth.resize(n);

    float raw_min = 0.0f;
    float raw_max = 0.0f;
    std::vector<float> finite_vals;
    finite_vals.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const float v = raw_depth[i];
        if (!std::isfinite(v)) {
            continue;
        }
        if (finite_vals.empty()) {
            raw_min = v;
            raw_max = v;
        } else {
            raw_min = std::min(raw_min, v);
            raw_max = std::max(raw_max, v);
        }
        finite_vals.push_back(v);
    }

    const size_t finite_count = finite_vals.size();
    if (finite_count == 0) {
        width_ = w;
        height_ = h;
        has_bounds_ = false;
        ema_low_ = 0.0f;
        ema_high_ = 1.0f;
        smoothed_.assign(n, 0.0f);
        out_depth = smoothed_;
        return;
    }

    // Exact 2nd-98th percentile normalization via O(N) nth_element.
    float p_low = raw_min;
    float p_high = raw_max;
    if (finite_count >= 16) {
        const size_t idx_low =
            static_cast<size_t>(0.02 * static_cast<double>(finite_count - 1));
        const size_t idx_high =
            static_cast<size_t>(0.98 * static_cast<double>(finite_count - 1));
        std::nth_element(finite_vals.begin(),
                         finite_vals.begin() + static_cast<ptrdiff_t>(idx_low),
                         finite_vals.end());
        p_low = finite_vals[idx_low];
        if (idx_high > idx_low) {
            std::nth_element(
                finite_vals.begin() + static_cast<ptrdiff_t>(idx_low + 1),
                finite_vals.begin() + static_cast<ptrdiff_t>(idx_high),
                finite_vals.end());
            p_high = finite_vals[idx_high];
        } else {
            p_high = p_low;
        }
        if (p_high - p_low < 1e-5f) {
            p_low = raw_min;
            p_high = raw_max;
        }
    }

    const float frame_range = std::max(p_high - p_low, 1e-6f);
    std::vector<float> frame_norm(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        const float v = raw_depth[i];
        frame_norm[i] =
            std::isfinite(v) ? clamp01((v - p_low) / frame_range) : 0.0f;
    }

    const bool have_prev =
        (width_ == w && height_ == h && smoothed_.size() == n && has_bounds_);
    float mean_diff = 0.0f;
    if (have_prev) {
        float abs_diff = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            abs_diff += std::fabs(frame_norm[i] - smoothed_[i]);
        }
        mean_diff = abs_diff / static_cast<float>(n);
    }

    if (!have_prev || mean_diff > scene_cut_threshold) {
        width_ = w;
        height_ = h;
        ema_low_ = p_low;
        ema_high_ = p_high;
        has_bounds_ = true;
        smoothed_ = std::move(frame_norm);
        out_depth = smoothed_;
        return;
    }

    const float safe_dt = std::clamp(dt_sec, 0.005f, 0.25f);
    const float bound_alpha =
        std::clamp(1.0f - std::exp(-safe_dt / 0.22f), 0.05f, 0.50f);
    const float base_alpha =
        std::clamp(1.0f - std::exp(-safe_dt / 0.12f), min_alpha, 1.0f);

    ema_low_ += bound_alpha * (p_low - ema_low_);
    ema_high_ += bound_alpha * (p_high - ema_high_);
    const float ema_range = std::max(ema_high_ - ema_low_, 1e-6f);

    for (size_t i = 0; i < n; ++i) {
        const float raw_v = raw_depth[i];
        const float curr = std::isfinite(raw_v)
                               ? clamp01((raw_v - ema_low_) / ema_range)
                               : smoothed_[i];
        const float diff = std::fabs(curr - smoothed_[i]);
        const float px_alpha =
            std::clamp(std::max(base_alpha, diff * 3.5f), base_alpha, 1.0f);
        smoothed_[i] += px_alpha * (curr - smoothed_[i]);
    }

    out_depth = smoothed_;
}

void guided_filter_depth_rgb(const uint8_t *guide_rgb, const float *src_depth,
                             float *dst_depth, int w, int h, int radius,
                             float eps) {
    if (guide_rgb == nullptr || src_depth == nullptr || dst_depth == nullptr ||
        w <= 0 || h <= 0) {
        return;
    }

    const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (radius <= 0) {
        for (size_t i = 0; i < n; ++i) {
            dst_depth[i] =
                std::isfinite(src_depth[i]) ? clamp01(src_depth[i]) : 0.0f;
        }
        return;
    }

    std::vector<float> guide_full(n);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t *rgb = guide_rgb + i * 3;
        guide_full[i] =
            (0.299f * rgb[0] + 0.587f * rgb[1] + 0.114f * rgb[2]) / 255.0f;
    }

    const float safe_eps = std::max(eps, 1e-6f);
    std::vector<float> tmp;
    std::vector<float> prefix;

    if (w >= 64 && h >= 64 && radius >= 2) {
        const int sw = w / 2;
        const int sh = h / 2;
        const int sub_r = std::max(1, radius / 2);
        const size_t sn = static_cast<size_t>(sw) * static_cast<size_t>(sh);

        std::vector<float> sub_I(sn);
        std::vector<float> sub_P(sn);
        std::vector<float> sub_prod(sn);
        for (int sy = 0; sy < sh; ++sy) {
            const int y0 = sy * 2;
            const int y1 = std::min(y0 + 1, h - 1);
            for (int sx = 0; sx < sw; ++sx) {
                const int x0 = sx * 2;
                const int x1 = std::min(x0 + 1, w - 1);
                const size_t i00 = static_cast<size_t>(y0) * w + x0;
                const size_t i10 = static_cast<size_t>(y0) * w + x1;
                const size_t i01 = static_cast<size_t>(y1) * w + x0;
                const size_t i11 = static_cast<size_t>(y1) * w + x1;

                sub_I[static_cast<size_t>(sy) * sw + sx] =
                    0.25f * (guide_full[i00] + guide_full[i10] +
                             guide_full[i01] + guide_full[i11]);

                auto safe_d = [&](size_t idx) -> float {
                    return std::isfinite(src_depth[idx])
                               ? clamp01(src_depth[idx])
                               : 0.0f;
                };
                sub_P[static_cast<size_t>(sy) * sw + sx] =
                    0.25f *
                    (safe_d(i00) + safe_d(i10) + safe_d(i01) + safe_d(i11));
            }
        }

        std::vector<float> mean_I(sn);
        std::vector<float> mean_P(sn);
        std::vector<float> mean_II(sn);
        std::vector<float> mean_IP(sn);

        box_mean_separable(sub_I.data(), mean_I.data(), tmp, prefix, sw, sh,
                           sub_r);
        box_mean_separable(sub_P.data(), mean_P.data(), tmp, prefix, sw, sh,
                           sub_r);

        for (size_t i = 0; i < sn; ++i) {
            sub_prod[i] = sub_I[i] * sub_I[i];
        }
        box_mean_separable(sub_prod.data(), mean_II.data(), tmp, prefix, sw, sh,
                           sub_r);

        for (size_t i = 0; i < sn; ++i) {
            sub_prod[i] = sub_I[i] * sub_P[i];
        }
        box_mean_separable(sub_prod.data(), mean_IP.data(), tmp, prefix, sw, sh,
                           sub_r);

        std::vector<float> a(sn);
        std::vector<float> b(sn);
        for (size_t i = 0; i < sn; ++i) {
            const float var_I =
                std::max(0.0f, mean_II[i] - mean_I[i] * mean_I[i]);
            const float cov_IP = mean_IP[i] - mean_I[i] * mean_P[i];
            a[i] = cov_IP / (var_I + safe_eps);
            b[i] = mean_P[i] - a[i] * mean_I[i];
        }

        std::vector<float> &mean_a = mean_II;
        std::vector<float> &mean_b = mean_IP;
        box_mean_separable(a.data(), mean_a.data(), tmp, prefix, sw, sh, sub_r);
        box_mean_separable(b.data(), mean_b.data(), tmp, prefix, sw, sh, sub_r);

        for (int y = 0; y < h; ++y) {
            const float fy = std::clamp(
                (static_cast<float>(y) + 0.5f) * 0.5f - 0.5f, 0.0f,
                static_cast<float>(sh - 1));
            const int y0 = static_cast<int>(fy);
            const int y1 = std::min(y0 + 1, sh - 1);
            const float wy = fy - static_cast<float>(y0);
            const size_t row0 = static_cast<size_t>(y0) * sw;
            const size_t row1 = static_cast<size_t>(y1) * sw;
            const size_t out_row = static_cast<size_t>(y) * w;

            for (int x = 0; x < w; ++x) {
                const float fx = std::clamp(
                    (static_cast<float>(x) + 0.5f) * 0.5f - 0.5f, 0.0f,
                    static_cast<float>(sw - 1));
                const int x0 = static_cast<int>(fx);
                const int x1 = std::min(x0 + 1, sw - 1);
                const float wx = fx - static_cast<float>(x0);

                const float a0 =
                    mean_a[row0 + x0] +
                    wx * (mean_a[row0 + x1] - mean_a[row0 + x0]);
                const float a1 =
                    mean_a[row1 + x0] +
                    wx * (mean_a[row1 + x1] - mean_a[row1 + x0]);
                const float b0 =
                    mean_b[row0 + x0] +
                    wx * (mean_b[row0 + x1] - mean_b[row0 + x0]);
                const float b1 =
                    mean_b[row1 + x0] +
                    wx * (mean_b[row1 + x1] - mean_b[row1 + x0]);

                const float a_up = a0 + wy * (a1 - a0);
                const float b_up = b0 + wy * (b1 - b0);
                const size_t idx = out_row + static_cast<size_t>(x);
                dst_depth[idx] = clamp01(a_up * guide_full[idx] + b_up);
            }
        }
        return;
    }

    std::vector<float> p(n);
    std::vector<float> prod(n);
    for (size_t i = 0; i < n; ++i) {
        p[i] = std::isfinite(src_depth[i]) ? clamp01(src_depth[i]) : 0.0f;
    }

    std::vector<float> mean_I(n);
    std::vector<float> mean_P(n);
    std::vector<float> mean_II(n);
    std::vector<float> mean_IP(n);

    box_mean_separable(guide_full.data(), mean_I.data(), tmp, prefix, w, h,
                       radius);
    box_mean_separable(p.data(), mean_P.data(), tmp, prefix, w, h, radius);

    for (size_t i = 0; i < n; ++i) {
        prod[i] = guide_full[i] * guide_full[i];
    }
    box_mean_separable(prod.data(), mean_II.data(), tmp, prefix, w, h, radius);

    for (size_t i = 0; i < n; ++i) {
        prod[i] = guide_full[i] * p[i];
    }
    box_mean_separable(prod.data(), mean_IP.data(), tmp, prefix, w, h, radius);

    std::vector<float> a(n);
    std::vector<float> b(n);
    for (size_t i = 0; i < n; ++i) {
        const float var_I =
            std::max(0.0f, mean_II[i] - mean_I[i] * mean_I[i]);
        const float cov_IP = mean_IP[i] - mean_I[i] * mean_P[i];
        a[i] = cov_IP / (var_I + safe_eps);
        b[i] = mean_P[i] - a[i] * mean_I[i];
    }

    std::vector<float> &mean_a = mean_II;
    std::vector<float> &mean_b = mean_IP;
    box_mean_separable(a.data(), mean_a.data(), tmp, prefix, w, h, radius);
    box_mean_separable(b.data(), mean_b.data(), tmp, prefix, w, h, radius);

    for (size_t i = 0; i < n; ++i) {
        dst_depth[i] = clamp01(mean_a[i] * guide_full[i] + mean_b[i]);
    }
}

} // namespace stereo3d::detail
