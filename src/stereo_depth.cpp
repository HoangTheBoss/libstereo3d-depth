#include "stereo3d/stereo_depth.hpp"

#include "depth_estimator.hpp"
#include "hud_detector.hpp"
#include "image_ops.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>

namespace stereo3d {

namespace {
inline float clamp01(float v) { return std::clamp(v, 0.0f, 1.0f); }

inline float smoothstep01(float edge0, float edge1, float x) {
    if (edge1 <= edge0) {
        return x >= edge1 ? 1.0f : 0.0f;
    }
    const float t = clamp01((x - edge0) / (edge1 - edge0));
    return t * t * (3.0f - 2.0f * t);
}

std::string lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

float sparse_rgb_mad(const uint8_t *a, const uint8_t *b, int w, int h) {
    if (a == nullptr || b == nullptr || w <= 0 || h <= 0) {
        return 255.0f;
    }
    const int step_x = std::max(1, w / 16);
    const int step_y = std::max(1, h / 16);
    long long sum = 0;
    int count = 0;
    for (int y = step_y / 2; y < h; y += step_y) {
        const uint8_t *row_a = a + static_cast<size_t>(y) * w * 3;
        const uint8_t *row_b = b + static_cast<size_t>(y) * w * 3;
        for (int x = step_x / 2; x < w; x += step_x) {
            const size_t off = static_cast<size_t>(x) * 3;
            sum += std::abs(static_cast<int>(row_a[off + 0]) -
                            static_cast<int>(row_b[off + 0]));
            sum += std::abs(static_cast<int>(row_a[off + 1]) -
                            static_cast<int>(row_b[off + 1]));
            sum += std::abs(static_cast<int>(row_a[off + 2]) -
                            static_cast<int>(row_b[off + 2]));
            count += 3;
        }
    }
    return count > 0 ? static_cast<float>(sum) / static_cast<float>(count)
                     : 255.0f;
}
} // namespace

StereoMode parse_stereo_mode(std::string_view s) {
    const std::string low = lower_ascii(s);
    if (low == "rgbd_half" || low == "rgbd" || low == "1") {
        return StereoMode::RgbdHalf;
    }
    if (low == "rgbd_full" || low == "2") {
        return StereoMode::RgbdFull;
    }
    if (low == "sbs_half" || low == "sbs" || low == "3") {
        return StereoMode::SbsHalf;
    }
    if (low == "sbs_full" || low == "4") {
        return StereoMode::SbsFull;
    }
    if (low == "native_half" || low == "passthrough_half" || low == "5") {
        return StereoMode::NativeHalf;
    }
    return StereoMode::Off;
}

const char *stereo_mode_name(StereoMode mode) {
    switch (mode) {
    case StereoMode::RgbdHalf:
        return "rgbd_half";
    case StereoMode::RgbdFull:
        return "rgbd_full";
    case StereoMode::SbsHalf:
        return "sbs_half";
    case StereoMode::SbsFull:
        return "sbs_full";
    case StereoMode::NativeHalf:
        return "native_half";
    case StereoMode::Off:
    default:
        return "off";
    }
}

Resolution compute_render_resolution(int stream_w, int stream_h, StereoMode mode,
                                     int render_scale) {
    if (stream_w <= 0 || stream_h <= 0 || mode == StereoMode::Off) {
        return {stream_w, stream_h};
    }
    const int scale = std::clamp(render_scale, 1, 3);
    int rw = stream_w;
    int rh = stream_h;
    switch (mode) {
    case StereoMode::RgbdHalf:
    case StereoMode::RgbdFull:
    case StereoMode::SbsFull:
    case StereoMode::NativeHalf:
        rw = (stream_w / 2) * scale;
        rh = stream_h * scale;
        break;
    case StereoMode::SbsHalf:
        rw = stream_w;
        rh = stream_h;
        break;
    case StereoMode::Off:
    default:
        break;
    }
    // Keep even dimensions cleanly divisible for YUV420 / virtual display modes.
    rw = std::max(2, (rw + 1) & ~1);
    rh = std::max(2, (rh + 1) & ~1);
    return {rw, rh};
}

struct AsyncDepthEngine::Impl {
    using clock = std::chrono::steady_clock;

    EngineConfig cfg;
    std::unique_ptr<detail::IDepthEstimator> estimator;
    std::string backend_desc;
    std::atomic<bool> ready{false};
    std::atomic<int64_t> last_submit_ns{0};
    std::atomic<bool> hud_flatten{true};
    std::atomic<float> hud_strength{0.85f};

    std::mutex in_mutex;
    std::condition_variable in_cv;
    bool stop = false;
    bool has_pending = false;
    int pending_w = 0;
    int pending_h = 0;
    std::vector<uint8_t> pending_rgb;

    mutable std::mutex out_mutex;
    DepthHudFrame latest;

    std::thread worker;

    ~Impl() { stop_worker(); }

    void stop_worker() {
        {
            std::lock_guard<std::mutex> lock(in_mutex);
            stop = true;
        }
        in_cv.notify_all();
        if (worker.joinable()) {
            worker.join();
        }
        estimator.reset();
        ready.store(false);
    }

    void run() {
        std::vector<uint8_t> work_rgb;
        std::vector<uint8_t> prev_inferred_rgb;
        int prev_inferred_w = 0;
        int prev_inferred_h = 0;
        std::vector<float> raw_depth;
        int dw = 0;
        int dh = 0;
        std::vector<float> resized_depth;
        std::vector<float> smoothed_depth;
        std::vector<float> hud_alpha;
        std::vector<uint8_t> packed_rg8;
        detail::DepthTemporalSmoother smoother;
        detail::HudDetector hud_detector;

        const int target_fps = std::clamp(cfg.depth_fps, 0, 120);
        const bool paced = target_fps > 0;
        const auto period =
            paced ? std::chrono::duration_cast<clock::duration>(
                        std::chrono::duration<double>(1.0 / target_fps))
                  : clock::duration::zero();
        clock::time_point next_deadline{};
        clock::time_point last_complete{};
        bool has_completed = false;
        uint64_t completed_count = 0;
        double avg_period_ms = paced ? (1000.0 / target_fps) : 0.0;
        double jitter_ms = 0.0;

        while (true) {
            int w = 0;
            int h = 0;
            {
                std::unique_lock<std::mutex> lock(in_mutex);
                if (paced && has_completed) {
                    in_cv.wait_until(lock, next_deadline,
                                     [this] { return stop; });
                    if (stop) {
                        break;
                    }
                }
                in_cv.wait(lock, [this] { return stop || has_pending; });
                if (stop) {
                    break;
                }
                work_rgb.swap(pending_rgb);
                w = pending_w;
                h = pending_h;
                has_pending = false;
            }

            const auto t0 = clock::now();
            if (paced) {
                if (!has_completed) {
                    next_deadline = t0 + period;
                } else {
                    next_deadline += period;
                    if (t0 > next_deadline) {
                        next_deadline = t0 + period;
                    }
                }
            }

            bool have_depth =
                (prev_inferred_w == w && prev_inferred_h == h &&
                 !raw_depth.empty() && dw > 0 && dh > 0 &&
                 sparse_rgb_mad(work_rgb.data(), prev_inferred_rgb.data(), w,
                                h) < 1.5f);
            if (!have_depth && estimator &&
                estimator->estimate(work_rgb.data(), w, h, raw_depth, dw, dh)) {
                prev_inferred_rgb = work_rgb;
                prev_inferred_w = w;
                prev_inferred_h = h;
                have_depth = true;
            }
            if (have_depth) {
                const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
                resized_depth.resize(n);
                detail::resize_depth_bilinear(raw_depth.data(), dw, dh,
                                              resized_depth.data(), w, h);

                const auto t_now = clock::now();
                const float dt_sec =
                    has_completed
                        ? std::chrono::duration<float>(t_now - last_complete)
                              .count()
                        : (paced ? (1.0f / static_cast<float>(target_fps))
                                 : (1.0f / 30.0f));

                smoother.process(resized_depth.data(), w, h, smoothed_depth,
                                 0.20f, 0.12f, dt_sec);
                hud_detector.update(
                    work_rgb.data(), w, h, dt_sec,
                    hud_flatten.load(std::memory_order_relaxed),
                    hud_strength.load(std::memory_order_relaxed), hud_alpha);

                packed_rg8.resize(n * 2);
                for (size_t i = 0; i < n; ++i) {
                    packed_rg8[i * 2 + 0] = static_cast<uint8_t>(
                        std::lround(clamp01(smoothed_depth[i]) * 255.0f));
                    packed_rg8[i * 2 + 1] = static_cast<uint8_t>(
                        std::lround(clamp01(hud_alpha[i]) * 255.0f));
                }

                const auto t1 = clock::now();
                const double infer_ms =
                    std::chrono::duration<double, std::milli>(t1 - t0).count();

                if (has_completed) {
                    const double inst_period_ms =
                        std::chrono::duration<double, std::milli>(
                            t_now - last_complete)
                            .count();
                    if (completed_count == 1) {
                        if (!paced) {
                            avg_period_ms = inst_period_ms;
                        }
                    } else {
                        avg_period_ms +=
                            0.15 * (inst_period_ms - avg_period_ms);
                        jitter_ms +=
                            0.15 *
                            (std::fabs(inst_period_ms - avg_period_ms) -
                             jitter_ms);
                    }
                }
                ++completed_count;
                last_complete = t_now;
                has_completed = true;

                std::lock_guard<std::mutex> out_lock(out_mutex);
                latest.width = w;
                latest.height = h;
                latest.rg8.swap(packed_rg8);
                latest.seq += 1;
                latest.last_infer_ms = infer_ms;
                latest.avg_period_ms = avg_period_ms;
                latest.jitter_ms = jitter_ms;
            }
        }
    }
};

AsyncDepthEngine::AsyncDepthEngine() : impl_(std::make_unique<Impl>()) {}

AsyncDepthEngine::~AsyncDepthEngine() = default;

bool AsyncDepthEngine::init(const EngineConfig &cfg, std::string &err) {
    shutdown();
    impl_ = std::make_unique<Impl>();
    impl_->cfg = cfg;
    impl_->hud_flatten.store(cfg.hud_flatten, std::memory_order_relaxed);
    impl_->hud_strength.store(std::clamp(cfg.hud_strength, 0.0f, 1.0f),
                              std::memory_order_relaxed);
    impl_->estimator = detail::create_best_depth_estimator(
        cfg.model_dir, cfg.input_max_dim, cfg.use_gpu, impl_->backend_desc);
    if (!impl_->estimator) {
        err = impl_->backend_desc;
        return false;
    }
    impl_->ready.store(true);
    impl_->worker = std::thread(&Impl::run, impl_.get());
    err = impl_->backend_desc;
    return true;
}

void AsyncDepthEngine::shutdown() {
    if (impl_) {
        impl_->stop_worker();
    }
}

bool AsyncDepthEngine::is_ready() const {
    return impl_ && impl_->ready.load();
}

std::string AsyncDepthEngine::backend_name() const {
    if (!impl_ || !impl_->estimator) {
        return "none";
    }
    return impl_->estimator->backend_name();
}

bool AsyncDepthEngine::wants_input_frame() const {
    if (!impl_ || !impl_->ready.load()) {
        return false;
    }
    const int fps = std::clamp(impl_->cfg.depth_fps, 0, 120);
    if (fps == 0) {
        return true;
    }
    const int64_t last = impl_->last_submit_ns.load(std::memory_order_relaxed);
    if (last == 0) {
        return true;
    }
    const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            Impl::clock::now().time_since_epoch())
                            .count();
    // Request a capture slightly ahead of the next inference period so an
    // async GPU readback lands in time for the worker's deadline.
    const int64_t threshold_ns = (700000000LL) / fps;
    return (now_ns - last) >= threshold_ns;
}

void AsyncDepthEngine::submit_frame(const std::uint8_t *pixels, int width,
                                    int height, int stride_bytes,
                                    bool is_bgra) {
    if (!impl_ || !impl_->ready.load() || pixels == nullptr || width <= 0 ||
        height <= 0) {
        return;
    }

    const int max_dim = std::clamp(impl_->cfg.input_max_dim, 64, 518);
    int dst_w = width;
    int dst_h = height;
    if (std::max(width, height) > max_dim) {
        if (width >= height) {
            dst_w = max_dim;
            dst_h = std::max(16, (height * max_dim + width / 2) / width);
        } else {
            dst_h = max_dim;
            dst_w = std::max(16, (width * max_dim + height / 2) / height);
        }
    }

    std::vector<uint8_t> rgb(static_cast<size_t>(dst_w) * dst_h * 3);
    detail::downscale_4ch_to_rgb24(pixels, width, height, stride_bytes, is_bgra,
                                   rgb.data(), dst_w, dst_h);

    const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            Impl::clock::now().time_since_epoch())
                            .count();
    impl_->last_submit_ns.store(now_ns, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lock(impl_->in_mutex);
        impl_->pending_w = dst_w;
        impl_->pending_h = dst_h;
        impl_->pending_rgb.swap(rgb);
        impl_->has_pending = true;
    }
    impl_->in_cv.notify_one();
}

bool AsyncDepthEngine::fetch_latest_rg8(DepthHudFrame &out) const {
    if (!impl_) {
        return false;
    }
    std::lock_guard<std::mutex> lock(impl_->out_mutex);
    if (impl_->latest.seq == 0 || impl_->latest.seq == out.seq) {
        return false;
    }
    out = impl_->latest;
    return true;
}

void AsyncDepthEngine::update_hud_settings(bool hud_flatten,
                                           float hud_strength) {
    if (!impl_) {
        return;
    }
    impl_->hud_flatten.store(hud_flatten, std::memory_order_relaxed);
    impl_->hud_strength.store(std::clamp(hud_strength, 0.0f, 1.0f),
                              std::memory_order_relaxed);
}

void compose_stereo_bgra(const std::uint8_t *src_bgra, int src_w, int src_h,
                         int src_stride, const DepthHudFrame *depth_hud,
                         StereoMode mode, float separation, float convergence,
                         float hud_plane_depth, std::uint8_t *dst_bgra,
                         int dst_w, int dst_h, int dst_stride) {
    if (src_bgra == nullptr || dst_bgra == nullptr || src_w <= 0 ||
        src_h <= 0 || dst_w < 2 || dst_h <= 0 ||
        !stereo_mode_uses_ai_depth(mode)) {
        return;
    }
    if (src_stride <= 0) {
        src_stride = src_w * 4;
    }
    if (dst_stride <= 0) {
        dst_stride = dst_w * 4;
    }

    const int half_w = dst_w / 2;
    const float scale = std::min(static_cast<float>(half_w) / src_w,
                                 static_cast<float>(dst_h) / src_h);
    const int fit_w =
        std::clamp(static_cast<int>(std::lround(src_w * scale)), 1, half_w);
    const int fit_h =
        std::clamp(static_cast<int>(std::lround(src_h * scale)), 1, dst_h);
    const int off_x = (half_w - fit_w) / 2;
    const int off_y = (dst_h - fit_h) / 2;

    if (off_x > 0 || off_y > 0 || fit_w != half_w || fit_h != dst_h) {
        for (int y = 0; y < dst_h; ++y) {
            uint8_t *row = dst_bgra + static_cast<size_t>(y) * dst_stride;
            for (int x = 0; x < dst_w; ++x) {
                row[x * 4 + 0] = 0;
                row[x * 4 + 1] = 0;
                row[x * 4 + 2] = 0;
                row[x * 4 + 3] = 255;
            }
        }
    }

    const size_t fit_n = static_cast<size_t>(fit_w) * fit_h;
    std::vector<uint8_t> half_rgb(fit_n * 3);
    detail::downscale_4ch_to_rgb24(src_bgra, src_w, src_h, src_stride, true,
                                   half_rgb.data(), fit_w, fit_h);

    std::vector<float> flat_depth(fit_n, 0.5f);
    std::vector<float> hud_alpha(fit_n, 0.0f);

    if (depth_hud != nullptr && depth_hud->width > 0 &&
        depth_hud->height > 0 &&
        depth_hud->rg8.size() ==
            static_cast<size_t>(depth_hud->width) * depth_hud->height * 2) {
        const size_t dn =
            static_cast<size_t>(depth_hud->width) * depth_hud->height;
        std::vector<float> src_d(dn);
        std::vector<float> src_h_alpha(dn);
        for (size_t i = 0; i < dn; ++i) {
            src_d[i] = static_cast<float>(depth_hud->rg8[i * 2 + 0]) / 255.0f;
            src_h_alpha[i] =
                static_cast<float>(depth_hud->rg8[i * 2 + 1]) / 255.0f;
        }

        std::vector<float> up_depth(fit_n);
        detail::resize_depth_bilinear(src_d.data(), depth_hud->width,
                                      depth_hud->height, up_depth.data(), fit_w,
                                      fit_h);
        detail::resize_depth_bilinear(src_h_alpha.data(), depth_hud->width,
                                      depth_hud->height, hud_alpha.data(),
                                      fit_w, fit_h);

        std::vector<float> guided_depth(fit_n);
        detail::guided_filter_depth_rgb(half_rgb.data(), up_depth.data(),
                                        guided_depth.data(), fit_w, fit_h, 4,
                                        0.002f);

        const float hp = clamp01(hud_plane_depth);
        for (size_t i = 0; i < fit_n; ++i) {
            const float ha = clamp01(hud_alpha[i]);
            flat_depth[i] =
                clamp01(guided_depth[i] * (1.0f - ha) + hp * ha);
        }
    }

    if (mode == StereoMode::RgbdHalf || mode == StereoMode::RgbdFull) {
        for (int y = 0; y < fit_h; ++y) {
            const uint8_t *rgb_row = half_rgb.data() + static_cast<size_t>(y) * fit_w * 3;
            const float *d_row = flat_depth.data() + static_cast<size_t>(y) * fit_w;
            uint8_t *dst_l = dst_bgra + static_cast<size_t>(off_y + y) * dst_stride +
                             static_cast<size_t>(off_x) * 4;
            uint8_t *dst_r = dst_l + static_cast<size_t>(half_w) * 4;

            for (int x = 0; x < fit_w; ++x) {
                dst_l[x * 4 + 0] = rgb_row[x * 3 + 2];
                dst_l[x * 4 + 1] = rgb_row[x * 3 + 1];
                dst_l[x * 4 + 2] = rgb_row[x * 3 + 0];
                dst_l[x * 4 + 3] = 255;

                const uint8_t gray = static_cast<uint8_t>(
                    std::lround(clamp01(d_row[x]) * 255.0f));
                dst_r[x * 4 + 0] = gray;
                dst_r[x * 4 + 1] = gray;
                dst_r[x * 4 + 2] = gray;
                dst_r[x * 4 + 3] = 255;
            }
        }
        return;
    }

    // SBS DIBR with foreground dilation + HUD zero-parallax clamping.
    std::vector<float> tmp(fit_n);
    std::vector<float> dilated(fit_n);
    constexpr int kDilateR = 3;
    for (int y = 0; y < fit_h; ++y) {
        for (int x = 0; x < fit_w; ++x) {
            float m = 0.0f;
            for (int dx = -kDilateR; dx <= kDilateR; ++dx) {
                const int sx = std::clamp(x + dx, 0, fit_w - 1);
                m = std::max(m, flat_depth[static_cast<size_t>(y) * fit_w + sx]);
            }
            tmp[static_cast<size_t>(y) * fit_w + x] = m;
        }
    }
    for (int y = 0; y < fit_h; ++y) {
        for (int x = 0; x < fit_w; ++x) {
            float s = 0.0f;
            int cnt = 0;
            for (int dy = -2; dy <= 2; ++dy) {
                const int sy = std::clamp(y + dy, 0, fit_h - 1);
                s += tmp[static_cast<size_t>(sy) * fit_w + x];
                ++cnt;
            }
            dilated[static_cast<size_t>(y) * fit_w + x] =
                s / static_cast<float>(cnt);
        }
    }

    const float sep = std::clamp(separation, 0.0f, 0.08f);
    const float conv = clamp01(convergence);
    for (int y = 0; y < fit_h; ++y) {
        const uint8_t *rgb_row = half_rgb.data() + static_cast<size_t>(y) * fit_w * 3;
        const float *d_row = dilated.data() + static_cast<size_t>(y) * fit_w;
        const float *h_row = hud_alpha.data() + static_cast<size_t>(y) * fit_w;
        uint8_t *dst_l = dst_bgra + static_cast<size_t>(off_y + y) * dst_stride +
                         static_cast<size_t>(off_x) * 4;
        uint8_t *dst_r = dst_l + static_cast<size_t>(half_w) * 4;

        for (int x = 0; x < fit_w; ++x) {
            const float u =
                (fit_w > 1) ? static_cast<float>(x) / static_cast<float>(fit_w - 1)
                            : 0.5f;
            const float h_dist = std::pow(std::fabs(u - 0.5f) * 2.0f, 1.5f);
            const float vignette = 1.0f - smoothstep01(0.75f, 1.0f, h_dist);
            const float non_hud = 1.0f - clamp01(h_row[x]);
            const float depth_diff = d_row[x] - conv;
            const float shift = sep * depth_diff * vignette * non_hud;

            auto sample_bgra = [&](float target_u, uint8_t *out) {
                const float fu =
                    clamp01(target_u) * static_cast<float>(fit_w - 1);
                const int x0 = static_cast<int>(fu);
                const int x1 = std::min(x0 + 1, fit_w - 1);
                const float frac = fu - static_cast<float>(x0);
                // RGB -> BGRA
                const float b0 = rgb_row[x0 * 3 + 2];
                const float b1 = rgb_row[x1 * 3 + 2];
                const float g0 = rgb_row[x0 * 3 + 1];
                const float g1 = rgb_row[x1 * 3 + 1];
                const float r0 = rgb_row[x0 * 3 + 0];
                const float r1 = rgb_row[x1 * 3 + 0];
                out[0] = static_cast<uint8_t>(std::lround(b0 + frac * (b1 - b0)));
                out[1] = static_cast<uint8_t>(std::lround(g0 + frac * (g1 - g0)));
                out[2] = static_cast<uint8_t>(std::lround(r0 + frac * (r1 - r0)));
                out[3] = 255;
            };

            sample_bgra(u - shift, dst_l + x * 4);
            sample_bgra(u + shift, dst_r + x * 4);
        }
    }
}

struct StaticHudDetector::Impl {
    detail::HudDetector detector;
};

StaticHudDetector::StaticHudDetector() : impl_(std::make_unique<Impl>()) {}
StaticHudDetector::~StaticHudDetector() = default;

void StaticHudDetector::reset() {
    if (impl_) {
        impl_->detector.reset();
    }
}

void StaticHudDetector::update_rgb24(const std::uint8_t *rgb, int w, int h,
                                     float dt_sec, bool enabled, float strength,
                                     std::vector<float> &hud_alpha_out) {
    if (impl_) {
        impl_->detector.update(rgb, w, h, dt_sec, enabled, strength,
                               hud_alpha_out);
    }
}

} // namespace stereo3d
