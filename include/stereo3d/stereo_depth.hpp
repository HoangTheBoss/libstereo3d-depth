#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace stereo3d {

/**
 * Packed stereo output layouts negotiated via `/launch` `stereo3d=*`.
 */
enum class StereoMode : std::uint8_t {
    Off = 0,
    RgbdHalf = 1,
    RgbdFull = 2,
    SbsHalf = 3,
    SbsFull = 4,
    NativeHalf = 5,
};

inline bool stereo_mode_uses_ai_depth(StereoMode mode) {
    return mode == StereoMode::RgbdHalf || mode == StereoMode::RgbdFull ||
           mode == StereoMode::SbsHalf || mode == StereoMode::SbsFull;
}

inline bool stereo_mode_uses_ai_depth(int mode) {
    return mode >= static_cast<int>(StereoMode::RgbdHalf) &&
           mode <= static_cast<int>(StereoMode::SbsFull);
}

struct Resolution {
    int width = 0;
    int height = 0;
};

/**
 * Parses `off`, `rgbd_half`, `rgbd_full`, `sbs_half`, `sbs_full`
 * (plus shorthand `rgbd` -> `RgbdHalf`, `sbs` -> `SbsHalf`).
 */
StereoMode parse_stereo_mode(std::string_view s);

const char *stereo_mode_name(StereoMode mode);

/**
 * Returns the virtual/capture render resolution for a given encoded stream
 * resolution, decoupling supersampled capture from the final packed stream.
 */
Resolution compute_render_resolution(int stream_w, int stream_h, StereoMode mode,
                                     int render_scale = 2);

struct EngineConfig {
    std::string model_dir;
    int depth_fps = 30;
    bool hud_flatten = true;
    float hud_strength = 0.85f;
    bool use_gpu = true;
    int input_max_dim = 256;
};

struct DepthHudFrame {
    int width = 0;
    int height = 0;
    /// Packed RG8 row-major (`width * height * 2`): R = depth [0..255] (near=255),
    /// G = static-HUD weight [0..255] (255 = pure HUD).
    std::vector<std::uint8_t> rg8;
    std::uint64_t seq = 0;
    double last_infer_ms = 0.0;
    double avg_period_ms = 0.0;
    double jitter_ms = 0.0;
};

/**
 * Thread-safe, deadline-paced async AI depth + static-HUD flattening worker.
 * Designed so 60+ Hz video capture/encode threads never block on inference.
 */
class AsyncDepthEngine {
  public:
    AsyncDepthEngine();
    ~AsyncDepthEngine();

    AsyncDepthEngine(const AsyncDepthEngine &) = delete;
    AsyncDepthEngine &operator=(const AsyncDepthEngine &) = delete;

    bool init(const EngineConfig &cfg, std::string &err);
    void shutdown();
    bool is_ready() const;
    std::string backend_name() const;

    /**
     * Returns true when the worker is ready for another downscaled RGB sample
     * according to `depth_fps` pacing, allowing callers to skip GPU readbacks
     * on intermediate frames.
     */
    bool wants_input_frame() const;

    /**
     * Enqueues a 4-byte-per-pixel (`RGBA8` or `BGRA8`) frame for depth+HUD
     * processing. Downscales oversized inputs quickly and overwrites any
     * unconsumed pending sample without blocking. If `stride_bytes <= 0`,
     * tightly packed `width * 4` is assumed.
     */
    void submit_frame(const std::uint8_t *pixels, int width, int height,
                      int stride_bytes, bool is_bgra);

    /**
     * Copies a newer RG8 depth+HUD map into `out` if `out.seq` is stale.
     * Leaves `out` unchanged and returns false otherwise.
     */
    bool fetch_latest_rg8(DepthHudFrame &out) const;

    void update_hud_settings(bool hud_flatten, float hud_strength);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/**
 * Software CPU fallback compositor (for SW encode or tests): applies 2x Fast
 * Guided Filter to upsampled depth against current RGB, flattens static HUD
 * regions toward `hud_plane_depth`, and writes `RgbdHalf`/`RgbdFull`/`SbsHalf`/
 * `SbsFull` into `dst_bgra`.
 */
void compose_stereo_bgra(const std::uint8_t *src_bgra, int src_w, int src_h,
                         int src_stride, const DepthHudFrame *depth_hud,
                         StereoMode mode, float separation, float convergence,
                         float hud_plane_depth, std::uint8_t *dst_bgra,
                         int dst_w, int dst_h, int dst_stride);

/**
 * Exposes static-HUD detector directly for deterministic testing or standalone
 * callers running at fixed timesteps.
 */
class StaticHudDetector {
  public:
    StaticHudDetector();
    ~StaticHudDetector();

    StaticHudDetector(const StaticHudDetector &) = delete;
    StaticHudDetector &operator=(const StaticHudDetector &) = delete;

    void reset();
    void update_rgb24(const std::uint8_t *rgb, int w, int h, float dt_sec,
                      bool enabled, float strength,
                      std::vector<float> &hud_alpha_out);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace stereo3d
