#pragma once

#include <cstdint>
#include <vector>

namespace stereo3d::detail {

void downscale_4ch_to_rgb24(const uint8_t *src, int src_w, int src_h,
                            int src_stride, bool src_is_bgr, uint8_t *dst_rgb,
                            int dst_w, int dst_h);

void resize_depth_bilinear(const float *src, int src_w, int src_h, float *dst,
                           int dst_w, int dst_h);

void box_mean_separable(const float *src, float *dst, std::vector<float> &tmp,
                        std::vector<float> &prefix, int w, int h, int radius);

class DepthTemporalSmoother {
  public:
    void reset();
    void process(const float *raw_depth, int w, int h,
                 std::vector<float> &out_depth, float min_alpha = 0.20f,
                 float scene_cut_threshold = 0.12f,
                 float dt_sec = 1.0f / 30.0f);

  private:
    int width_ = 0;
    int height_ = 0;
    bool has_bounds_ = false;
    float ema_low_ = 0.0f;
    float ema_high_ = 1.0f;
    std::vector<float> smoothed_;
};

void guided_filter_depth_rgb(const uint8_t *guide_rgb, const float *src_depth,
                             float *dst_depth, int w, int h, int radius = 4,
                             float eps = 0.002f);

} // namespace stereo3d::detail
