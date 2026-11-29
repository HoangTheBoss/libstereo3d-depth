#pragma once

#include <cstdint>
#include <vector>

namespace stereo3d::detail {

class HudDetector {
  public:
    void reset();
    void update(const uint8_t *rgb, int w, int h, float dt_sec, bool enabled,
                float strength, std::vector<float> &hud_alpha_out);

  private:
    int width_ = 0;
    int height_ = 0;
    std::vector<uint8_t> prev_rgb_;
    std::vector<float> prev_luma_;
    std::vector<float> cur_luma_;
    std::vector<float> persist_;
    std::vector<float> dilated_;
};

} // namespace stereo3d::detail
