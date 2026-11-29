#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace stereo3d::detail {

class IDepthEstimator {
  public:
    virtual ~IDepthEstimator() = default;
    virtual const char *backend_name() const = 0;
    virtual bool estimate(const uint8_t *rgb, int width, int height,
                          std::vector<float> &depth_out, int &depth_w,
                          int &depth_h) = 0;
};

class HeuristicDepthEstimator : public IDepthEstimator {
  public:
    const char *backend_name() const override { return "heuristic-cpu"; }
    bool estimate(const uint8_t *rgb, int width, int height,
                  std::vector<float> &depth_out, int &depth_w,
                  int &depth_h) override;

  private:
    static constexpr int kGridW = 80;
    static constexpr int kGridH = 48;
    std::vector<float> prev_luma_;
    std::vector<float> prev_depth_;
};

std::string find_depth_model_param(const std::string &configured_dir);

std::unique_ptr<IDepthEstimator>
create_best_depth_estimator(const std::string &model_dir, int input_max_dim,
                            bool use_gpu, std::string &status_out);

#ifdef STEREO3D_HAVE_NCNN
std::unique_ptr<IDepthEstimator> create_ncnn_depth_estimator(
    const std::string &param_path, int input_w, int input_h, bool use_gpu,
    std::string &error_out);
#endif

} // namespace stereo3d::detail
