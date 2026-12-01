#include "depth_estimator.hpp"

#include <ncnn/allocator.h>
#include <ncnn/gpu.h>
#include <ncnn/net.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace stereo3d::detail {
namespace {

int detect_fixed_dpt_square_size(const std::string &param_path) {
    std::ifstream in(param_path);
    if (!in) {
        return 0;
    }
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("MemoryData", 0) == 0) {
            if (line.find("0=384 1=325") != std::string::npos) {
                return 256;
            }
            if (line.find("0=384 1=1370") != std::string::npos) {
                return 518;
            }
        }
    }
    return 0;
}

class NcnnVulkanDepthEstimator : public IDepthEstimator {
  public:
    NcnnVulkanDepthEstimator(int input_w, int input_h, bool use_gpu)
        : input_w_(input_w), input_h_(input_h), want_gpu_(use_gpu) {
        blob_pool_.set_size_compare_ratio(0.0f);
        workspace_pool_.set_size_compare_ratio(0.0f);
    }

    ~NcnnVulkanDepthEstimator() override {
        net_.clear();
        blob_pool_.clear();
        workspace_pool_.clear();
        if (gpu_created_) {
            ncnn::destroy_gpu_instance();
        }
    }

    bool init(const std::string &param_path, std::string &error_out) {
        if (param_path.size() < 7 ||
            param_path.compare(param_path.size() - 6, 6, ".param") != 0) {
            error_out = "expected a .param path";
            return false;
        }
        const std::string bin_path =
            param_path.substr(0, param_path.size() - 6) + ".bin";

        const int fixed_square_size = detect_fixed_dpt_square_size(param_path);
        if (fixed_square_size > 0 &&
            (input_w_ != fixed_square_size || input_h_ != fixed_square_size)) {
            input_w_ = fixed_square_size;
            input_h_ = fixed_square_size;
        }

        net_.opt.blob_allocator = &blob_pool_;
        net_.opt.workspace_allocator = &workspace_pool_;

        if (want_gpu_ && ncnn::create_gpu_instance() == 0) {
            gpu_created_ = true;
            if (ncnn::get_gpu_count() > 0) {
                net_.opt.use_vulkan_compute = true;
                net_.opt.use_fp16_packed = true;
                net_.opt.use_fp16_storage = true;
                net_.opt.use_fp16_arithmetic = true;
                net_.opt.use_cooperative_matrix = true;
                using_vulkan_ = true;
            } else {
                net_.opt.use_vulkan_compute = false;
                net_.opt.num_threads = 4;
                using_vulkan_ = false;
            }
        } else {
            net_.opt.use_vulkan_compute = false;
            net_.opt.num_threads = 4;
            using_vulkan_ = false;
        }

        if (net_.load_param(param_path.c_str()) != 0) {
            error_out = "failed to load " + param_path;
            return false;
        }
        if (net_.load_model(bin_path.c_str()) != 0) {
            error_out = "failed to load " + bin_path;
            return false;
        }

        const auto &inputs = net_.input_names();
        const auto &outputs = net_.output_names();
        if (inputs.empty() || outputs.empty()) {
            error_out = "ncnn model has empty input or output blob names";
            return false;
        }
        in_name_ = inputs[0];
        out_name_ = outputs[0];

        ncnn::Mat warmup_in(input_w_, input_h_, 3);
        warmup_in.fill(0.0f);
        ncnn::Extractor ex = net_.create_extractor();
        if (ex.input(in_name_.c_str(), warmup_in) == 0) {
            ncnn::Mat warmup_out;
            ex.extract(out_name_.c_str(), warmup_out);
        }
        return true;
    }

    const char *backend_name() const override {
        return using_vulkan_ ? "ncnn-vulkan" : "ncnn-cpu";
    }

    bool estimate(const uint8_t *rgb, int width, int height,
                  std::vector<float> &depth_out, int &depth_w,
                  int &depth_h) override {
        if (rgb == nullptr || width <= 0 || height <= 0) {
            return false;
        }

        ncnn::Mat in;
        int scaled_w = input_w_;
        int scaled_h = input_h_;
        int pad_left = 0;
        int pad_top = 0;

        if (input_w_ == input_h_) {
            const float scale = std::min(static_cast<float>(input_w_) / width,
                                         static_cast<float>(input_h_) / height);
            scaled_w = std::clamp(static_cast<int>(width * scale + 0.5f), 1,
                                  input_w_);
            scaled_h = std::clamp(static_cast<int>(height * scale + 0.5f), 1,
                                  input_h_);
            pad_left = (input_w_ - scaled_w) / 2;
            const int pad_right = input_w_ - scaled_w - pad_left;
            pad_top = (input_h_ - scaled_h) / 2;
            const int pad_bottom = input_h_ - scaled_h - pad_top;

            ncnn::Mat resized = ncnn::Mat::from_pixels_resize(
                rgb, ncnn::Mat::PIXEL_RGB, width, height, scaled_w, scaled_h);
            const int border_type =
                (pad_top < scaled_h && pad_bottom < scaled_h &&
                 pad_left < scaled_w && pad_right < scaled_w)
                    ? ncnn::BORDER_REFLECT
                    : ncnn::BORDER_REPLICATE;
            ncnn::copy_make_border(resized, in, pad_top, pad_bottom, pad_left,
                                   pad_right, border_type, 0.0f);
        } else {
            in = ncnn::Mat::from_pixels_resize(
                rgb, ncnn::Mat::PIXEL_RGB, width, height, input_w_, input_h_);
        }

        const float mean_vals[3] = {123.675f, 116.28f, 103.53f};
        const float norm_vals[3] = {1.0f / 58.395f, 1.0f / 57.12f,
                                    1.0f / 57.375f};
        in.substract_mean_normalize(mean_vals, norm_vals);

        ncnn::Extractor ex = net_.create_extractor();
        if (ex.input(in_name_.c_str(), in) != 0) {
            return false;
        }
        ncnn::Mat out;
        if (ex.extract(out_name_.c_str(), out) != 0 || out.empty() ||
            out.w <= 0 || out.h <= 0) {
            return false;
        }

        const ncnn::Mat out_c0 = out.channel(0);

        if (input_w_ == input_h_ &&
            (scaled_w != input_w_ || scaled_h != input_h_)) {
            const int roi_x = std::clamp(
                static_cast<int>(static_cast<long long>(pad_left) * out.w /
                                 input_w_),
                0, out.w - 1);
            const int roi_y = std::clamp(
                static_cast<int>(static_cast<long long>(pad_top) * out.h /
                                 input_h_),
                0, out.h - 1);
            const int roi_w = std::clamp(
                static_cast<int>(
                    (static_cast<long long>(scaled_w) * out.w + input_w_ / 2) /
                    input_w_),
                1, out.w - roi_x);
            const int roi_h = std::clamp(
                static_cast<int>(
                    (static_cast<long long>(scaled_h) * out.h + input_h_ / 2) /
                    input_h_),
                1, out.h - roi_y);

            depth_w = roi_w;
            depth_h = roi_h;
            depth_out.resize(static_cast<size_t>(roi_w) * roi_h);
            for (int y = 0; y < roi_h; ++y) {
                const float *src_row = out_c0.row(roi_y + y);
                float *dst_row =
                    depth_out.data() + static_cast<size_t>(y) * roi_w;
                std::copy(src_row + roi_x, src_row + roi_x + roi_w, dst_row);
            }
        } else {
            depth_w = out.w;
            depth_h = out.h;
            depth_out.resize(static_cast<size_t>(depth_w) * depth_h);
            for (int y = 0; y < depth_h; ++y) {
                const float *src_row = out_c0.row(y);
                float *dst_row =
                    depth_out.data() + static_cast<size_t>(y) * depth_w;
                std::copy(src_row, src_row + depth_w, dst_row);
            }
        }
        return true;
    }

  private:
    int input_w_;
    int input_h_;
    bool want_gpu_ = true;
    ncnn::UnlockedPoolAllocator blob_pool_;
    ncnn::UnlockedPoolAllocator workspace_pool_;
    ncnn::Net net_;
    bool gpu_created_ = false;
    bool using_vulkan_ = false;
    std::string in_name_;
    std::string out_name_;
};

} // namespace

std::unique_ptr<IDepthEstimator> create_ncnn_depth_estimator(
    const std::string &param_path, int input_w, int input_h, bool use_gpu,
    std::string &error_out) {
    auto est =
        std::make_unique<NcnnVulkanDepthEstimator>(input_w, input_h, use_gpu);
    if (!est->init(param_path, error_out)) {
        return nullptr;
    }
    return est;
}

} // namespace stereo3d::detail
