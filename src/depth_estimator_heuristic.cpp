#include "depth_estimator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <string_view>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace stereo3d::detail {

namespace {
namespace fs = std::filesystem;

bool has_matching_bin(const fs::path &param_path) {
    if (param_path.extension() != ".param") {
        return false;
    }
    fs::path bin_path = param_path;
    bin_path.replace_extension(".bin");
    std::error_code ec;
    return fs::is_regular_file(param_path, ec) &&
           fs::is_regular_file(bin_path, ec);
}

std::string search_dir_for_param(const fs::path &dir) {
    std::error_code ec;
    if (dir.empty() || !fs::exists(dir, ec)) {
        return {};
    }
    if (fs::is_regular_file(dir, ec) && has_matching_bin(dir)) {
        return dir.string();
    }
    if (!fs::is_directory(dir, ec)) {
        return {};
    }

    static const char *kPreferred[] = {
        "dpt_v2_280x168.param",
        "dpt256.param",
        "dptv2_s.param",
    };
    for (const char *name : kPreferred) {
        const fs::path cand = dir / name;
        if (has_matching_bin(cand)) {
            return cand.string();
        }
    }

    for (const auto &entry : fs::directory_iterator(dir, ec)) {
        if (has_matching_bin(entry.path())) {
            return entry.path().string();
        }
    }
    return {};
}
} // namespace

bool HeuristicDepthEstimator::estimate(const uint8_t *rgb, int width,
                                       int height,
                                       std::vector<float> &depth_out,
                                       int &depth_w, int &depth_h) {
    if (rgb == nullptr || width <= 0 || height <= 0) {
        return false;
    }

    depth_w = kGridW;
    depth_h = kGridH;
    const size_t n = static_cast<size_t>(kGridW) * kGridH;
    std::vector<float> luma(n, 0.0f);
    depth_out.resize(n);

    for (int gy = 0; gy < kGridH; ++gy) {
        const int sy = (gy * (height - 1)) / std::max(1, kGridH - 1);
        for (int gx = 0; gx < kGridW; ++gx) {
            const int sx = (gx * (width - 1)) / std::max(1, kGridW - 1);
            const uint8_t *p = rgb + (static_cast<size_t>(sy) * width + sx) * 3;
            luma[static_cast<size_t>(gy) * kGridW + gx] =
                (0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2]) / 255.0f;
        }
    }

    const bool have_prev = (prev_luma_.size() == n);
    float abs_frame_diff = 0.0f;
    if (have_prev) {
        for (size_t i = 0; i < n; ++i) {
            abs_frame_diff += std::fabs(luma[i] - prev_luma_[i]);
        }
        abs_frame_diff /= static_cast<float>(n);
    }
    const bool scene_cut = !have_prev || abs_frame_diff > 0.16f;

    for (int gy = 0; gy < kGridH; ++gy) {
        const float y_norm =
            static_cast<float>(gy) / static_cast<float>(kGridH - 1);
        const float perspective = 0.15f + 0.65f * y_norm;

        for (int gx = 0; gx < kGridW; ++gx) {
            const int idx = gy * kGridW + gx;
            const float c = luma[static_cast<size_t>(idx)];
            const float cx0 = luma[static_cast<size_t>(
                gy * kGridW + std::max(0, gx - 1))];
            const float cx1 = luma[static_cast<size_t>(
                gy * kGridW + std::min(kGridW - 1, gx + 1))];
            const float cy0 = luma[static_cast<size_t>(
                std::max(0, gy - 1) * kGridW + gx)];
            const float cy1 = luma[static_cast<size_t>(
                std::min(kGridH - 1, gy + 1) * kGridW + gx)];
            const float edge = std::min(
                1.0f, 1.5f * (std::fabs(cx1 - cx0) + std::fabs(cy1 - cy0)));

            float motion_cue = 0.0f;
            if (!scene_cut) {
                float best_err = 1e9f;
                int best_dx = 0;
                for (int dx = -3; dx <= 3; ++dx) {
                    const int sx = std::clamp(gx + dx, 0, kGridW - 1);
                    const float err = std::fabs(
                        c - prev_luma_[static_cast<size_t>(gy * kGridW + sx)]);
                    if (err < best_err) {
                        best_err = err;
                        best_dx = std::abs(dx);
                    }
                }
                motion_cue = static_cast<float>(best_dx) / 3.0f;
            }

            const float raw =
                0.55f * perspective + 0.25f * edge + 0.20f * motion_cue;
            depth_out[static_cast<size_t>(idx)] = std::clamp(raw, 0.0f, 1.0f);
        }
    }

    prev_luma_ = std::move(luma);
    if (scene_cut || prev_depth_.size() != n) {
        prev_depth_ = depth_out;
    } else {
        for (size_t i = 0; i < n; ++i) {
            prev_depth_[i] += 0.35f * (depth_out[i] - prev_depth_[i]);
            depth_out[i] = prev_depth_[i];
        }
    }
    return true;
}

std::string find_depth_model_param(const std::string &configured_dir) {
    std::vector<fs::path> candidates;
    if (!configured_dir.empty()) {
        candidates.emplace_back(configured_dir);
    }
    if (const char *env_dir = std::getenv("STEREO3D_DEPTH_MODEL_DIR");
        env_dir != nullptr && env_dir[0] != '\0') {
        candidates.emplace_back(env_dir);
    }
    if (const char *xdg_data = std::getenv("XDG_DATA_HOME");
        xdg_data != nullptr && xdg_data[0] != '\0') {
        candidates.emplace_back(fs::path(xdg_data) / "stereo3d-depth/models");
    }
    if (const char *home = std::getenv("HOME");
        home != nullptr && home[0] != '\0') {
        candidates.emplace_back(fs::path(home) /
                                ".local/share/stereo3d-depth/models");
    }
    candidates.emplace_back("/usr/local/share/stereo3d-depth/models");
    candidates.emplace_back("/usr/share/stereo3d-depth/models");
    candidates.emplace_back("/usr/share/vibepollo/models");
    candidates.emplace_back("/var/lib/vibepollo/models");
#ifdef _WIN32
    {
        std::wstring exe_buf(1024, L'\0');
        DWORD len = 0;
        while (true) {
            len = GetModuleFileNameW(
                nullptr, exe_buf.data(), static_cast<DWORD>(exe_buf.size()));
            if (len == 0 || len < exe_buf.size()) {
                break;
            }
            if (exe_buf.size() >= 32768) {
                len = 0;
                break;
            }
            exe_buf.resize(exe_buf.size() * 2, L'\0');
        }
        if (len > 0) {
            const fs::path exe_dir =
                fs::path(std::wstring_view(exe_buf.data(), len)).parent_path();
            if (!exe_dir.empty()) {
                candidates.emplace_back(exe_dir / "assets" / "models" /
                                        "stereo3d");
                candidates.emplace_back(exe_dir / "assets" / "models");
                candidates.emplace_back(exe_dir / "models");
            }
        }
    }
    if (const char *local_app = std::getenv("LOCALAPPDATA");
        local_app != nullptr && local_app[0] != '\0') {
        candidates.emplace_back(fs::path(local_app) / "Vibepollo/models");
        candidates.emplace_back(fs::path(local_app) / "stereo3d-depth/models");
    }
    if (const char *prog_data = std::getenv("PROGRAMDATA");
        prog_data != nullptr && prog_data[0] != '\0') {
        candidates.emplace_back(fs::path(prog_data) / "Vibepollo/models");
    }
    candidates.emplace_back("assets/models/stereo3d");
    candidates.emplace_back("assets/models");
#endif
    candidates.emplace_back("models");
    candidates.emplace_back("../models");

    for (const auto &dir : candidates) {
        std::string found = search_dir_for_param(dir);
        if (!found.empty()) {
            return found;
        }
    }
    return {};
}

std::unique_ptr<IDepthEstimator>
create_best_depth_estimator(const std::string &model_dir, int input_max_dim,
                            bool use_gpu, std::string &status_out) {
    const std::string param_path = find_depth_model_param(model_dir);
#ifdef STEREO3D_HAVE_NCNN
    if (!param_path.empty()) {
        const int dim = std::clamp(input_max_dim, 64, 518);
        std::string err;
        auto est = create_ncnn_depth_estimator(param_path, dim, dim, use_gpu, err);
        if (est) {
            status_out = std::string(est->backend_name()) + " (" + param_path +
                         ")";
            return est;
        }
        status_out = "ncnn init failed (" + err + "); using heuristic-cpu";
    } else {
        status_out = "no ncnn .param/.bin model found; using heuristic-cpu";
    }
#else
    (void)input_max_dim;
    (void)use_gpu;
    status_out = param_path.empty()
                     ? "ncnn disabled and no model found; using heuristic-cpu"
                     : "ncnn backend disabled at compile time; using heuristic-cpu";
#endif
    return std::make_unique<HeuristicDepthEstimator>();
}

} // namespace stereo3d::detail
