# libstereo3d-depth

Standalone C++17 library for real-time host-side stereoscopic 3D depth generation, temporal stabilization, static-HUD flattening, and resolution-decoupled `[RGB | Depth]` / `[Left | Right]` composition.

Designed to integrate cleanly into Sunshine / Vibepollo hosts (via CMake `add_subdirectory` or `find_package`) alongside clients such as **Artemis-N3DS**, XR headsets, and 3D displays. See [STEREO3D_PROTOCOL.md](STEREO3D_PROTOCOL.md) for the HTTP/RTSP negotiation specification (`Stereo3DVersion 1`).

## Features

- **Async AI Depth Inference (`ncnn` Vulkan + CPU fallback)**:
  - Loads quantized/FP16 `.param` + `.bin` depth models (e.g. DPT / MiDaS v2 converted for `ncnn`).
  - Uses aspect-preserving reflected border padding (`BORDER_REFLECT`) for fixed square models so letterbox margins do not corrupt depth predictions.
  - Skips redundant inference passes on static/unchanged frames via sparse RGB difference detection while keeping temporal smoothing and HUD decay active.
  - Paced worker thread (`depth_fps`) decoupled from the 60+ FPS video encoder loop so encoding never blocks on AI inference.
- **Edge & Temporal Stabilization**:
  - Frame-rate-independent exponential smoothing with automatic scene-cut resets and 2nd–98th percentile normalization.
  - $3 \times 3$ luma-guided filtering on both GPU shaders (`rgb2yuv_rgbd.comp`, `ConvertY_Stereo.frag`) and CPU fallback (`compose_stereo_bgra()`).
- **Automatic Static-HUD Flattening (`StaticHudDetector`)**:
  - Tracks spatial-temporal motion vs. low pixel variance to detect HUD overlays and smoothly pulls them onto the zero-parallax convergence plane.
- **Resolution Decoupling (`compute_render_resolution()`)**:
  - Lets small stereoscopic endpoints (like `800×240` on New 3DS) drive supersampled 2D virtual displays (e.g. `800×480` at `render_scale=2` or `1200×720` at `render_scale=3`) in `rgbd_half`, `rgbd_full`, `sbs_full`, and `native_half` modes.

## Building & Testing

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure -V
```

CMake options:
- `STEREO3D_DEPTH_BUILD_TESTS` (default `ON`): build `stereo3d_depth_tests`.
- `STEREO3D_DEPTH_ENABLE_NCNN` (default `ON`): enable `ncnn` Vulkan depth estimation; falls back to `HeuristicDepthEstimator` if `ncnn` is not found.

## Depth Model Discovery & Attribution

If `EngineConfig::model_dir` is not explicitly set, `libstereo3d-depth` searches in order for `.param` + `.bin` pairs (`dpt_v2_280x168.param`, `dpt256.param`, `dptv2_s.param`, or the first matching model):

1. `$STEREO3D_DEPTH_MODEL_DIR`
2. `$XDG_DATA_HOME/stereo3d-depth/models` or `~/.local/share/stereo3d-depth/models`
3. `/usr/local/share/stereo3d-depth/models`
4. `/usr/share/stereo3d-depth/models`
5. `/usr/share/vibepollo/models` and `/var/lib/vibepollo/models`
6. `models/` and `../models/` relative to the working directory

No model weights are bundled in this repository; users supplying third-party DPT / MiDaS weights must respect the upstream model licenses.

## License

MIT — see [LICENSE](LICENSE).
