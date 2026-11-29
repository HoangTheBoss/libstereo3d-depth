# Stereo 3D Host Streaming Protocol Extension (`Stereo3DVersion 1`)

This document specifies the backwards-compatible Sunshine / Apollo / Vibepollo / Artemis HTTP+RTSP negotiation extension for host-side stereoscopic streaming (`RGB+D`, AI `SBS`, and aspect-corrected native passthrough).

Unmodified hosts ignore the additional query parameters; unmodified clients ignore the additional `/serverinfo` XML tags.

---

## 1. Host Capability Discovery (`/serverinfo`)

Hosts supporting host-side stereo packing advertise two optional XML tags under `<root>` in `/serverinfo` responses:

```xml
<Stereo3DVersion>1</Stereo3DVersion>
<Stereo3DModes>rgbd_half,rgbd_full,sbs_half,sbs_full,native_half</Stereo3DModes>
```

| Tag | Type | Description |
|---|---|---|
| `Stereo3DVersion` | Integer (`>= 1`) | Protocol version supported by the host |
| `Stereo3DModes` | Comma-separated list | Supported packed stereo / passthrough modes |

---

## 2. Session Request (`/launch` and `/resume`)

Clients (or users overriding per-client / host defaults) may pass optional query parameters on `/launch` and `/resume`:

| Query Parameter | Values | Default | Description |
|---|---|---|---|
| `stereo3d` | `off`, `rgbd_half`, `rgbd_full`, `sbs_half`, `sbs_full`, `native_half` | host config (`off`) | Requested host stereo / passthrough mode |
| `stereo3dDepthFps` | integer `0..120` (`0` = uncapped) | `30` | Target AI depth inference pacing rate (Hz) |
| `stereo3dHudFlatten` | `0` or `1` | `1` | Enable automatic temporal static-HUD detection & flattening |
| `stereo3dHudStrength` | integer `0..100` | `85` | Strength of static-HUD zero-parallax flattening (%) |
| `stereo3dRenderScale` | integer `1..3` | `2` (`rgbd_half`, `native_half`), `1` (others) | Host virtual display supersampling multiplier |
| `stereo3dSeparation` | float `0.005..0.080` | `0.035` | Maximum horizontal parallax for host-side `sbs_*` DIBR |
| `stereo3dConvergence` | float `0.0..1.0` | `0.50` | Zero-parallax depth plane (`0.0` = far, `1.0` = near) |
| `stereo3dOutput` | `off`, `sbs`, `rgbd`, `tab` | derived from `stereo3d` | Explicit output format hint for external shader hooks (e.g., ReShade SuperDepth3D) |

Hosts advertising live runtime control also emit `<Stereo3DControl>1</Stereo3DControl>` alongside `/serverinfo`.

---

## 3. Packed Video Frame Semantics

Let encoded video stream dimensions be `W × H` (e.g., `800×240` for Nintendo 3DS or `3840×1080` / `1920×1080` for SBS displays):

### `rgbd_half` and `rgbd_full` (`[RGB | Depth]`)
- **Left half (`x in [0, W/2)`)**: Full-color scene pixels (supersampled when host render resolution > `W/2 × H`), encoded with standard Y + CbCr planes.
- **Right half (`x in [W/2, W)`)**: Linear-perceptual grayscale depth map encoded in luma (`Y`), where `1.0` (white) = nearest foreground and `0.0` (black) = farthest background. Chroma is neutral (`U = V = 128`, `0.5`).
- Static UI/HUD regions (when `stereo3dHudFlatten=1`) are blended toward the convergence / zero-parallax plane so overlays render flat and readable on stereoscopic displays.

### `sbs_half` and `sbs_full` (`[Left Eye | Right Eye]`)
- **Left half (`x in [0, W/2)`)**: DIBR-warped left-eye view.
- **Right half (`x in [W/2, W)`)**: DIBR-warped right-eye view.
- `sbs_half` treats each `W/2 × H` half as anamorphic `2×` horizontally compressed (standard half-SBS for 3D TVs / XR glasses).
- `sbs_full` treats each `W/2 × H` half as square-pixel (`1:1`) per eye (e.g., `400×240` per eye on Nintendo 3DS or `1920×1080` per eye on dual-1080p headsets).
- Static UI/HUD regions clamp horizontal shift to `0` so overlays remain unwarped.

### `native_half` (Native Half-Width Game/Shader Passthrough)
- **No host AI depth inference or DIBR warping** runs on the host.
- The host creates a single-eye-aspect virtual display (`(W / 2 * render_scale) × (H * render_scale)`, e.g. `800×480` for an `800×240` stream at `render_scale=2`) and stretches the entire frame horizontally (`2×` relative to per-eye aspect) to fill `W × H`.
- Intended for in-game/ReShade shaders that already pack `[RGB | Depth]` (e.g., ReShade SuperDepth3D `2D+Depth`) or half-width SBS inside a `5:3` / `16:9` window.

### Native Full-Width Passthrough (`stereo3d=off` + `scaleFactor`)
- For un-squished double-width SBS sources (e.g., Minecraft SBS mods set to **SBS Full**), clients pass `stereo3d=off&scaleFactor=200` on a `W × H` (`800×240`) stream so the virtual display renders at `2W × 2H` (`1600×480`, two full `800×480` eyes side-by-side) and downscales cleanly 2:1 to `W × H`.

---

## 4. Virtual Display Resolution Decoupling

When `stereo3d != off` and no explicit per-launch resolution override was already requested, hosts with virtual display support configure the capture/render display independently from the encoded `W × H` video stream:

| Mode | Stream Size (`W × H`) | Host Render Resolution |
|---|---|---|
| `rgbd_half` | e.g. `800×240` | `(W / 2 * render_scale) × (H * render_scale)` (e.g. `800×480` at scale `2`) |
| `rgbd_full` | e.g. `800×240` / `3840×1080` | `(W / 2 * render_scale) × (H * render_scale)` (`1920×1080` at scale `1`) |
| `sbs_full` | e.g. `800×240` / `3840×1080` | `(W / 2 * render_scale) × (H * render_scale)` (`800×480` at scale `2`, `1920×1080` at scale `1`) |
| `sbs_half` | e.g. `1920×1080` | `W × H` (e.g. `1920×1080`) |
| `native_half` | e.g. `800×240` | `(W / 2 * render_scale) × (H * render_scale)` (e.g. `800×480` at scale `2`) |

---

## 5. Live Control Endpoints (Paired HTTPS & Web UI)

When `<Stereo3DControl>1</Stereo3DControl>` is advertised, paired clients (`PERM::_allow_view`) and the Web UI can inspect and update stereo parameters mid-stream:

- **Paired HTTPS (`/stereo3d/v1/state`, `GET` / `POST` JSON)** and **Web UI (`/api/stereo3d/state`, `GET` / `POST` JSON)**
- **Paired HTTPS query endpoint (`GET /stereo3d/v1/set?...`)** accepting optional parameters:
  - `enabled` (`0`/`1`), `mode` (`off`, `rgbd_half`, `rgbd_full`, `sbs_half`, `sbs_full`, `native_half`), `output` (`off`, `sbs`, `rgbd`, `tab`)
  - `separation` (`0.005..0.080`), `convergence` (`0.0..1.0`)
  - `hud_flatten` (`0`/`1`), `hud_strength` (`0.0..1.0`)
  - `depth_invert` / `invert` (`0`/`1`), `depth_debug` / `debug` (`0`/`1`), `eye_swap` / `swap` (`0`/`1`)
  - `depth_fps` (`0..120`)

Updates take effect immediately in the active encoder (`vulkan_encode`, EGL/OpenGL, software) and broadcast synchronously to all connected external hooks.

---

## 6. Localhost External Shader Bridge (`127.0.0.1:47995` NDJSON)

Vibepollo runs a loopback-only newline-delimited JSON TCP server on `127.0.0.1:${SUNSHINE_STEREO3D_BRIDGE_PORT:-47995}` (configurable via `stereo_depth_bridge_port`) and sets process launch environment variables `SUNSHINE_STEREO3D_MODE`, `SUNSHINE_STEREO3D_OUTPUT`, `SUNSHINE_STEREO3D_SEPARATION`, `SUNSHINE_STEREO3D_CONVERGENCE`, `SUNSHINE_STEREO3D_HUD_FLATTEN`, and `SUNSHINE_STEREO3D_BRIDGE_PORT`.

- **Client → Host**: `{"type":"hello","name":"reshade","app":"game.exe","shader":"SuperDepth3D.fx","pid":1234}` and optional `{"type":"set", ...}` patches.
- **Host → Client**: `{"type":"state","generation":1,"stream_active":true,"enabled":true,"mode":5,"output":"sbs","separation":0.035,"convergence":0.5,"hud_flatten":true,"hud_strength":0.85,"depth_invert":false,"depth_debug":false,"eye_swap":false,...}` broadcast whenever a session starts, ends, or parameters change.

