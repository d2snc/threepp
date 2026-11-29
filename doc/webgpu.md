# WebGPU in the browser

`WebGPURenderer` is a browser backend: C++ compiled to WebAssembly with Emscripten, drawing through
WebGPU with the official [Emdawnwebgpu](https://emscripten.org/docs/porting/multimedia_and_graphics/WebGPU-support.html)
port. It implements the common `Renderer` interface and `SensorRayTracer`, so `MarineRadar` and
`ImagingSonar` trace their rays on the GPU in the browser as well.

## Building

The `wasm-webgpu` preset needs an activated emsdk (5.0.6 is the tested version):

```shell
source <emsdk>/emsdk_env.sh
cmake --preset wasm-webgpu
cmake --build --preset wasm-webgpu
```

The pages land in `build/wasm-webgpu/bin`. This configuration builds the WebGPU pages only: the
library links `-pthread`, `-sASYNCIFY` and `--use-port=emdawnwebgpu` into every executable, which
the WebGL examples have no use for. Those stay in the `wasm` preset.

| Page                     | What it shows                                                            |
|--------------------------|--------------------------------------------------------------------------|
| `webgpu_smoke`           | the material and object subset below, with OrbitControls                 |
| `usv_radar_sonar_web`    | the USV demo (needs the generated assets, see `examples/webgpu`)         |
| `webgpu_test_*`          | the browser tests (see [tests/webgpu](../tests/webgpu/README.md))        |

## Serving

```shell
python3 scripts/serve_webgpu.py build/wasm-webgpu/bin
```

then open `http://127.0.0.1:8000/webgpu_smoke.html`. Two browser rules decide how a page must be
served:

* WebGPU is only offered to secure contexts: `https://`, or `http://localhost` / `127.0.0.1`.
  To open a page from another machine, give the server a certificate:
  `--host 0.0.0.0 --cert cert.pem --key key.pem`.
* The pages use WebAssembly threads, which need `SharedArrayBuffer`, which browsers only enable on
  cross-origin-isolated pages. `serve_webgpu.py` sends `Cross-Origin-Opener-Policy: same-origin`,
  `Cross-Origin-Embedder-Policy: require-corp` and `Cross-Origin-Resource-Policy: same-origin`;
  another server must send them too. It also serves a precompressed `<file>.gz` in place of `<file>`.

Before the module starts, the page shell (`examples/webgpu/webgpu_shell.html`) checks for
`navigator.gpu`, cross-origin isolation, an adapter and the adapter limits the renderer needs, and
says which one is missing instead of failing later. Errors the renderer raises itself (no device,
limits) appear in the same overlay. Shift+F or the Fullscreen button switches to fullscreen.

## USV demo

Open `/usv_radar_sonar_web.html` on the same local server. Drag to orbit the vessel and scroll to
zoom. The ImGui panel controls throttle, steering, autopilot, the PPI, sonar multipath, rain and
render resolution. Keyboard shortcuts remain available (W/S throttle, A/D steering, P autopilot,
N north-up, L labels, M multipath, 1–4 radar range).

The USV target validates the local assets against `examples/webgpu/usv_assets.json` before linking.
If files are missing, the build prints the generator commands. The asset bundle contains the
Ålesund survey data, GLBs and boat specifications with their hydrostatics. The local server sends
the 28.6 MiB gzip bundle when the browser accepts it. Source-only rebuilds reuse the existing
bundle. The terrain and the packaged assets are local build outputs.

The URL accepts `rain=1`, `array=1`, `start=<metres along route>`, and `renderScale=<0.35–1.0>`.
Use `eye=x,y,z` and `target=x,y,z` for a specified view in world coordinates. For example:

```text
/usv_radar_sonar_web.html?shot=12&eye=430,18,635&target=430,0,690
```

`shot` advances simulation time at 30 steps per second to the requested time. The page then offers
four download links for the scene image, radar PPI, sonar fan and JSON with the vessel and camera
poses and sensor counts. Browser automation can await `window.__threeppUsvShot.state === 'ready'`
and fetch the Blob URLs listed in `window.__threeppUsvShot.files`.

Add `audit=1` to export `usv_audit.bin` with the measured echoes, sensor poses, target positions and
height grids. To score that capture with the Python demo's ground-truth checks:

```shell
python3 scripts/usv_web_truth.py usv_audit.bin --out usv_spatial_truth.json
```

To download the same audit automatically in Chrome headless:

```shell
python3 tests/webgpu/run_browser_tests.py --build build/wasm-webgpu \
  -k usv_radar_sonar_web_shot --usv-shot-seconds 12 --out build/usv-audit
python3 scripts/usv_web_truth.py build/usv-audit/usv_radar_sonar_web_shot/usv_audit.bin \
  --out build/usv-audit/usv_spatial_truth.json
```

## Browsers

Chrome and Edge on the desktop. On Linux, Chrome needs `--enable-unsafe-webgpu
--enable-features=Vulkan`. The renderer requires an adapter with
`maxStorageBufferBindingSize` of at least 192 MiB (the sensor tracer binds its whole BVH as one
storage buffer); every other limit is the WebGPU default.

## Rendering

The scene is shaded forward into an RGBA16Float target plus Depth32Float at the internal resolution,
`outputSize() * pixelRatio * renderScale`. A present pass then applies `toneMappingExposure` and
`toneMapping` (None, Linear, Reinhard, Cineon, ACESFilmic, Neutral, AgX, with the three.js formulas)
and the `outputColorSpace` encode, into the canvas format the browser prefers. The clear colour is
not tone-mapped, as with the GL backend. In the browser the canvas backing store is the GLFW window
size in CSS pixels; `setPixelRatio` scales the internal resolution, not the canvas.

| Supported                                                         | Notes                                                                 |
|-------------------------------------------------------------------|-----------------------------------------------------------------------|
| `MeshStandardMaterial`, `MeshPhysicalMaterial`                    | three.js GGX / Smith-GGX correlated / Schlick / Lambert, multiscatter IBL; color, opacity, transparent, alphaTest, side, vertexColors, map, roughnessMap (G), metalnessMap (B), normalMap + normalScale (tangents, else derivatives), emissive + emissiveMap + emissiveIntensity, aoMap (uv2 or uv), envMapIntensity, flatShading, texture offset/repeat/rotation. Physical volume transmission uses the copied opaque colour/depth, IOR/Fresnel and Beer–Lambert attenuation; clearcoat, sheen and iridescence are not drawn yet. |
| `MeshBasicMaterial`                                               | color, map, vertexColors, opacity, aoMap                              |
| other material types                                              | drawn as `MeshStandardMaterial`, with a one-time console warning      |
| `Mesh`, `InstancedMesh`                                           | indexed or not, geometry groups and drawRange, instance matrices and colours, frustum culling, layers, renderOrder |
| `Sprite`, `TextSprite`                                            | world space (rotation, sizeAttenuation, center) and `screenSpace` (anchored in output pixels, drawn after the scene without depth) |
| `DirectionalLight` (4), `AmbientLight`, `HemisphereLight` (1)     | `useLegacyLights` scales them by π as GLRenderer does                  |
| `scene.environment`                                               | equirectangular texture, prefiltered on the GPU once per texture version (GGX mip chain, SH irradiance, split-sum table) |
| `scene.background`                                                | `Color`, or an equirectangular texture with `backgroundBlurriness`, `backgroundIntensity` and `backgroundRotation` |
| `Fog`, `FogExp2`                                                  | three.js formulas, on meshes and world sprites                        |
| `DisplacedMesh`, `Ocean`                                         | three Phillips/JONSWAP cascades, Stockham IFFT, bicubic displacement, hull exclusion, a wave-climate map, persistent producer wake/foam and a four-slot asynchronous height/displacement mirror for `sampleHeight()` |
| cascaded shadows, TAA/upscaling, rain and ImGui                   | four sun cascades; dynamic scale 0.35–1.0; temporal resolve and sharpening; rain medium/streaks; overlay callback for Dear ImGui |
| `readRGBPixels`, `writeFramebuffer`, `captureAsync`               | the tone-mapped output; `readRGBPixels` blocks through ASYNCIFY, `captureAsync` delivers on a later frame |

Not drawn yet: render targets, lines, points, skinned meshes, cube-map environments and per-material
`envMap` (the scene environment is used), clipping planes and the Vulkan ocean's shore
refraction/foam extensions. Radar and sonar compare their BVH hit with a procedural intersection
of the same packed FFT and producer-wake height fields. GPU min/max pyramids bound each search
interval, and bisection refines the first detected crossing. The USV supplies coastal shoaling and
depth-limited wave gains baked from the terrain height grid. The renderer and sensors share that
wave-climate map with the C++ height sampler. WebGPU uses a spatial wave equation for producer
ripples. Their dispersion is not yet matched against the Vulkan spectral solver.

## Device loss

A lost device is reported through `statusMessage()` and `deviceLost()`, and the renderer creates a
new device on the next `render()`, rebuilding its caches as they are used. A device lost again
right after being re-created is not retried. Pages expose `Module.threeppWebGPU.simulateDeviceLoss()`
for testing. If a browser cannot present WebGPU canvases at all, `?offscreen=1` renders without
presenting; readback and capture still work.

## Tests

```shell
python3 tests/webgpu/run_browser_tests.py --build build/wasm-webgpu
```

runs the browser tests in headless Chrome on SwiftShader, the software adapter, so no GPU is needed.
See [tests/webgpu/README.md](../tests/webgpu/README.md).

On Linux with both Intel and NVIDIA adapters, select the NVIDIA Vulkan driver and run Chrome
through X11 for the hardware benchmark:

```shell
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json \
  python3 tests/webgpu/run_browser_tests.py --build build/wasm-webgpu --gpu --headed \
  --chrome-arg=--ozone-platform=x11 --chrome-arg=--use-angle=vulkan \
  -k usv_radar_sonar_web_performance
```

The benchmark reports the frame-time distribution, sonar rate, antenna RPM, radar backlog
and p95 timings for terrain updates, render submission, radar, the PPI and both sonar stages.
