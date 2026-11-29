# WebGPU browser tests

Pages that exercise the WebGPU backend in a real browser, and `run_browser_tests.py`, which runs
them in headless Chrome. The pages are built by the WebGPU preset (`examples/CMakeLists.txt` adds
this directory); the harness needs Python 3 and Chrome or Edge, nothing else.

```shell
source <emsdk>/emsdk_env.sh
cmake --preset wasm-webgpu && cmake --build --preset wasm-webgpu
python3 tests/webgpu/run_browser_tests.py --build build/wasm-webgpu
```

The harness serves `<build>/bin` with the COOP/COEP headers of `scripts/serve_webgpu.py` on a free
port, starts a fresh Chrome with its own temporary profile for every case and drives it over the
DevTools protocol on `--remote-debugging-pipe`. A case fails on a failed page verdict, on its time
budget, on an uncaught exception, and on any WebGPU validation error in the console, the log or
Chrome's own stderr. The exit status is non-zero if any case failed.

| Option                       | Effect                                                                   |
|------------------------------|--------------------------------------------------------------------------|
| `--list`                     | list the cases                                                           |
| `-k <pattern>`               | run the cases whose name contains or glob-matches the pattern            |
| `--out <dir>`                | keep each case's console log, full verdict, screenshots and downloads    |
| `--gpu`                      | use the machine's GPU instead of SwiftShader                             |
| `--headed`                   | open a visible browser window, useful for the desktop GPU path           |
| `--chrome <path>`            | Chrome or Edge to use (default: the first on PATH)                       |
| `--chrome-arg <switch>`      | extra Chrome switch, repeatable                                          |
| `--timeout-scale <factor>`   | multiply every case's time budget, for slow machines                     |
| `--include-slow`             | also run the full USV scene cases (requires the local asset pack)        |
| `--verbose`                  | print each case's console                                                |
| `--probe <page> [--wait s] [--eval js] [--poll js] [--screenshot png]` | load a page without a verdict and print what it logged |

Without `--gpu`, Chrome runs WebGPU, ANGLE and its Vulkan compositor on SwiftShader. With only the
WebGPU adapter on SwiftShader, headless Chrome on a machine without a GPU cannot create the shared
image behind a WebGPU canvas and destroys the device on the first `getCurrentTexture()`.

## Writing a test page

A page is a WebGPU page (`add_webgpu_page(NAME ... TEST)` in `CMakeLists.txt`) that publishes its
verdict once:

```js
window.__threeppTest = {done: true, passed: true, details: {...}}
```

`WebGPUTestPage.hpp` does that from C++ (`Report::check`, `Report::publish`) and has pixel helpers
for `readRGBPixels()` images, which are RGB with the top row first. Add the page to the loop in
`CMakeLists.txt` and a case to `CASES` in `run_browser_tests.py` (the `@case` decorator); a case
gets a `Session` with `goto`, `verdict`, `eval`, `wait_for`, `drag`, `key`, `screenshot` and
`add_init_script`.

| Case                          | Checks                                                                  |
|-------------------------------|-------------------------------------------------------------------------|
| `webgpu_test_smoke`           | device creation, the clear colour read back exactly, a basic-material quad within 1/255, `captureAsync` |
| `webgpu_test_materials`       | PBR lighting, DataTexture orientation, instance colours, a screen-space sprite's rectangle, FogExp2, an environment furnace, equirectangular sky orientation |
| `webgpu_test_resize`          | `setSize`, `setPixelRatio`, `setRenderScale`, viewport and scissor      |
| `webgpu_test_device_loss`     | `simulateDeviceLoss()` is reported, the renderer recovers and draws correctly |
| `webgpu_test_sensors`         | `SensorRayTracer`: nearest hit with distance, normal and instance id (InstancedMesh and procedural FFT ocean + producer wake too), misses, maxRange, four scans in flight, a removed object |
| `webgpu_test_calibration`     | radar and sonar sphere echoes from the GPU BVH within 0.5 dB of the analytic sphere with paired seeds |
| `webgpu_test_cache`           | objects replaced every frame leave the GPU caches and the sensor BVH set, as streamed terrain tiles must |
| `webgpu_test_shadows`         | four cascades, off-camera caster coverage and the cast/receive/global switches |
| `webgpu_test_temporal`        | temporal upscale, convergence, disocclusion, history resets and the disabled path |
| `webgpu_test_render_scale`    | deterministic controller steps and the 0.35–1.0 bounds |
| `webgpu_test_imgui`           | overlay pixels, font texture protocol and mouse capture |
| `webgpu_test_rain`            | rain-cell extinction, camera-following streaks and the no-rain identity path |
| `webgpu_test_ocean`           | three FFT cascades, physical water transmission, persistent producer wake/foam, GPU displacement and asynchronous `sampleHeight()` mirror |
| `webgpu_smoke_present`        | the canvas is presented (screenshot), a drag moves OrbitControls, a key reaches Canvas, Shift+F goes fullscreen and the renderer follows the new canvas size |
| `shell_no_webgpu`             | without `navigator.gpu` the shell says "WebGPU unavailable" and does not start the module |
| `renderer_error_overlay`      | an adapter failure inside `WebGPURenderer` appears in the shell's overlay |
| `shell_not_isolated`          | served without COOP/COEP, the shell points at `scripts/serve_webgpu.py` |
| `usv_radar_sonar_web_runs`    | (`--include-slow`) UI mouse capture, orbit, radar range key and 120 s with radar scans and sonar pings increasing |
| `usv_radar_sonar_web_shot`    | (`--include-slow`) fixed camera and capture time, populated sensor panels and four downloadable files |

To measure the hardware acceptance criteria, run:

```shell
python3 tests/webgpu/run_browser_tests.py --build build/wasm-webgpu --gpu --headed -k usv_radar_sonar_web_performance
```

The case rejects software adapters and measures 20 seconds after the sensors warm up. It reports
FPS, p95 frame time, completed sonar frames per second, antenna RPM and the radar backlog.
