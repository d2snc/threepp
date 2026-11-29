#!/usr/bin/env python3
"""Headless-Chrome test harness for threepp's WebGPU pages.

The harness serves <build>/bin with the isolation headers pthreads need (the
handler from scripts/serve_webgpu.py, on an ephemeral port, in a thread), starts
a fresh Chrome per test case and drives it over the DevTools protocol on
--remote-debugging-pipe. Python 3 standard library only.

A test page reports its verdict by setting

    window.__threeppTest = {done: true, passed: <bool>, details: <anything>}

(tests/webgpu/WebGPUTestPage.hpp does that from C++). Every case also fails on
an uncaught exception and on any console or log line that reports a WebGPU
validation error, so a page cannot pass while the device is rejecting its work.

Usage:
    python3 tests/webgpu/run_browser_tests.py --build build/ci-wasm-webgpu
    python3 tests/webgpu/run_browser_tests.py --build build/ci-wasm-webgpu --list
    python3 tests/webgpu/run_browser_tests.py --build build/ci-wasm-webgpu -k smoke --out /tmp/webgpu
    python3 tests/webgpu/run_browser_tests.py --build build/ci-wasm-webgpu --gpu
    python3 tests/webgpu/run_browser_tests.py --build build/ci-wasm-webgpu \\
        --probe usv_radar_sonar_web.html --wait 60 --eval "document.title"

By default Chrome runs on SwiftShader, the software WebGPU adapter, so the
tests need no GPU. --gpu drops the SwiftShader switches and uses whatever
adapter Chrome picks on this machine.
"""

from __future__ import annotations

import argparse
import base64
import fnmatch
import functools
import http.server
import json
import math
import os
import pathlib
import re
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zlib

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
import serve_webgpu  # noqa: E402

DEFAULT_CHROME = ["google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge"]
# SwiftShader for WebGPU AND for the compositor. With only the WebGPU adapter on
# SwiftShader, headless Chrome on a GPU-less Linux box cannot create the shared
# image behind a WebGPU canvas ("Could not find SharedImageBackingFactory ...
# WebgpuSwapChainTexture") and destroys the device on the first
# getCurrentTexture(). Running ANGLE and Vulkan on SwiftShader as well gives the
# compositor a backing it can import, and the canvas presents normally.
SWIFTSHADER_ARGS = ["--use-webgpu-adapter=swiftshader", "--enable-unsafe-swiftshader",
                    "--use-angle=swiftshader", "--use-vulkan=swiftshader"]
WINDOW = (1280, 800)

# Lines that mean the device rejected work. Our renderer prefixes its own
# uncaptured-error and pipeline-scope reports with "WebGPU validation error";
# Chrome's own wording covers errors raised before the C++ callback exists.
VALIDATION_PATTERNS = [
    re.compile(r"WebGPU validation error", re.I),
    re.compile(r"GPUValidationError", re.I),
    re.compile(r"\[Invalid \w+", re.I),
    re.compile(r"WGSL.*error|error while parsing WGSL", re.I),
]
# Chrome also logs every uncaptured device error on its own stderr, whether or
# not the page installed a handler: gpu_device.cc ... GPUDevice: "<message>".
STDERR_VALIDATION = re.compile(r"gpu_device\.cc.*GPUDevice: (.*)")


# --------------------------------------------------------------------------
# Static server
# --------------------------------------------------------------------------

class QuietWebGpuHandler(serve_webgpu.WebGpuHandler):
    """The development server's handler, minus its per-request log lines."""

    def log_message(self, *args, **kwargs):
        pass


class PlainHandler(http.server.SimpleHTTPRequestHandler):
    """Serves files without COOP/COEP, to check the shell's isolation message."""

    extensions_map = serve_webgpu.WebGpuHandler.extensions_map

    def log_message(self, *args, **kwargs):
        pass


class Server:
    def __init__(self, root: pathlib.Path, isolated: bool = True):
        base = QuietWebGpuHandler if isolated else PlainHandler
        handler = functools.partial(base, directory=os.fspath(root))
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


# --------------------------------------------------------------------------
# PNG decoding (screenshots), stdlib only
# --------------------------------------------------------------------------

class Image:
    def __init__(self, width: int, height: int, rgba: bytearray):
        self.width, self.height, self.rgba = width, height, rgba

    def pixel(self, x: int, y: int) -> tuple[int, int, int]:
        x = min(max(int(x), 0), self.width - 1)
        y = min(max(int(y), 0), self.height - 1)
        i = (y * self.width + x) * 4
        return self.rgba[i], self.rgba[i + 1], self.rgba[i + 2]

    def region_stats(self, x0, y0, x1, y1):
        """Mean colour and number of distinct colours (quantised) in a rectangle."""
        total = [0, 0, 0]
        count = 0
        distinct = set()
        for y in range(int(y0), int(y1)):
            for x in range(int(x0), int(x1)):
                r, g, b = self.pixel(x, y)
                total[0] += r
                total[1] += g
                total[2] += b
                distinct.add((r >> 3, g >> 3, b >> 3))
                count += 1
        count = max(count, 1)
        return [t / count for t in total], len(distinct)


def decode_png(data: bytes) -> Image:
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos = 8
    width = height = None
    color_type = bit_depth = None
    idat = bytearray()
    while pos < len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        chunk = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            width, height, bit_depth, color_type, _, _, interlace = struct.unpack(">IIBBBBB", chunk)
            if bit_depth != 8 or interlace != 0 or color_type not in (2, 6):
                raise ValueError(f"unsupported PNG (depth {bit_depth}, type {color_type}, interlace {interlace})")
        elif kind == b"IDAT":
            idat += chunk
        elif kind == b"IEND":
            break
    channels = 4 if color_type == 6 else 3
    raw = zlib.decompress(bytes(idat))
    stride = width * channels
    out = bytearray(width * height * 4)
    previous = bytearray(stride)
    offset = 0
    for y in range(height):
        kind = raw[offset]
        line = bytearray(raw[offset + 1:offset + 1 + stride])
        offset += 1 + stride
        for i in range(stride):
            left = line[i - channels] if i >= channels else 0
            up = previous[i]
            upper_left = previous[i - channels] if i >= channels else 0
            if kind == 1:
                line[i] = (line[i] + left) & 0xFF
            elif kind == 2:
                line[i] = (line[i] + up) & 0xFF
            elif kind == 3:
                line[i] = (line[i] + ((left + up) >> 1)) & 0xFF
            elif kind == 4:
                p = left + up - upper_left
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - upper_left)
                predictor = left if pa <= pb and pa <= pc else (up if pb <= pc else upper_left)
                line[i] = (line[i] + predictor) & 0xFF
        for x in range(width):
            src = x * channels
            dst = (y * width + x) * 4
            out[dst:dst + 3] = line[src:src + 3]
            out[dst + 3] = line[src + 3] if channels == 4 else 255
        previous = line
    return Image(width, height, out)


# --------------------------------------------------------------------------
# Chrome over --remote-debugging-pipe
# --------------------------------------------------------------------------

def find_chrome(explicit: str | None) -> str:
    if explicit:
        return explicit
    for name in DEFAULT_CHROME:
        path = shutil.which(name)
        if path:
            return path
    raise SystemExit("Chrome not found: pass --chrome <path>")


class CdpError(RuntimeError):
    pass


class Browser:
    """One Chrome process, one tab, driven over the DevTools pipe."""

    def __init__(self, chrome: str, gpu: bool, extra_args: list[str], verbose: bool = False,
                 features: str = "Vulkan", headed: bool = False):
        self.profile = tempfile.mkdtemp(prefix="threepp-webgpu-chrome-")
        self.stderr_path = pathlib.Path(self.profile) / "chrome-stderr.txt"
        args = [chrome, "--no-sandbox", "--no-first-run", "--no-default-browser-check",
                "--enable-unsafe-webgpu", "--disable-background-timer-throttling",
                "--disable-renderer-backgrounding", "--disable-backgrounding-occluded-windows",
                f"--window-size={WINDOW[0]},{WINDOW[1]}", f"--user-data-dir={self.profile}",
                "--remote-debugging-pipe"]
        if not headed:
            args.append("--headless=new")
        if features:
            args.append(f"--enable-features={features}")
        if not gpu:
            args += SWIFTSHADER_ARGS
        args += extra_args
        args.append("about:blank")
        r_parent, w_child = os.pipe()  # Chrome writes replies to its fd 4
        r_child, w_parent = os.pipe()  # Chrome reads commands from its fd 3
        self._stderr = open(self.stderr_path, "wb")

        def preexec():
            os.dup2(r_child, 3)
            os.dup2(w_child, 4)

        self.proc = subprocess.Popen(args, preexec_fn=preexec, close_fds=False,
                                     stdout=subprocess.DEVNULL, stderr=self._stderr)
        os.close(r_child)
        os.close(w_child)
        self.reader = os.fdopen(r_parent, "rb", buffering=0)
        self.writer = os.fdopen(w_parent, "wb", buffering=0)
        self.verbose = verbose
        self.msg_id = 0
        self.buffer = b""
        self.events: list[tuple[float, dict]] = []
        self.session = None
        self.t0 = time.time()
        target = self.call("Target.createTarget", {"url": "about:blank"})["targetId"]
        self.session = self.call("Target.attachToTarget", {"targetId": target, "flatten": True})["sessionId"]
        for domain in ("Runtime", "Log", "Page"):
            self.call(f"{domain}.enable")

    # -- protocol --------------------------------------------------------

    def send(self, method, params=None, session=True):
        self.msg_id += 1
        message = {"id": self.msg_id, "method": method, "params": params or {}}
        if session and self.session:
            message["sessionId"] = self.session
        self.writer.write(json.dumps(message).encode() + b"\0")
        return self.msg_id

    def _pump(self, timeout: float) -> bool:
        """Read whatever Chrome sent. Returns False when the pipe closed."""
        import select
        ready, _, _ = select.select([self.reader], [], [], timeout)
        if not ready:
            return True
        chunk = self.reader.read(1 << 20)
        if not chunk:
            return False
        self.buffer += chunk
        return True

    def call(self, method, params=None, timeout=60.0, session=True):
        want = self.send(method, params, session)
        end = time.time() + timeout
        while time.time() < end:
            while b"\0" in self.buffer:
                raw, self.buffer = self.buffer.split(b"\0", 1)
                message = json.loads(raw)
                if message.get("id") == want:
                    if "error" in message:
                        raise CdpError(f"{method}: {message['error']}")
                    return message.get("result", {})
                if "method" in message:
                    self.events.append((time.time(), message))
            if not self._pump(min(0.5, max(0.0, end - time.time()))):
                raise CdpError("Chrome closed the DevTools pipe")
        raise CdpError(f"{method}: no reply within {timeout:.0f} s")

    def evaluate(self, expression, await_promise=False, user_gesture=False, timeout=60.0):
        result = self.call("Runtime.evaluate", {"expression": expression, "returnByValue": True,
                                                "awaitPromise": await_promise, "userGesture": user_gesture},
                           timeout=timeout)
        if "exceptionDetails" in result:
            raise CdpError(f"evaluate({expression[:80]!r}) threw: "
                           f"{result['exceptionDetails'].get('exception', {}).get('description')}")
        return result.get("result", {}).get("value")

    def close(self):
        try:
            self.send("Browser.close", session=False)
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
            self.proc.wait(timeout=10)
        self._stderr.close()
        for handle in (self.reader, self.writer):
            try:
                handle.close()
            except OSError:
                pass
        shutil.rmtree(self.profile, ignore_errors=True)

    # -- log collection --------------------------------------------------

    def logs(self):
        """Console lines, exceptions and log entries since start, as (t, kind, text)."""
        out = []
        for stamp, event in self.events:
            method = event.get("method")
            params = event.get("params", {})
            t = stamp - self.t0
            if method == "Runtime.consoleAPICalled":
                text = " ".join(str(a.get("value", a.get("description", ""))) for a in params.get("args", []))
                out.append((t, f"console.{params.get('type')}", text))
            elif method == "Runtime.exceptionThrown":
                details = params.get("exceptionDetails", {})
                exception = details.get("exception", {})
                text = exception.get("description") or details.get("text", "")
                out.append((t, "exception", text))
            elif method == "Log.entryAdded":
                entry = params.get("entry", {})
                out.append((t, f"log.{entry.get('source')}.{entry.get('level')}", entry.get("text", "")))
        return out


# --------------------------------------------------------------------------
# Test session API used by the cases
# --------------------------------------------------------------------------

class CaseFailure(AssertionError):
    pass


class Session:
    def __init__(self, browser: Browser, server: Server, out_dir: pathlib.Path | None, case_name: str):
        self.browser = browser
        self.server = server
        self.out_dir = out_dir
        self.case_name = case_name
        self.allowed_exceptions: list[re.Pattern] = []
        self.allow_validation_errors = False
        self.artifacts: list[str] = []

    # navigation and evaluation

    def add_init_script(self, source: str):
        self.browser.call("Page.addScriptToEvaluateOnNewDocument", {"source": source})

    def goto(self, page: str):
        if self.out_dir:
            downloads = self.out_dir / self.case_name
            downloads.mkdir(parents=True, exist_ok=True)
            self.browser.call("Browser.setDownloadBehavior",
                              {"behavior": "allow", "downloadPath": os.fspath(downloads)}, session=False)
        self.browser.call("Page.navigate", {"url": f"{self.server.base_url}/{page}"})

    def eval(self, expression: str, **kwargs):
        return self.browser.evaluate(expression, **kwargs)

    def wait_for(self, expression: str, timeout: float, interval: float = 0.25, describe: str | None = None):
        """Polls a JS expression until it is truthy; returns its value."""
        end = time.time() + timeout
        value = None
        while time.time() < end:
            try:
                value = self.eval(expression)
            except CdpError:
                value = None
            if value:
                return value
            self.check_exceptions()
            time.sleep(interval)
        raise CaseFailure(f"timed out after {timeout:.0f} s waiting for {describe or expression}"
                          f" (last value {value!r})")

    def sleep(self, seconds: float):
        """Waits while keeping the protocol pipe drained."""
        end = time.time() + seconds
        while time.time() < end:
            self.eval("1")
            time.sleep(min(0.5, max(0.0, end - time.time())))

    def verdict(self, timeout: float):
        """Waits for window.__threeppTest.done and fails the case unless it passed."""
        raw = self.wait_for("(window.__threeppTest && window.__threeppTest.done) ? "
                            "JSON.stringify(window.__threeppTest) : ''", timeout,
                            describe="the page verdict (window.__threeppTest.done)")
        result = json.loads(raw)
        if not result.get("passed"):
            raise CaseFailure("page reported failure: " + json.dumps(result.get("details"), indent=1)[:4000])
        return result.get("details")

    # input

    def canvas_rect(self, selector: str = "#canvas"):
        rect = self.eval(f"JSON.stringify(document.querySelector('{selector}').getBoundingClientRect())")
        return json.loads(rect)

    def mouse(self, kind: str, x: float, y: float, button: str = "left", buttons: int = 1):
        self.browser.call("Input.dispatchMouseEvent", {"type": kind, "x": x, "y": y, "button": button,
                                                       "buttons": buttons, "clickCount": 1})

    def drag(self, x0, y0, x1, y1, steps: int = 12):
        self.mouse("mouseMoved", x0, y0, button="none", buttons=0)
        self.mouse("mousePressed", x0, y0)
        for i in range(1, steps + 1):
            self.mouse("mouseMoved", x0 + (x1 - x0) * i / steps, y0 + (y1 - y0) * i / steps)
            time.sleep(0.03)
        self.mouse("mouseReleased", x1, y1, buttons=0)

    def key(self, key: str, code: str, key_code: int, hold: float = 0.0):
        params = {"key": key, "code": code, "windowsVirtualKeyCode": key_code, "nativeVirtualKeyCode": key_code}
        self.browser.call("Input.dispatchKeyEvent", {"type": "keyDown", **params})
        if hold:
            self.sleep(hold)
        self.browser.call("Input.dispatchKeyEvent", {"type": "keyUp", **params})

    # capture

    def screenshot(self, name: str | None = None, clip: dict | None = None) -> Image:
        params = {"format": "png", "captureBeyondViewport": False}
        if clip:
            params["clip"] = {**clip, "scale": 1}
        data = base64.b64decode(self.browser.call("Page.captureScreenshot", params)["data"])
        if name and self.out_dir:
            path = self.out_dir / self.case_name / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            self.artifacts.append(os.fspath(path))
        return decode_png(data)

    # checks

    def expect(self, condition: bool, message: str):
        if not condition:
            raise CaseFailure(message)

    def check_exceptions(self):
        for t, kind, text in self.browser.logs():
            if kind == "exception" and not any(p.search(text) for p in self.allowed_exceptions):
                raise CaseFailure(f"uncaught exception at t={t:.1f} s: {text[:2000]}")

    def check_validation(self):
        if self.allow_validation_errors:
            return
        for t, kind, text in self.browser.logs():
            if any(p.search(text) for p in VALIDATION_PATTERNS):
                raise CaseFailure(f"WebGPU validation error reported at t={t:.1f} s ({kind}): {text[:2000]}")
        self.browser._stderr.flush()
        for line in self.browser.stderr_path.read_text(errors="replace").splitlines():
            match = STDERR_VALIDATION.search(line)
            if match:
                raise CaseFailure(f"WebGPU error in Chrome's log: {match.group(1)[:2000]}")


# --------------------------------------------------------------------------
# Test cases
# --------------------------------------------------------------------------

CASES: list[dict] = []


def case(name: str, description: str, timeout: float = 120.0, isolated: bool = True, gpu_only: bool = False):
    """Registers a test case. The function receives a Session and returns a details string."""

    def register(function):
        CASES.append({"name": name, "description": description, "timeout": timeout, "isolated": isolated,
                      "gpu_only": gpu_only, "run": function})
        return function

    return register


@case("webgpu_test_smoke", "device init, exact clear colour readback, basic-material quad colour within 1/255")
def test_smoke(s: Session):
    s.goto("webgpu_test_smoke.html")
    return s.verdict(timeout=90)


@case("webgpu_test_materials", "PBR lighting, DataTexture orientation, instance colours, screen-space sprite, fog")
def test_materials(s: Session):
    s.goto("webgpu_test_materials.html")
    return s.verdict(timeout=150)


@case("webgpu_test_resize", "setSize changes the read-back dimensions without errors")
def test_resize(s: Session):
    s.goto("webgpu_test_resize.html")
    return s.verdict(timeout=90)


@case("webgpu_test_device_loss", "simulateDeviceLoss is reported and the renderer recovers")
def test_device_loss(s: Session):
    s.goto("webgpu_test_device_loss.html")
    return s.verdict(timeout=120)


@case("webgpu_test_cache", "streamed geometry, materials and textures leave the GPU caches and the sensor BVH set")
def test_cache(s: Session):
    s.goto("webgpu_test_cache.html")
    return s.verdict(timeout=150)


@case("webgpu_test_sensors", "the sensor BVH tracer: nearest hits, instance ids, misses, range, four scans in flight")
def test_sensors(s: Session):
    s.goto("webgpu_test_sensors.html")
    return s.verdict(timeout=120)


@case("webgpu_test_shadows", "sun shadow cascades: a box darkens the plane it shadows; castShadow, receiveShadow and "
                             "shadowMap().enabled switch it; a caster outside the view still shadows")
def test_shadows(s: Session):
    s.goto("webgpu_test_shadows.html")
    return s.verdict(timeout=150)


@case("webgpu_test_temporal", "temporal resolve at render scale 0.5: output size, converged frames, no ghost, "
                              "history restarts, identical frames with it off")
def test_temporal(s: Session):
    s.goto("webgpu_test_temporal.html")
    return s.verdict(timeout=150)


@case("webgpu_test_render_scale", "injected 50 ms frames take the render scale down to 0.35, 10 ms up to 1.0, "
                                  "33 ms (the default target) hold it")
def test_render_scale(s: Session):
    s.goto("webgpu_test_render_scale.html")
    return s.verdict(timeout=150)


@case("webgpu_test_imgui", "Dear ImGui on WebGPU: the window's pixels, the font atlas texture protocol, "
                           "WantCaptureMouse over the window and not beside it")
def test_imgui(s: Session):
    s.goto("webgpu_test_imgui.html")
    details = s.verdict(timeout=150)
    # The page's ImGui window: (40, 40), 240 x 160 canvas pixels of 480 x 320.
    rect = s.canvas_rect()
    sx, sy = rect["width"] / 480.0, rect["height"] / 320.0
    inside = (rect["x"] + 160 * sx, rect["y"] + 130 * sy)
    outside = (rect["x"] + 400 * sx, rect["y"] + 280 * sy)
    s.mouse("mouseMoved", *inside, button="none", buttons=0)
    s.wait_for("window.__threeppImgui && window.__threeppImgui.wantCaptureMouse", 30,
               describe="io.WantCaptureMouse with the mouse over the ImGui window")
    s.mouse("mouseMoved", *outside, button="none", buttons=0)
    s.wait_for("window.__threeppImgui && !window.__threeppImgui.wantCaptureMouse", 30,
               describe="io.WantCaptureMouse false with the mouse beside the window")
    state = json.loads(s.eval("JSON.stringify(window.__threeppImgui)"))
    checks = len(details.get("passed", [])) if isinstance(details, dict) else 0
    return f"{checks} page checks passed; WantCaptureMouse true over the window, false beside it (mouse {state['mouse']})"


@case("webgpu_test_rain", "rain: no cells and no streaks change no pixel, a cell dims what is behind it, "
                          "streaks change pixels near the camera")
def test_rain(s: Session):
    s.goto("webgpu_test_rain.html")
    return s.verdict(timeout=150)


@case("webgpu_test_ocean", "three Phillips/JONSWAP FFT cascades plus persistent producer wake displace the grid and feed sampleHeight")
def test_ocean(s: Session):
    s.goto("webgpu_test_ocean.html")
    return s.verdict(timeout=180)


@case("webgpu_test_calibration", "radar and sonar spheres: WebGPU BVH echoes agree with analytic hits within 0.5 dB",
      timeout=180)
def test_calibration(s: Session):
    s.goto("webgpu_test_calibration.html")
    return s.verdict(timeout=165)


@case("webgpu_smoke_present", "webgpu_smoke presents to the canvas, OrbitControls follow a drag, Shift+F goes fullscreen")
def test_smoke_present(s: Session):
    s.goto("webgpu_smoke.html")
    s.wait_for("window.__threeppSmoke && window.__threeppSmoke.frames > 30", 90,
               describe="webgpu_smoke to render 30 frames")
    rect = s.canvas_rect()
    s.expect(rect["width"] > 100 and rect["height"] > 100, f"canvas is too small: {rect}")
    image = s.screenshot("webgpu_smoke.png", clip=rect)
    # The scene is a lit grid of spheres over a sky: a presented frame has
    # many distinct colours, a canvas that was never presented is uniform.
    mean, distinct = image.region_stats(0, 0, image.width, image.height)
    s.expect(distinct > 40, f"canvas looks unpresented: {distinct} distinct colours, mean {mean}")
    s.expect(max(mean) > 20, f"canvas is black: mean {mean}")
    before = json.loads(s.eval("JSON.stringify(window.__threeppSmoke.camera)"))
    cx, cy = rect["x"] + rect["width"] / 2, rect["y"] + rect["height"] / 2
    s.drag(cx, cy, cx + rect["width"] * 0.25, cy + 10)
    s.sleep(1.5)
    after = json.loads(s.eval("JSON.stringify(window.__threeppSmoke.camera)"))
    moved = sum((a - b) ** 2 for a, b in zip(after, before)) ** 0.5
    s.expect(moved > 0.05, f"OrbitControls did not move the camera on a drag (before {before}, after {after})")
    keys_before = s.eval("window.__threeppSmoke.keys")
    s.key("k", "KeyK", 75)
    s.sleep(0.5)
    keys_after = s.eval("window.__threeppSmoke.keys")
    s.expect(keys_after > keys_before, f"key press did not reach Canvas ({keys_before} -> {keys_after})")
    s.browser.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": "F", "code": "KeyF",
                                              "windowsVirtualKeyCode": 70, "modifiers": 8})
    s.browser.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": "F", "code": "KeyF",
                                              "windowsVirtualKeyCode": 70, "modifiers": 8})
    s.sleep(1.5)
    fullscreen = s.eval("window.threeppShell ? window.threeppShell.fullscreenRequests : 0")
    s.expect(fullscreen and fullscreen > 0, "Shift+F did not request fullscreen through the shell")
    # Headless Chrome grants fullscreen: the canvas takes the screen size and
    # the renderer has to follow it with its targets and surface.
    state = json.loads(s.eval("JSON.stringify({fullscreen: !!document.fullscreenElement, "
                              "canvas: [canvas.width, canvas.height], screen: [screen.width, screen.height], "
                              "smoke: window.__threeppSmoke})"))
    frames = state["smoke"]["frames"]
    s.sleep(1.5)
    later = s.eval("window.__threeppSmoke.frames")
    s.expect(state["fullscreen"], f"Shift+F did not enter fullscreen: {state}")
    s.expect(state["canvas"] == state["screen"], f"the canvas did not take the screen size: {state}")
    s.expect(state["smoke"]["output"] == state["canvas"], f"the renderer did not follow the canvas size: {state}")
    s.expect(later > frames, f"rendering stopped after the resize ({frames} -> {later} frames)")
    return (f"distinct colours {distinct}, camera moved {moved:.2f}, keys {keys_before}->{keys_after}, "
            f"fullscreen output {state['smoke']['output']}")


@case("shell_no_webgpu", "the shell explains a missing navigator.gpu instead of crashing")
def test_shell_no_webgpu(s: Session):
    s.add_init_script("try { delete Navigator.prototype.gpu; } catch (e) {} "
                      "try { Object.defineProperty(navigator, 'gpu', {value: undefined}); } catch (e) {}")
    s.goto("webgpu_test_smoke.html")
    state = s.wait_for("window.threeppShell && window.threeppShell.state !== 'checking' ? "
                       "JSON.stringify(window.threeppShell) : ''", 30, describe="the shell's verdict")
    state = json.loads(state)
    s.expect(state["state"] == "unavailable", f"shell state {state}")
    text = s.eval("document.getElementById('webgpu-error').innerText")
    visible = s.eval("getComputedStyle(document.getElementById('webgpu-error')).display !== 'none'")
    s.expect(visible and "WebGPU unavailable" in text, f"missing 'WebGPU unavailable' message: {text!r}")
    started = s.eval("!!(window.__threeppTest)")
    s.expect(not started, "the module started although WebGPU is missing")
    return text.splitlines()[0]


@case("renderer_error_overlay", "an adapter failure inside the renderer shows in the shell's overlay")
def test_renderer_error_overlay(s: Session):
    # The shell's own check gets an adapter; the module's request (the second
    # one) gets none, so the error comes from WebGPURenderer's constructor.
    s.add_init_script("(() => { const gpu = navigator.gpu; if (!gpu) return; "
                      "const original = gpu.requestAdapter.bind(gpu); let calls = 0; "
                      "gpu.requestAdapter = (options) => (++calls === 1 ? original(options) : Promise.resolve(null)); })();")
    # The constructor's exception then leaves main(): expected here.
    s.allowed_exceptions.append(re.compile(r".*", re.S))
    s.goto("webgpu_test_smoke.html")
    state = json.loads(s.wait_for("window.threeppShell && window.threeppShell.state === 'error' ? "
                                  "JSON.stringify(window.threeppShell) : ''", 60,
                                  describe="the renderer's error in the shell overlay"))
    text = s.eval("document.getElementById('webgpu-error').innerText")
    s.expect("WebGPU could not start" in text and "adapter unavailable" in text,
             f"overlay does not carry the renderer's message: {text!r}")
    return state["message"][:160]


@case("shell_not_isolated", "the shell explains missing COOP/COEP isolation", isolated=False)
def test_shell_not_isolated(s: Session):
    s.goto("webgpu_test_smoke.html")
    state = json.loads(s.wait_for("window.threeppShell && window.threeppShell.state !== 'checking' ? "
                                  "JSON.stringify(window.threeppShell) : ''", 30,
                                  describe="the shell's verdict"))
    s.expect(state["state"] == "not-isolated", f"shell state {state}")
    text = s.eval("document.getElementById('webgpu-error').innerText")
    s.expect("serve_webgpu.py" in text, f"message does not point at scripts/serve_webgpu.py: {text!r}")
    return text.splitlines()[0]


@case("usv_radar_sonar_web_runs", "the USV page keeps scanning for 120 s without exhausting the heap", timeout=400)
def test_usv_runs(s: Session):
    s.goto("usv_radar_sonar_web.html?renderScale=0.35")
    status_expr = "(document.getElementById('usv-status')||{}).textContent || ''"
    s.wait_for(f"/radar \\d+/.test({status_expr})", 180, describe="the USV status line")
    rect = s.canvas_rect()
    # ImGui is drawn into the 1600x900 canvas before CSS scales it to fit.
    s.mouse("mouseMoved", rect["x"] + rect["width"] * 80 / 1600,
            rect["y"] + rect["height"] * 180 / 900, button="none", buttons=0)
    s.wait_for("window.__threeppUsv?.uiWantsMouse", 30, describe="the USV ImGui panel capturing the mouse")
    s.mouse("mouseMoved", rect["x"] + rect["width"] * 0.45,
            rect["y"] + rect["height"] * 0.4, button="none", buttons=0)
    s.wait_for("window.__threeppUsv?.uiWantsMouse === false", 30, describe="the pointer leaving the panel")
    s.key("1", "Digit1", 49)
    s.wait_for("window.__threeppUsv?.rangeIndex === 0", 30, describe="the radar range switching to 0.25 NM")
    orbit_offset = "window.__threeppUsv.eye.map((v, i) => v - window.__threeppUsv.target[i])"
    before = s.eval(orbit_offset)
    s.drag(rect["x"] + rect["width"] * 0.45, rect["y"] + rect["height"] * 0.4,
           rect["x"] + rect["width"] * 0.56, rect["y"] + rect["height"] * 0.4)
    s.wait_for(f"{orbit_offset}.some((v, i) => Math.abs(v - {json.dumps(before)}[i]) > 0.5)",
               30, describe="the camera orbit changing on drag")
    numbers = lambda text: [int(v) for v in re.findall(r"radar (\d+) .*?sonar (\d+) pings", text, re.S)[0]]
    samples = []
    start = time.time()
    while time.time() - start < 120:
        s.sleep(10)
        text = s.eval(status_expr)
        heap = s.eval("(typeof HEAPU8 !== 'undefined') ? HEAPU8.length : (Module.HEAPU8 ? Module.HEAPU8.length : 0)")
        error = s.eval("(document.getElementById('usv-error')||{}).textContent || ''")
        s.expect(not error, f"page reported an error: {error}")
        s.check_exceptions()
        samples.append((round(time.time() - start), *numbers(text), heap))
    s.expect(samples[-1][1] > samples[0][1], f"radar scans stopped increasing: {samples}")
    s.expect(samples[-1][2] > samples[0][2], f"sonar pings stopped increasing: {samples}")
    return "t, radar, sonar, heap: " + "; ".join(str(v) for v in samples)


@case("usv_radar_sonar_web_shot", "a fixed camera and simulation time produce four downloadable files", timeout=180)
def test_usv_shot(s: Session, seconds=0.25):
    s.goto(f"usv_radar_sonar_web.html?shot={seconds}&audit=1&renderScale=0.35&eye=430,18,635&target=430,0,690")
    raw = s.wait_for("window.__threeppUsvShot?.state === 'ready' ? JSON.stringify(window.__threeppUsvShot) : ''",
                     max(150, 90 * seconds), describe="the USV frame, PPI, fan and JSON being available")
    shot = json.loads(raw)
    truth = shot["truth"]
    s.expect(truth["time"] == seconds, f"capture missed the requested time: {truth['time']}")
    s.expect(truth["camera"] == {"eye": [430, 18, 635], "target": [430, 0, 690]}, f"camera pose: {truth['camera']}")
    s.expect(truth["radar"]["scans_collected"] > 0 and truth["sonar"]["pings"] > 0, f"sensor counts: {truth}")
    names = {"usv.png", "usv_ppi.png", "usv_sonar.png", "usv_truth.json"}
    s.expect(set(shot["files"]) == names, f"capture files: {shot['files']}")
    s.expect(s.eval("document.querySelectorAll('#usv-downloads a[download]').length") == len(names) + 1,
             "download links for the four capture files and the audit were not shown")
    image_sizes = s.eval(
        "Promise.all(Object.entries(window.__threeppUsvShot.files).filter(([name]) => name.endsWith('.png'))"
        ".map(async ([name, file]) => {"
        "  const image = await createImageBitmap(await (await fetch(file.url)).blob());"
        "  return [name, image.width, image.height];"
        "}))", await_promise=True)
    s.expect({(name, w, h) for name, w, h in image_sizes if w > 0 and h > 0} >=
             {("usv_ppi.png", 420, 420), ("usv_sonar.png", 520, 300)}, f"decoded PNG sizes: {image_sizes}")
    audit = s.eval("fetch(window.__threeppUsvShot.audit.url).then(r => r.arrayBuffer()).then(data => {"
                   "  const len = new DataView(data).getUint32(8, true);"
                   "  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 12, len)));"
                   "  return {arrays:Object.keys(header.arrays), bytes:data.byteLength, pingTime:header.sonar.time};"
                   "})", await_promise=True)
    s.expect({"radar_snr", "radar_label", "sonar_level", "sonar_label", "radar_height", "sonar_height", "poses"}
             <= set(audit["arrays"]), f"missing audit arrays: {audit}")
    s.expect(audit["pingTime"] == seconds, f"the final sonar ping was taken at t={audit['pingTime']}")
    if s.out_dir:
        output = s.out_dir / s.case_name
        sizes = s.eval("Object.fromEntries(Object.entries(window.__threeppUsvShot.files)"
                       ".map(([name, file]) => [name, file.size]))")
        sizes["usv_audit.bin"] = audit["bytes"]
        for name, size in sizes.items():
            selector = f"#usv-downloads a[download={json.dumps(name)}]"
            s.eval(f"document.querySelector({json.dumps(selector)}).click()")
            file = output / name
            until = time.monotonic() + 10
            while (not file.is_file() or file.stat().st_size != size) and time.monotonic() < until:
                s.sleep(0.25)
            s.expect(file.is_file() and file.stat().st_size == size, f"{name} download failed")
            if name.endswith(".png"):
                image = decode_png(file.read_bytes())
                colours = {image.pixel(x, y)
                           for y in range(0, image.height, max(1, image.height // 48))
                           for x in range(0, image.width, max(1, image.width // 64))}
                s.expect(len(colours) > 20 and any(max(c) > 35 for c in colours),
                         f"{name} looks blank ({len(colours)} colours)")
    return (f"t={truth['time']}, {truth['radar']['scans_collected']} radar scans, {truth['sonar']['pings']} sonar pings, "
            f"fixed camera, decoded PNG sizes {image_sizes}")


@case("usv_radar_sonar_web_performance", "1600x900, 30 FPS, p95 < 50 ms, 9 sonar frames/s and a 24 rpm radar",
      timeout=150, gpu_only=True)
def test_usv_performance(s: Session):
    s.goto("usv_radar_sonar_web.html")
    s.wait_for("window.__threeppUsv?.adapter || window.threeppShell?.message", 90,
               describe="the WebGPU adapter status")
    status = s.eval("window.__threeppUsv?.adapter || window.threeppShell?.message")
    s.expect(status.startswith("WebGPU ready") and not re.search("swiftshader|llvmpipe|software", status, re.I),
             f"hardware WebGPU is not available for measurement: {status}")
    s.wait_for("window.__threeppUsv?.radarScans >= 10 && window.__threeppUsv?.sonarPings >= 5", 60,
               describe="the sensors warming up")
    s.expect(s.eval("document.getElementById('canvas').width === 1600 && "
                    "document.getElementById('canvas').height === 900"), "expected a 1600x900 output")

    s.eval("window.__threeppUsvMeasurements = []; true")
    s.wait_for("window.__threeppUsvMeasurements.at(-1)?.time - window.__threeppUsvMeasurements[0]?.time >= 20000",
               40, describe="20 seconds of frame and sensor timing")
    samples = s.eval("window.__threeppUsvMeasurements.splice(0)")
    s.eval("delete window.__threeppUsvMeasurements")
    elapsed = (samples[-1]["time"] - samples[0]["time"]) * 0.001
    fps = (len(samples) - 1) / elapsed
    intervals = sorted(sample["frameMs"] for sample in samples[1:])
    p95 = intervals[math.ceil(0.95 * len(intervals)) - 1]
    sonar_hz = (samples[-1]["sonarFrames"] - samples[0]["sonarFrames"]) / elapsed
    sweep = sum((b["bearing"] - a["bearing"]) % 360 for a, b in zip(samples, samples[1:]))
    rpm = sweep / 360 * 60 / elapsed
    quarter = max(1, len(samples) // 4)
    backlog_start = statistics.median(sample["pendingSpokes"] for sample in samples[:quarter])
    backlog_end = statistics.median(sample["pendingSpokes"] for sample in samples[-quarter:])
    stages = []
    for key in ("terrainMs", "renderMs", "radarMs", "ppiMs", "sonarTraceMs", "sonarFoldMs"):
        times = sorted(sample[key] for sample in samples if sample[key] > 0)
        if times:
            stages.append(f"{key.removesuffix('Ms')} {times[math.ceil(0.95 * len(times)) - 1]:.1f} ms")
    summary = (f"{status}: {fps:.1f} FPS, p95 {p95:.1f} ms, {sonar_hz:.1f} sonar frames/s, "
               f"{rpm:.1f} rpm, median pending spokes {backlog_start:g} -> {backlog_end:g}; p95 " + ", ".join(stages))
    # Allow a small fraction of a revolution for an in-flight radar batch at
    # either end, while rejecting a backlog that grows across the window.
    s.expect(fps >= 30 and p95 < 50 and sonar_hz >= 9 and abs(rpm - 24) < 0.5 and
             backlog_end <= backlog_start + 64, summary)
    return summary


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------

def run_case(spec: dict, args, root: pathlib.Path, out_dir: pathlib.Path | None) -> tuple[bool, str, float]:
    server = Server(root, isolated=spec["isolated"])
    browser = None
    started = time.time()
    try:
        browser = Browser(args.chrome, args.gpu, args.chrome_arg, args.verbose, args.features, args.headed)
        session = Session(browser, server, out_dir, spec["name"])
        result = {}
        run = spec["run"]
        timeout = spec["timeout"]
        if spec["name"] == "usv_radar_sonar_web_shot":
            run = lambda session: test_usv_shot(session, args.usv_shot_seconds)
            timeout = max(timeout, 90 * args.usv_shot_seconds + 30)

        def body():
            try:
                result["details"] = run(session)
            except BaseException as error:  # noqa: BLE001 - reported below
                result["error"] = error
                result["trace"] = traceback.format_exc()

        worker = threading.Thread(target=body, daemon=True)
        worker.start()
        worker.join(timeout * args.timeout_scale)
        if worker.is_alive():
            raise CaseFailure(f"case exceeded its {timeout * args.timeout_scale:.0f} s budget")
        if "error" in result:
            error = result["error"]
            if isinstance(error, (CaseFailure, CdpError)):
                raise CaseFailure(str(error))
            raise CaseFailure(result["trace"])
        session.check_exceptions()
        session.check_validation()
        details = result.get("details")
        if out_dir:
            target = out_dir / spec["name"]
            target.mkdir(parents=True, exist_ok=True)
            (target / "details.json").write_text(json.dumps(details, indent=1) + "\n")
        if not isinstance(details, str):
            details = json.dumps(details)
            if len(details) > 600:
                details = details[:600] + " ... (--out keeps the full verdict)"
        return True, details, time.time() - started
    except CaseFailure as failure:
        return False, str(failure), time.time() - started
    finally:
        if browser:
            if args.verbose or out_dir:
                lines = [f"[{t:7.2f}] {kind}: {text}" for t, kind, text in browser.logs()]
                if out_dir:
                    target = out_dir / spec["name"]
                    target.mkdir(parents=True, exist_ok=True)
                    (target / "console.txt").write_text("\n".join(lines) + "\n")
                if args.verbose:
                    print("\n".join("    " + line[:400] for line in lines[-60:]))
            browser.close()
        server.close()


def run_probe(args, root: pathlib.Path) -> int:
    server = Server(root, isolated=not args.no_isolation)
    browser = Browser(args.chrome, args.gpu, args.chrome_arg, args.verbose, args.features, args.headed)
    try:
        session = Session(browser, server, None, "probe")
        session.goto(args.probe)
        start = time.time()
        next_poll = 10.0
        while time.time() - start < args.wait:
            time.sleep(0.5)
            session.eval("1")
            if args.poll and time.time() - start >= next_poll:
                print(f"POLL t={time.time() - start:5.1f}s:", json.dumps(session.eval(args.poll))[:800], flush=True)
                next_poll += 10.0
        if args.eval:
            print("EVAL:", json.dumps(session.eval(args.eval), indent=1)[:6000])
        if args.screenshot:
            clip = session.canvas_rect() if args.clip_canvas else None
            params = {"format": "png"}
            if clip:
                params["clip"] = {**clip, "scale": 1}
            data = base64.b64decode(browser.call("Page.captureScreenshot", params)["data"])
            pathlib.Path(args.screenshot).write_bytes(data)
            image = decode_png(data)
            mean, distinct = image.region_stats(0, 0, image.width, image.height)
            print(f"screenshot -> {args.screenshot} ({image.width}x{image.height}, mean {mean}, "
                  f"{distinct} distinct colours)")
        for t, kind, text in browser.logs():
            print(f"[{t:7.2f}] {kind}: {text[:3000]}")
        if args.verbose:
            browser._stderr.flush()
            tail = browser.stderr_path.read_text(errors="replace").splitlines()[-40:]
            print("CHROME STDERR (tail):\n" + "\n".join("    " + line[:300] for line in tail))
    finally:
        browser.close()
        server.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", required=True, help="build tree whose bin/ holds the WebGPU pages")
    parser.add_argument("--root", help="serve this directory instead of <build>/bin")
    parser.add_argument("--chrome", help="Chrome or Edge executable (default: first found on PATH)")
    parser.add_argument("--gpu", action="store_true", help="use the machine's GPU adapter, not SwiftShader")
    parser.add_argument("--headed", action="store_true", help="open a visible Chrome/Edge test window on the desktop")
    parser.add_argument("--chrome-arg", action="append", default=[], help="extra Chrome switch (repeatable)")
    parser.add_argument("--features", default="Vulkan",
                        help="value for --enable-features (default Vulkan, which Linux WebGPU needs; '' for none)")
    parser.add_argument("-k", dest="pattern", help="run only cases whose name matches (substring or glob)")
    parser.add_argument("--list", action="store_true", help="list the cases and exit")
    parser.add_argument("--out", help="directory for screenshots, downloads and console logs")
    parser.add_argument("--timeout-scale", type=float, default=1.0, help="multiply every case budget")
    parser.add_argument("--verbose", action="store_true", help="print each case's console")
    parser.add_argument("--include-slow", action="store_true",
                        help="also run the full USV scene tests (requires the local asset pack)")
    parser.add_argument("--usv-shot-seconds", type=float, default=0.25,
                        help="simulation time for the USV capture test; use 12 for spatial scoring")
    probe = parser.add_argument_group("ad-hoc probe")
    probe.add_argument("--probe", metavar="PAGE", help="load PAGE (with query), wait, print logs; no verdict")
    probe.add_argument("--wait", type=float, default=15.0, help="probe: seconds to wait")
    probe.add_argument("--eval", help="probe: JS expression to print at the end")
    probe.add_argument("--poll", help="probe: JS expression printed every 10 s")
    probe.add_argument("--screenshot", help="probe: write a PNG screenshot here")
    probe.add_argument("--clip-canvas", action="store_true", help="probe: clip the screenshot to #canvas")
    probe.add_argument("--no-isolation", action="store_true", help="probe: serve without COOP/COEP")
    args = parser.parse_args()
    if not 0 < args.usv_shot_seconds <= 300:
        parser.error("--usv-shot-seconds must be in (0, 300]")

    root = pathlib.Path(args.root).resolve() if args.root else (pathlib.Path(args.build) / "bin").resolve()
    if args.list:
        for spec in CASES:
            print(f"{spec['name']:28s} {spec['description']}")
        return 0
    if not root.is_dir():
        raise SystemExit(f"{root} does not exist: build the WebGPU preset first")
    args.chrome = find_chrome(args.chrome)
    if args.probe:
        return run_probe(args, root)

    selected = []
    for spec in CASES:
        if args.pattern:
            if args.pattern not in spec["name"] and not fnmatch.fnmatch(spec["name"], args.pattern):
                continue
        elif spec["gpu_only"]:
            continue
        elif spec["name"].startswith("usv_radar_sonar_web_") and not args.include_slow:
            continue
        selected.append(spec)
    if not selected:
        raise SystemExit(f"no case matches {args.pattern!r} (see --list)")
    if not args.gpu and any(spec["gpu_only"] for spec in selected):
        raise SystemExit("the USV performance case requires --gpu and a hardware WebGPU adapter")
    out_dir = pathlib.Path(args.out).resolve() if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    failures = 0
    for spec in selected:
        print(f"[ RUN  ] {spec['name']}", flush=True)
        passed, details, seconds = run_case(spec, args, root, out_dir)
        print(f"[ {'PASS' if passed else 'FAIL'} ] {spec['name']} ({seconds:.1f} s): {details}", flush=True)
        failures += 0 if passed else 1
    print(f"{len(selected) - failures}/{len(selected)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
