// The render scale controller, driven by injected frame times: 50 ms frames
// lower the scale step by step to 0.35 and never below it, 10 ms frames raise
// it back to 1.0 and never above it, and 33 ms frames (its default target)
// leave it alone. The internal target follows the scale.

#include "WebGPUTestPage.hpp"

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/WebGPURenderer.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <array>
#include <cmath>

using namespace threepp;
using namespace webgputest;

int main() {
    Canvas canvas(Canvas::Parameters{}.title("webgpu_test_render_scale").size(320, 240));
    WebGPURenderer renderer(canvas);
    renderer.setClearColor(Color(0x101820));

    Scene scene;
    OrthographicCamera camera(-1, 1, 1, -1, 0.1f, 10.f);
    camera.position.z = 5;
    scene.add(Mesh::create(PlaneGeometry::create(1, 1),
                           MeshBasicMaterial::create(MeshBasicMaterial::Params{}.color(Color(0x80c0ff)))));

    Report report;
    report.check(!renderer.autoRenderScale(), "the controller is off by default");
    renderer.setAutoRenderScale(true);
    report.check(renderer.autoRenderScale() && std::abs(renderer.autoRenderScaleTarget() - 33.f) < 1e-3f,
                 "enabled, its default target is 33 ms (" + std::to_string(renderer.autoRenderScaleTarget()) + ")");

    struct Phase {
        float injectedMs;
        int frames;
    };
    // 50 ms: down to the floor; 10 ms: up to the ceiling; 33 ms: no change.
    const std::array<Phase, 3> phases{{{50.f, 300}, {10.f, 300}, {33.f, 120}}};
    std::size_t phase = 0;
    int frame = 0;
    float lowest = 1.f, highest = 0.f;
    int decreases = 0, increases = 0;
    float last = renderer.renderScale();
    bool done = false;
    renderer.setFrameTimeOverride(phases[0].injectedMs);
    canvas.animate([&] {
        if (done) return;
        renderer.render(scene, camera);
        const float scale = renderer.renderScale();
        lowest = std::min(lowest, scale);
        highest = std::max(highest, scale);
        if (scale < last) ++decreases;
        if (scale > last) ++increases;
        last = scale;
        if (++frame < phases[phase].frames) return;

        const auto internal = renderer.internalSize();
        const int expectedWidth = static_cast<int>(std::lround(320.f * scale));
        const std::string at = std::to_string(phases[phase].injectedMs) + " ms: ";
        report.check(internal.width() == expectedWidth,
                     at + "internal width " + std::to_string(internal.width()) + " follows the scale " +
                             std::to_string(scale));
        report.check(std::abs(renderer.averageFrameMs() - phases[phase].injectedMs) < 0.5f,
                     at + "measured average " + std::to_string(renderer.averageFrameMs()) + " ms");
        if (phase == 0) {
            report.check(std::abs(scale - 0.35f) < 1e-4f, at + "the scale reached 0.35 (" + std::to_string(scale) + ")");
            report.check(lowest >= 0.35f - 1e-4f, at + "never below 0.35 (lowest " + std::to_string(lowest) + ")");
            report.check(decreases >= 3, at + "it went down in steps: " + std::to_string(decreases));
        } else if (phase == 1) {
            report.check(std::abs(scale - 1.f) < 1e-4f, at + "the scale reached 1.0 (" + std::to_string(scale) + ")");
            report.check(highest <= 1.f + 1e-4f, at + "never above 1.0 (highest " + std::to_string(highest) + ")");
            report.check(increases >= 3, at + "it went up in steps: " + std::to_string(increases));
        } else {
            report.check(decreases == 0 && increases == 0 && std::abs(scale - 1.f) < 1e-4f,
                         at + "at the target the scale holds: " + std::to_string(scale));
        }
        frame = 0;
        decreases = increases = 0;
        lowest = 1.f;
        highest = 0.f;
        if (++phase == phases.size()) {
            renderer.setFrameTimeOverride(0.f);
            done = true;
            report.note("status: " + renderer.statusMessage());
            report.publish();
            return;
        }
        renderer.setFrameTimeOverride(phases[phase].injectedMs);
    });
}
