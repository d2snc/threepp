// setSize, setPixelRatio, setRenderScale, setViewport and setScissor: the
// read-back image follows the canvas, the internal target follows size * pixel
// ratio * render scale, viewport and scissor rectangles use the GL convention
// (origin bottom-left), and the picture is right after each change.

#include "WebGPUTestPage.hpp"

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/WebGPURenderer.hpp"
#include "threepp/scenes/Scene.hpp"

#include <functional>

using namespace threepp;
using namespace webgputest;

namespace {

    EM_JS(int, canvasWidth, (), { return document.getElementById('canvas').width; });
    EM_JS(int, canvasHeight, (), { return document.getElementById('canvas').height; });

    std::string size(int width, int height) {
        return std::to_string(width) + "x" + std::to_string(height);
    }

    const Rgb kQuad{0xf0, 0xc0, 0x20};
    const Rgb kClear{0x20, 0x40, 0x60};

}// namespace

int main() {
    Canvas canvas(Canvas::Parameters{}.title("webgpu_test_resize").size(320, 240));
    WebGPURenderer renderer(canvas);
    renderer.toneMapping = ToneMapping::None;
    renderer.setClearColor(Color(0x204060));

    Scene scene;
    OrthographicCamera camera(-1, 1, 1, -1, 0.1f, 10.f);
    camera.position.z = 5;
    scene.add(Mesh::create(PlaneGeometry::create(1, 1),
                           MeshBasicMaterial::create(MeshBasicMaterial::Params{}.color(Color(0xf0c020)))));

    struct Step {
        std::function<void()> apply;
        int outputWidth, outputHeight, internalWidth, internalHeight;
        // Pixels (x from the left, y from the top) and the colour each must have.
        std::vector<std::pair<std::pair<int, int>, Rgb>> probes;
    };
    auto centred = [](int width, int height) {
        return std::vector<std::pair<std::pair<int, int>, Rgb>>{{{width / 2, height / 2}, kQuad}, {{1, 1}, kClear}};
    };
    const std::vector<Step> steps{
            {[] {}, 320, 240, 320, 240, centred(320, 240)},
            {[&] { renderer.setSize({200, 150}); }, 200, 150, 200, 150, centred(200, 150)},
            {[&] { renderer.setPixelRatio(2.f); }, 200, 150, 400, 300, centred(200, 150)},
            {[&] { renderer.setRenderScale(0.5f); }, 200, 150, 200, 150, centred(200, 150)},
            {[&] {
                 renderer.setSize({480, 270});
                 renderer.setPixelRatio(1.f);
                 renderer.setRenderScale(1.f);
             },
             480, 270, 480, 270, centred(480, 270)},
            // The bottom-left quarter: the quad lands at its centre, (80, 60)
            // from the bottom, row 180 from the top.
            {[&] {
                 renderer.setSize({320, 240});
                 renderer.setViewport(0, 0, 160, 120);
             },
             320, 240, 320, 240, {{{80, 180}, kQuad}, {{240, 60}, kClear}, {{240, 180}, kClear}, {{80, 60}, kClear}}},
            // Full viewport, scissor to the left half: the quad (x 80..240) is
            // cut at x = 160.
            {[&] {
                 renderer.setViewport(0, 0, 320, 240);
                 renderer.setScissorTest(true);
                 renderer.setScissor(0, 0, 160, 240);
             },
             320, 240, 320, 240, {{{120, 120}, kQuad}, {{200, 120}, kClear}}},
    };

    Report report;
    std::size_t step = 0;
    int frame = 0;
    bool done = false;
    canvas.animate([&] {
        if (done) return;
        if (frame == 0) steps[step].apply();
        renderer.render(scene, camera);
        if (++frame < 3) return;
        frame = 0;
        const auto& s = steps[step];
        const auto label = "step " + std::to_string(step) + ": ";
        Pixels image{renderer.readRGBPixels(), renderer.outputSize().width(), renderer.outputSize().height()};
        report.check(image.valid() && image.width == s.outputWidth && image.height == s.outputHeight,
                     label + "readback " + size(image.width, image.height) + " (" + std::to_string(image.rgb.size()) +
                             " bytes), expected " + size(s.outputWidth, s.outputHeight));
        report.check(canvasWidth() == s.outputWidth && canvasHeight() == s.outputHeight,
                     label + "canvas element " + size(canvasWidth(), canvasHeight()));
        const auto internal = renderer.internalSize();
        report.check(internal.width() == s.internalWidth && internal.height() == s.internalHeight,
                     label + "internal target " + size(internal.width(), internal.height()) + ", expected " +
                             size(s.internalWidth, s.internalHeight));
        if (image.valid()) {
            for (const auto& [where, expected]: s.probes) {
                const auto pixel = image.at(where.first, where.second);
                report.check(difference(pixel, expected) <= 2,
                             label + "pixel (" + std::to_string(where.first) + "," + std::to_string(where.second) +
                                     ") is " + pixel.str() + ", expected " + expected.str());
            }
        }
        if (++step == steps.size()) {
            renderer.setScissorTest(false);
            done = true;
            report.note("status: " + renderer.statusMessage());
            report.publish();
        }
    });
}
