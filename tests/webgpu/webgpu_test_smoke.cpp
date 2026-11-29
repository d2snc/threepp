// Device initialisation, the clear colour read back exactly and a
// MeshBasicMaterial quad read back within 1/255 with tone mapping off, through
// both readRGBPixels() and captureAsync().

#include "WebGPUTestPage.hpp"

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/WebGPURenderer.hpp"
#include "threepp/scenes/Scene.hpp"

using namespace threepp;
using namespace webgputest;

int main() {
    Canvas canvas(Canvas::Parameters{}.title("webgpu_test_smoke").size(320, 240));
    WebGPURenderer renderer(canvas);
    renderer.toneMapping = ToneMapping::None;
    renderer.setClearColor(Color(0x336699));

    Scene scene;
    OrthographicCamera camera(-1, 1, 1, -1, 0.1f, 10.f);
    camera.position.z = 5;
    // Covers the middle half of the view in both directions.
    auto quad = Mesh::create(PlaneGeometry::create(1, 1),
                             MeshBasicMaterial::create(MeshBasicMaterial::Params{}.color(Color(0xcc8844))));
    scene.add(quad);

    int frame = 0;
    bool checked = false;
    bool done = false;
    Report report;
    Pixels captured;
    bool captureDelivered = false;
    canvas.animate([&] {
        if (done) return;
        renderer.render(scene, camera);
        ++frame;
        if (checked) {
            // captureAsync() delivers on a later frame, from the readback's
            // map callback, without blocking any of them.
            if (captureDelivered || frame > 200) {
                report.check(captureDelivered, "captureAsync() delivered within 200 frames");
                report.check(captured.valid() && captured.width == 320 && captured.height == 240,
                             "captureAsync() image is 320x240 RGB");
                if (captured.valid()) {
                    report.check(difference(captured.at(3, 3), Rgb{0x33, 0x66, 0x99}) == 0,
                                 "captureAsync() clear colour " + captured.at(3, 3).str());
                    report.check(difference(captured.atFraction(0.5f, 0.5f), Rgb{0xcc, 0x88, 0x44}) <= 1,
                                 "captureAsync() quad colour " + captured.atFraction(0.5f, 0.5f).str());
                }
                done = true;
                report.publish();
            }
            return;
        }
        if (frame < 3) return;
        checked = true;
        const auto status = renderer.statusMessage();
        report.check(status.rfind("WebGPU ready", 0) == 0, "renderer status: " + status);
        Pixels image{renderer.readRGBPixels(), renderer.outputSize().width(), renderer.outputSize().height()};
        report.check(image.valid() && image.width == 320 && image.height == 240,
                     "readback is 320x240 RGB (got " + std::to_string(image.width) + "x" +
                             std::to_string(image.height) + ", " + std::to_string(image.rgb.size()) + " bytes)");
        if (image.valid()) {
            const Rgb clear{0x33, 0x66, 0x99};
            for (const auto& [x, y]: {std::pair{3, 3}, {316, 3}, {3, 236}, {316, 236}, {60, 120}}) {
                const auto pixel = image.at(x, y);
                report.check(difference(pixel, clear) == 0,
                             "clear colour at (" + std::to_string(x) + "," + std::to_string(y) + ") is " +
                                     pixel.str() + ", expected exactly " + clear.str());
            }
            const Rgb expected{0xcc, 0x88, 0x44};
            for (const auto& [fx, fy]: {std::pair{0.5f, 0.5f}, {0.3f, 0.3f}, {0.7f, 0.7f}}) {
                const auto pixel = image.atFraction(fx, fy);
                report.check(difference(pixel, expected) <= 1,
                             "quad colour " + pixel.str() + " within 1 of " + expected.str());
            }
            const auto outside = image.atFraction(0.2f, 0.5f);
            report.check(difference(outside, clear) == 0, "outside the quad is the clear colour: " + outside.str());
        }
        renderer.captureAsync([&](std::vector<unsigned char> rgb, int width, int height) {
            captured = Pixels{std::move(rgb), width, height};
            captureDelivered = true;
        });
    });
}
