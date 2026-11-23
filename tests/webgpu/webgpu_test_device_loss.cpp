// A device loss through the JS test hook (Module.threeppWebGPU): the renderer
// reports it, re-creates its device on the next frame and draws correctly
// again without the page doing anything.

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

namespace {

    EM_JS(int, simulateLossFromJs, (), {
        return (Module.threeppWebGPU && Module.threeppWebGPU.simulateDeviceLoss()) ? 1 : 0;
    });

    EM_JS(int, jsReportsLoss, (), {
        return (Module.threeppWebGPU && Module.threeppWebGPU.deviceLost()) ? 1 : 0;
    });

    bool contains(const std::string& text, const char* what) {
        return text.find(what) != std::string::npos;
    }

}// namespace

int main() {
    Canvas canvas(Canvas::Parameters{}.title("webgpu_test_device_loss").size(320, 240));
    WebGPURenderer renderer(canvas);
    renderer.toneMapping = ToneMapping::None;
    renderer.setClearColor(Color(0x335577));

    Scene scene;
    OrthographicCamera camera(-1, 1, 1, -1, 0.1f, 10.f);
    camera.position.z = 5;
    scene.add(Mesh::create(PlaneGeometry::create(1, 1),
                           MeshBasicMaterial::create(MeshBasicMaterial::Params{}.color(Color(0x40e080)))));

    const Rgb clear{0x33, 0x55, 0x77};
    const Rgb quad{0x40, 0xe0, 0x80};
    auto verify = [&](Report& report, const std::string& when) {
        Pixels image{renderer.readRGBPixels(), renderer.outputSize().width(), renderer.outputSize().height()};
        report.check(image.valid(), when + ": readback is valid");
        if (!image.valid()) return;
        const auto centre = image.atFraction(0.5f, 0.5f);
        const auto corner = image.at(2, 2);
        report.check(difference(centre, quad) <= 1, when + ": quad " + centre.str());
        report.check(difference(corner, clear) == 0, when + ": clear colour " + corner.str());
    };

    Report report;
    int frame = 0;
    int lossFrame = -1;
    int recoveredFrame = -1;
    bool sawLoss = false;
    bool done = false;
    canvas.animate([&] {
        if (done) return;
        ++frame;
        if (lossFrame >= 0) {
            const auto status = renderer.statusMessage();
            if (renderer.deviceLost() || jsReportsLoss() || contains(status, "device lost")) {
                if (!sawLoss) report.note("loss reported at frame " + std::to_string(frame) + ": " + status);
                sawLoss = true;
            }
        }
        renderer.render(scene, camera);
        if (frame == 4) verify(report, "before the loss");
        if (frame == 5) {
            report.check(simulateLossFromJs() == 1, "Module.threeppWebGPU.simulateDeviceLoss() destroyed the device");
            lossFrame = frame;
        }
        if (lossFrame >= 0 && recoveredFrame < 0 && contains(renderer.statusMessage(), "recovered")) {
            recoveredFrame = frame;
            report.note("recovered at frame " + std::to_string(frame) + ": " + renderer.statusMessage());
        }
        if (recoveredFrame >= 0 && frame == recoveredFrame + 3) {
            report.check(sawLoss, "the loss was visible through deviceLost() or statusMessage() before recovery");
            report.check(!renderer.deviceLost(), "deviceLost() is false after recovery");
            verify(report, "after recovery");
            done = true;
            report.publish();
        } else if (frame > 600) {
            report.check(false, "no recovery within 600 frames; status: " + renderer.statusMessage());
            done = true;
            report.publish();
        }
    });
}
