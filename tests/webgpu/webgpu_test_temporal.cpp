// The temporal resolve at render scale 0.5: the output keeps the canvas size
// while the scene renders at half of it; on a static scene two consecutive
// frames differ by little once the history has converged; a quad that moves
// away leaves the background behind it, not a ghost; the history restarts on
// a reset, a render scale change, another camera, a camera jump and a resize;
// with the resolve off, consecutive frames are identical.

#include "WebGPUTestPage.hpp"

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/WebGPURenderer.hpp"
#include "threepp/scenes/Scene.hpp"

#include <cmath>
#include <functional>

using namespace threepp;
using namespace webgputest;

namespace {

    struct Difference {
        double mean = 0;
        int max = 0;
    };

    Difference compare(const Pixels& a, const Pixels& b) {
        Difference d;
        if (!a.valid() || !b.valid() || a.rgb.size() != b.rgb.size()) return {1e9, 255};
        long long total = 0;
        for (std::size_t i = 0; i < a.rgb.size(); ++i) {
            const int delta = std::abs(static_cast<int>(a.rgb[i]) - static_cast<int>(b.rgb[i]));
            total += delta;
            d.max = std::max(d.max, delta);
        }
        d.mean = static_cast<double>(total) / static_cast<double>(a.rgb.size());
        return d;
    }

    std::string describe(const Difference& d) {
        return "mean " + std::to_string(d.mean) + ", max " + std::to_string(d.max);
    }

}// namespace

int main() {
    Canvas canvas(Canvas::Parameters{}.title("webgpu_test_temporal").size(320, 240));
    WebGPURenderer renderer(canvas);
    renderer.toneMapping = ToneMapping::None;
    renderer.setClearColor(Color(0x203040));
    renderer.setRenderScale(0.5f);

    Scene scene;
    auto camera = OrthographicCamera::create(-1, 1, 0.75f, -0.75f, 0.1f, 10.f);
    camera->position.z = 5;
    auto other = OrthographicCamera::create(-1, 1, 0.75f, -0.75f, 0.1f, 10.f);
    other->position.z = 5;

    auto still = Mesh::create(PlaneGeometry::create(0.7f, 0.7f),
                              MeshBasicMaterial::create(MeshBasicMaterial::Params{}.color(Color(0xf0f0f0))));
    still->position.set(-0.45f, 0.f, 0.f);
    scene.add(still);
    auto mover = Mesh::create(PlaneGeometry::create(0.4f, 0.4f),
                              MeshBasicMaterial::create(MeshBasicMaterial::Params{}.color(Color(0xff2020))));
    mover->position.set(0.5f, 0.1f, 0.f);
    scene.add(mover);

    const Rgb clear{0x20, 0x30, 0x40};
    Report report;
    Pixels previous;
    int frame = 0;
    std::uint64_t resetsBefore = 0;
    bool done = false;
    auto read = [&] {
        return Pixels{renderer.readRGBPixels(), renderer.outputSize().width(), renderer.outputSize().height()};
    };
    canvas.animate([&] {
        if (done) return;
        ++frame;
        Camera* view = camera.get();

        // Phase 1, frames 1..41: a static scene converges.
        if (frame == 42) {
            // Phase 2: the red quad leaves; its place must show the clear colour.
            mover->position.set(5.f, 0.1f, 0.f);
        }
        if (frame == 50) {
            // Phase 3: everything that restarts the history.
            resetsBefore = renderer.info().historyResets;
            renderer.resetTemporalHistory();
        }
        if (frame == 52) renderer.setRenderScale(0.75f);
        if (frame >= 54 && frame < 56) view = other.get();
        if (frame == 58) camera->position.x = 100.f;// a jump of 100 m
        if (frame == 60) camera->position.x = 0.f;  // and back
        if (frame == 62) renderer.setSize({300, 200});
        if (frame == 66) {
            renderer.setTemporalAntialiasing(false);
            renderer.setSize({320, 240});
        }

        renderer.render(scene, *view);

        if (frame == 40) {
            const auto output = renderer.outputSize();
            const auto internal = renderer.internalSize();
            report.check(output.width() == 320 && output.height() == 240,
                         "output " + std::to_string(output.width()) + "x" + std::to_string(output.height()) +
                                 " is the canvas size at render scale 0.5");
            report.check(internal.width() == 160 && internal.height() == 120,
                         "internal target " + std::to_string(internal.width()) + "x" +
                                 std::to_string(internal.height()));
            report.check(renderer.info().temporal, "the frame went through the temporal resolve");
            previous = read();
        } else if (frame == 41) {
            const auto image = read();
            const auto d = compare(previous, image);
            report.check(d.mean < 1.0 && d.max < 48, "two converged frames differ little: " + describe(d));
            if (image.valid()) {
                const auto white = image.atFraction(0.275f, 0.5f);
                report.check(difference(white, Rgb{0xf0, 0xf0, 0xf0}) <= 3, "the still quad's inside " + white.str());
                const auto red = image.atFraction(0.75f, 0.4333f);
                report.check(difference(red, Rgb{0xff, 0x20, 0x20}) <= 3, "the red quad's inside " + red.str());
                report.check(difference(image.at(2, 2), clear) == 0, "the clear colour " + image.at(2, 2).str());
            }
        } else if (frame == 43 || frame == 46) {
            const auto image = read();
            if (image.valid()) {
                const auto where = image.atFraction(0.75f, 0.4333f);
                report.check(difference(where, clear) <= 4, "frame " + std::to_string(frame - 42) +
                                                                     " after the quad left, its place is " +
                                                                     where.str() + ", no ghost");
            }
        } else if (frame == 64) {
            const auto resets = renderer.info().historyResets - resetsBefore;
            // reset, scale, other camera (and back), jump (and back), resize
            report.check(resets >= 7, "history restarts counted: " + std::to_string(resets) + " (expected 7)");
        } else if (frame == 70) {
            previous = read();
            report.check(!renderer.info().temporal, "the resolve is off");
        } else if (frame == 71) {
            const auto d = compare(previous, read());
            report.check(d.max == 0, "without the resolve two frames are identical: " + describe(d));
            done = true;
            report.note("status: " + renderer.statusMessage());
            report.publish();
        }
    });
}
