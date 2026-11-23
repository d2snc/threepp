// The sun's cascaded shadow maps: a box over a plane under a shadow-casting
// DirectionalLight. Where the box's shadow falls the plane is darker than
// where it is lit, by a clear margin; the difference goes away when the box
// stops casting, when the plane stops receiving and when shadowMap().enabled
// is off, and comes back with them. A second box outside the camera's view
// still shadows the plane it can see.

#include "WebGPUTestPage.hpp"

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/WebGPURenderer.hpp"
#include "threepp/scenes/Scene.hpp"

#include <functional>

using namespace threepp;
using namespace webgputest;

namespace {

    constexpr int kWidth = 320;
    constexpr int kHeight = 240;

    struct Probe {
        int x = 0, y = 0;
    };

    // A world point's pixel, top row 0.
    Probe pixelOf(const Vector3& world, PerspectiveCamera& camera) {
        Vector3 ndc(world);
        ndc.project(camera);
        return {static_cast<int>((ndc.x + 1.f) * 0.5f * kWidth), static_cast<int>((1.f - ndc.y) * 0.5f * kHeight)};
    }

}// namespace

int main() {
    Canvas canvas(Canvas::Parameters{}.title("webgpu_test_shadows").size(kWidth, kHeight));
    WebGPURenderer renderer(canvas);
    renderer.toneMapping = ToneMapping::None;
    renderer.setClearColor(Color(0x000000));
    renderer.shadowMap().enabled = true;

    Scene scene;
    PerspectiveCamera camera(50, static_cast<float>(kWidth) / kHeight, 0.1f, 100.f);
    camera.position.set(0, 5, 8);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld();

    auto plane = Mesh::create(PlaneGeometry::create(14, 14),
                              MeshStandardMaterial::create(
                                      MeshStandardMaterial::Params{}.color(Color(0xffffff)).roughness(1.f)));
    plane->rotation.x = -math::PI / 2;
    plane->receiveShadow = true;
    scene.add(plane);

    auto box = Mesh::create(BoxGeometry::create(1, 1, 1),
                            MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0xff8040))));
    box->position.set(0, 2, 0);
    box->castShadow = true;
    scene.add(box);

    // Up and to the left, out of the camera's view: its shadow lands at (0, 0, 2).
    auto hidden = Mesh::create(BoxGeometry::create(1, 1, 1),
                               MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0x4080ff))));
    hidden->position.set(-6, 6, 2);
    hidden->castShadow = true;
    scene.add(hidden);

    // Toward the light: up and to the -x side, 45 degrees. The box's shadow
    // centre is (2, 0, 0); (-2, 0, 0) is lit.
    auto sun = DirectionalLight::create(Color(0xffffff), 2.5f);
    sun->position.set(-4, 4, 0);
    sun->castShadow = true;
    scene.add(sun);
    scene.add(AmbientLight::create(Color(0xffffff), 0.3f));

    const auto shadowed = pixelOf(Vector3(2, 0, 0), camera);
    const auto lit = pixelOf(Vector3(-2, 0, 0), camera);
    const auto hiddenShadow = pixelOf(Vector3(0, 0, 2), camera);
    const auto hiddenLit = pixelOf(Vector3(-0.8f, 0, 3.2f), camera);

    Report report;
    report.note("probes: shadowed (" + std::to_string(shadowed.x) + "," + std::to_string(shadowed.y) + "), lit (" +
                std::to_string(lit.x) + "," + std::to_string(lit.y) + "), hidden caster's shadow (" +
                std::to_string(hiddenShadow.x) + "," + std::to_string(hiddenShadow.y) + ")");

    struct Step {
        std::string name;
        std::function<void()> apply;
        bool expectShadow;
    };
    const std::vector<Step> steps{
            {"shadows on", [] {}, true},
            {"box castShadow off", [&] { box->castShadow = false; }, false},
            {"box casts again, plane receiveShadow off", [&] {
                 box->castShadow = true;
                 plane->receiveShadow = false;
             },
             false},
            {"plane receives again, shadowMap().enabled off", [&] {
                 plane->receiveShadow = true;
                 renderer.shadowMap().enabled = false;
             },
             false},
            {"shadowMap().enabled on again", [&] { renderer.shadowMap().enabled = true; }, true},
    };

    std::size_t step = 0;
    int frame = 0;
    bool done = false;
    canvas.animate([&] {
        if (done) return;
        if (frame == 0) steps[step].apply();
        renderer.render(scene, camera);
        if (++frame < 8) return;
        frame = 0;
        const auto& s = steps[step];
        Pixels image{renderer.readRGBPixels(), renderer.outputSize().width(), renderer.outputSize().height()};
        report.check(image.valid(), s.name + ": readback is valid");
        if (image.valid()) {
            const auto dark = image.at(shadowed.x, shadowed.y);
            const auto bright = image.at(lit.x, lit.y);
            const int difference = bright.luminance() - dark.luminance();
            if (s.expectShadow) {
                report.check(difference > 40, s.name + ": the shadowed plane " + dark.str() +
                                                      " is darker than the lit plane " + bright.str() + " by " +
                                                      std::to_string(difference));
                const auto hiddenDark = image.at(hiddenShadow.x, hiddenShadow.y);
                const auto hiddenBright = image.at(hiddenLit.x, hiddenLit.y);
                report.check(hiddenBright.luminance() - hiddenDark.luminance() > 40,
                             s.name + ": a caster outside the view shadows the plane: " + hiddenDark.str() +
                                     " against " + hiddenBright.str());
                const auto info = renderer.info();
                report.check(info.shadowCascades == 4 && info.shadowDraws > 0,
                             s.name + ": " + std::to_string(info.shadowCascades) + " cascades, " +
                                     std::to_string(info.shadowDraws) + " caster draws");
            } else {
                report.check(std::abs(difference) <= 6, s.name + ": no shadow, plane " + dark.str() + " against " +
                                                                bright.str());
            }
        }
        if (++step == steps.size()) {
            done = true;
            report.note("status: " + renderer.statusMessage());
            report.publish();
        }
    });
}
