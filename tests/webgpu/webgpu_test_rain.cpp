// Rain on WebGPU (WebGPURain): with no cells and no streaks the picture is
// identical to one without setRain(); a rain cell between the camera and a
// bright object lowers its luminance; streaks around the camera change pixels
// near it; dropping them restores the picture exactly. The temporal resolve
// is off so frames can be compared pixel for pixel.

#include "WebGPUTestPage.hpp"

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/WebGPURenderer.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/scenes/Weather.hpp"

#include <functional>

using namespace threepp;
using namespace webgputest;

namespace {

    constexpr int kWidth = 320;
    constexpr int kHeight = 240;

    int maxDifference(const Pixels& a, const Pixels& b) {
        if (!a.valid() || !b.valid() || a.rgb.size() != b.rgb.size()) return 255;
        int max = 0;
        for (std::size_t i = 0; i < a.rgb.size(); ++i) {
            max = std::max(max, std::abs(static_cast<int>(a.rgb[i]) - static_cast<int>(b.rgb[i])));
        }
        return max;
    }

    int changedPixels(const Pixels& a, const Pixels& b, int threshold) {
        if (!a.valid() || !b.valid() || a.rgb.size() != b.rgb.size()) return 0;
        int changed = 0;
        for (int y = 0; y < a.height; ++y) {
            for (int x = 0; x < a.width; ++x) changed += difference(a.at(x, y), b.at(x, y)) > threshold ? 1 : 0;
        }
        return changed;
    }

}// namespace

int main() {
    Canvas canvas(Canvas::Parameters{}.title("webgpu_test_rain").size(kWidth, kHeight));
    WebGPURenderer renderer(canvas);
    renderer.toneMapping = ToneMapping::None;
    renderer.setClearColor(Color(0x101418));
    renderer.setTemporalAntialiasing(false);
    renderer.setSharpness(0.f);

    Scene scene;
    PerspectiveCamera camera(50, static_cast<float>(kWidth) / kHeight, 0.2f, 2000.f);
    camera.position.set(0, 5, 0);
    camera.lookAt(0, 8, -400);
    camera.updateMatrixWorld();

    // A white box 400 m away, straight ahead, and dark ground below it.
    auto target = Mesh::create(BoxGeometry::create(40, 40, 40),
                               MeshBasicMaterial::create(MeshBasicMaterial::Params{}.color(Color(0xffffff))));
    target->position.set(0, 20, -400);
    scene.add(target);
    auto ground = Mesh::create(PlaneGeometry::create(2000, 2000),
                               MeshStandardMaterial::create(
                                       MeshStandardMaterial::Params{}.color(Color(0x303030)).roughness(1.f)));
    ground->rotation.x = -math::PI / 2;
    scene.add(ground);
    scene.add(AmbientLight::create(Color(0xffffff), 0.6f));
    auto sun = DirectionalLight::create(Color(0xffffff), 1.5f);
    sun->position.set(1, 2, 1);
    scene.add(sun);

    // The weather the rain is filled from, as an application would.
    Weather weather;
    weather.windSpeed = 6.f;
    weather.windTheta = 0.4f;
    WebGPURain rain;

    Report report;
    Pixels baseline, image;
    int frame = 0;
    bool done = false;
    auto read = [&] {
        return Pixels{renderer.readRGBPixels(), renderer.outputSize().width(), renderer.outputSize().height()};
    };
    canvas.animate([&] {
        if (done) return;
        ++frame;
        if (frame == 6) renderer.setRain(WebGPURain{});
        if (frame == 10) {
            // A shower between the camera and the box: 60 mm/h at its centre.
            weather.rain.push_back({{0, 0, -200}, {0, 0, 0}, 60.f, 800.f, 60.f});
            rain.update(weather, 0.0, camera.position);
            rain.liveCount = 0;// the medium alone: the camera stands outside the cell
            renderer.setRain(rain);
        }
        if (frame == 14) {
            // Streaks alone, all of them, around the camera.
            weather.rain.clear();
            rain.update(weather, 1.0, camera.position);
            rain.liveCount = rain.capacity;
            renderer.setRain(rain);
        }
        if (frame == 18) {
            rain.liveCount = 0;
            renderer.setRain(rain);
        }
        renderer.render(scene, camera);

        if (frame == 5) {
            baseline = read();
            report.check(baseline.valid(), "baseline readback is valid");
        } else if (frame == 9) {
            image = read();
            const auto info = renderer.info();
            report.check(maxDifference(baseline, image) == 0,
                         "no cells and no streaks: identical to no rain (max difference " +
                                 std::to_string(maxDifference(baseline, image)) + ")");
            report.check(info.rainCells == 0 && info.rainStreaks == 0, "nothing drawn: " +
                                                                               std::to_string(info.rainCells) +
                                                                               " cells, " +
                                                                               std::to_string(info.rainStreaks) +
                                                                               " streaks");
        } else if (frame == 13) {
            image = read();
            const auto clear = baseline.atFraction(0.5f, 0.5f);
            const auto rainy = image.atFraction(0.5f, 0.5f);
            report.check(clear.luminance() > 230, "the box is bright without rain: " + clear.str());
            report.check(rainy.luminance() < clear.luminance() - 30,
                         "a rain cell in front of the box dims it: " + rainy.str() + " against " + clear.str());
            report.check(renderer.info().rainCells == 1, "one cell marched");
        } else if (frame == 17) {
            image = read();
            const int changed = changedPixels(baseline, image, 2);
            report.check(changed > kWidth * kHeight / 300,
                         "streaks change pixels near the camera: " + std::to_string(changed) + " of " +
                                 std::to_string(kWidth * kHeight));
            report.check(renderer.info().rainStreaks == rain.capacity,
                         "streaks drawn: " + std::to_string(renderer.info().rainStreaks));
            report.check(std::abs(rain.wind.x - 6.f * std::cos(0.4f)) < 1e-4f &&
                                 std::abs(rain.wind.z - 6.f * std::sin(0.4f)) < 1e-4f,
                         "update() takes the wind from the weather");
        } else if (frame == 21) {
            image = read();
            report.check(maxDifference(baseline, image) == 0,
                         "without streaks the picture is the baseline again (max difference " +
                                 std::to_string(maxDifference(baseline, image)) + ")");
            done = true;
            report.note("status: " + renderer.statusMessage());
            report.publish();
        }
    });
}
