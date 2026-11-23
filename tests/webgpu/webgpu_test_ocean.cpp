// Three-cascade WebGPU ocean: compute Phillips/JONSWAP spectra, evolve and
// Stockham-IFFT them, displace an ordinary grid in place, and asynchronously
// mirror the same spatial fields into DisplacedMesh::sampleHeight().

#include "WebGPUTestPage.hpp"

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/DisplacedMesh.hpp"
#include "threepp/renderers/WebGPURenderer.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <cmath>

using namespace threepp;
using namespace webgputest;

int main() {
    Canvas canvas(Canvas::Parameters{}.title("webgpu_test_ocean").size(320, 240));
    WebGPURenderer renderer(canvas);
    renderer.toneMapping = ToneMapping::None;
    renderer.setTemporalAntialiasing(false);
    renderer.setClearColor(Color(0x102030));

    Scene scene;
    scene.add(AmbientLight::create(Color::white, 1.2f));
    auto sun = DirectionalLight::create(Color::white, 2.f);
    sun->position.set(8, 12, 5);
    scene.add(sun);

    auto geometry = PlaneGeometry::create(20, 20, 64, 64);
    geometry->rotateX(-math::PI / 2.f);
    auto material = MeshPhysicalMaterial::create(
            MeshPhysicalMaterial::Params{}
                    .color(Color::white)
                    .roughness(0.08f)
                    .metalness(0.f)
                    .ior(1.33f)
                    .transmission(1.f)
                    .thickness(2.f)
                    .attenuationColor(Color(0.10f, 0.45f, 0.55f))
                    .attenuationDistance(3.f));
    auto ocean = DisplacedMesh::create(geometry, material);
    ocean->gridWidth = ocean->gridDepth = 65;
    ocean->warp.halfRange = 10.f;
    ocean->params.tileSize0 = 64.f;
    ocean->params.tileSize1 = 16.f;
    ocean->params.tileSize2 = 4.f;
    ocean->params.textureSize0 = ocean->params.textureSize1 = ocean->params.textureSize2 = 64;
    ocean->params.windSpeed = 9.6f;
    ocean->params.windTheta = 0.5f;
    ocean->params.fetch = 8000.f;
    ocean->params.choppiness = 0.6f;
    ocean->wakeField.resolution = 64;
    ocean->wakeField.patches = 1;
    ocean->wakeField.rippleResolution = 64;
    ocean->wakePatches[0].centerX = 0.f;
    ocean->wakePatches[0].centerZ = 0.f;
    ocean->wakePatches[0].size = 20.f;
    ocean->wakePatches[0].rippleSize = 20.f;
    scene.add(ocean);

    PerspectiveCamera camera(50, canvas.aspect(), 0.1f, 100.f);
    camera.position.set(12, 9, 13);
    camera.lookAt(0, 0, 0);

    // Opt in before the first GPU frame, as the USV hydrostatics does.
    static_cast<void>(ocean->sampleHeight(0.f, 0.f));
    Report report;
    int frame = 0;
    float heightAtZero = 0.f;
    Rgb wakeBaseline;
    Pixels wakeBaselinePixels;
    bool done = false;
    canvas.animate([&] {
        if (done) return;
        ++frame;
        ocean->clearWakeSources();
        if (frame > 20) {
            DisplacedMesh::WakeSource source;
            source.x0 = source.x1 = 0.f;
            source.z0 = source.z1 = 0.f;
            source.radius = 4.f;
            source.foam = 1.f;
            source.aeration = 0.8f;
            ocean->addWakeSource(source);
        }
        renderer.setSimTime(frame <= 20 ? 0.0 : double(frame - 20) / 30.0);
        renderer.render(scene, camera);

        if (frame == 20) {
            const auto info = renderer.info();
            report.check(info.oceans == 1, "one displaced ocean is live");
            report.check(info.oceanCascades == 3, "three FFT cascades are live");
            report.check(info.oceanReadbacks > 0, "at least one height-field readback completed");
            report.check(info.oceanWakePatches == 1 && info.oceanWakeSteps > 0,
                         "one persistent producer-wake patch is stepping");
            bool allFields = true;
            for (const auto& field: ocean->heightFields) {
                allFields = allFields && field.dim == 64 && field.data.size() == 64u * 64u * 2u &&
                            field.disp.size() == 64u * 64u * 2u;
            }
            report.check(allFields, "all three 64x64 height and displacement mirrors are populated");
            heightAtZero = ocean->sampleHeight(1.3f, -0.7f);
            float amplitude = 0.f;
            for (int z = -4; z <= 4; ++z) {
                for (int x = -4; x <= 4; ++x) {
                    amplitude = std::max(amplitude, std::abs(ocean->sampleHeight(float(x), float(z))));
                }
            }
            report.check(std::isfinite(amplitude) && amplitude > 0.01f && amplitude < 8.f,
                         "the mirrored sea has a finite non-zero amplitude: " + std::to_string(amplitude) + " m");
            const Pixels pixels{renderer.readRGBPixels(), 320, 240};
            wakeBaselinePixels = pixels;
            report.check(pixels.valid(), "the displaced ocean frame reads back");
            if (pixels.valid()) {
                const auto centre = pixels.at(160, 150);
                wakeBaseline = centre;
                report.check(difference(centre, Rgb{0x10, 0x20, 0x30}) > 8,
                             "the ocean covers the lower centre of the image: " + centre.str());
            }
        } else if (frame == 44) {
            const float moved = ocean->sampleHeight(1.3f, -0.7f);
            report.check(std::isfinite(moved) && std::abs(moved - heightAtZero) > 1e-3f,
                         "the evolved field differs from t=0 by " + std::to_string(std::abs(moved - heightAtZero)) + " m");
            const Pixels pixels{renderer.readRGBPixels(), 320, 240};
            if (pixels.valid() && wakeBaselinePixels.valid()) {
                const auto wakePixel = pixels.at(160, 150);
                int brightestIncrease = -255;
                for (int y = 70; y < 230; ++y) {
                    for (int x = 20; x < 300; ++x) {
                        brightestIncrease = std::max(brightestIncrease,
                                pixels.at(x, y).luminance() - wakeBaselinePixels.at(x, y).luminance());
                    }
                }
                report.check(brightestIncrease > 8,
                             "foam/aeration alter the persistent wake (maximum luminance increase " +
                                     std::to_string(brightestIncrease) + ", centre " + wakeBaseline.str() + " -> " +
                                     wakePixel.str() + ")");
            }
            report.note("status: " + renderer.statusMessage());
            done = true;
            report.publish();
        }
    });
}
