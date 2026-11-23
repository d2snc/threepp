// Streaming: every frame replaces the drawn mesh with a new geometry, material
// and texture, as GeoScene replaces terrain tiles. The renderer's caches and
// the sensor BVH set must drop what left the scene instead of growing with
// every object ever drawn, and the current object must still draw correctly.

#include "WebGPUTestPage.hpp"

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/WebGPURenderer.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/DataTexture.hpp"

using namespace threepp;
using namespace webgputest;

int main() {
    Canvas canvas(Canvas::Parameters{}.title("webgpu_test_cache").size(160, 120));
    WebGPURenderer renderer(canvas);
    renderer.toneMapping = ToneMapping::None;
    renderer.setClearColor(Color(0x000000));

    Scene scene;
    OrthographicCamera camera(-1, 1, 1, -1, 0.1f, 10.f);
    camera.position.z = 5;

    constexpr int kFrames = 900;
    std::shared_ptr<Mesh> current;
    std::size_t peakGeometries = 0, peakTextures = 0, peakSensorGeometries = 0;
    int frame = 0;
    bool done = false;
    canvas.animate([&] {
        if (done) return;
        if (current) scene.remove(*current);
        const auto shade = static_cast<unsigned char>(64 + frame % 128);
        auto texture = DataTexture::create(std::vector<unsigned char>{shade, 255, 0, 255}, 1, 1);
        texture->colorSpace = ColorSpace::sRGB;
        texture->needsUpdate();
        auto material = MeshBasicMaterial::create();
        material->map = texture;
        current = Mesh::create(PlaneGeometry::create(1, 1), material);
        scene.add(current);
        renderer.render(scene, camera);

        const auto info = renderer.info();
        peakGeometries = std::max(peakGeometries, info.geometries);
        peakTextures = std::max(peakTextures, info.textures);
        peakSensorGeometries = std::max(peakSensorGeometries, info.sensorGeometries);
        if (++frame < kFrames) return;
        done = true;

        Report report;
        // Entries unused for 300 frames are swept every 60 frames: at most
        // about 360 survive, against 900 objects drawn.
        report.check(peakGeometries <= 400, "geometry cache peaked at " + std::to_string(peakGeometries) + " entries");
        report.check(peakTextures <= 400, "texture cache peaked at " + std::to_string(peakTextures) + " entries");
        report.check(peakSensorGeometries <= 200,
                     "sensor BVH set peaked at " + std::to_string(peakSensorGeometries) + " geometries");
        report.check(info.drawCalls == 1, "one draw in the last frame (" + std::to_string(info.drawCalls) + ")");
        Pixels image{renderer.readRGBPixels(), renderer.outputSize().width(), renderer.outputSize().height()};
        report.check(image.valid(), "readback is valid");
        if (image.valid()) {
            const Rgb expected{shade, 255, 0};
            const auto pixel = image.atFraction(0.5f, 0.5f);
            report.check(difference(pixel, expected) <= 2,
                         "the last object draws its own texture: " + pixel.str() + ", expected " + expected.str());
        }
        report.note("sensor arena " + std::to_string(info.sensorArenaBytes / 1024) + " KiB");
        report.publish();
    });
}
