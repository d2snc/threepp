// Visual check of what the WebGPU backend draws: textured PBR spheres in a
// roughness (left to right) by metalness (bottom to top) grid, a basic-material
// box, an InstancedMesh with per-instance colours, a world sprite, a TextSprite
// label, a screen-space panel in the bottom-right corner, a sun plus an
// environment from a generated equirectangular sky, and FogExp2. Drag to orbit.

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/controls/OrbitControls.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/loaders/FontLoader.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/materials/SpriteMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Sprite.hpp"
#include "threepp/objects/TextSprite.hpp"
#include "threepp/renderers/WebGPURenderer.hpp"
#include "threepp/scenes/FogExp2.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <emscripten.h>

#include <algorithm>
#include <cmath>
#include <vector>

using namespace threepp;

namespace {

    // The harness reads these to check that frames are produced and that the
    // camera follows a mouse drag (tests/webgpu/run_browser_tests.py).
    EM_JS(void, publishState, (int frames, double x, double y, double z, int keys, int width, int height), {
        window.__threeppSmoke = {frames: frames, camera: [x, y, z], keys: keys, output: [width, height]};
    });

    // A sky gradient with a bright sun disc, as float RGB. Row 0 is the nadir:
    // equirectangular textures put v = 0 at the bottom, as three.js does.
    std::shared_ptr<DataTexture> makeSky(const Vector3& sunDirection) {
        constexpr unsigned width = 256, height = 128;
        std::vector<float> data(static_cast<std::size_t>(width) * height * 4u);
        for (unsigned y = 0; y < height; ++y) {
            const float latitude = (static_cast<float>(y) + 0.5f) / height * math::PI - math::PI / 2;
            for (unsigned x = 0; x < width; ++x) {
                const float longitude = (static_cast<float>(x) + 0.5f) / width * 2 * math::PI - math::PI;
                const Vector3 dir(std::cos(latitude) * std::cos(longitude), std::sin(latitude),
                                  std::cos(latitude) * std::sin(longitude));
                const float up = std::max(0.f, dir.y);
                Color c = dir.y >= 0 ? Color(0.25f + 0.2f * (1 - up), 0.45f + 0.2f * (1 - up), 0.9f)
                                     : Color(0.18f, 0.16f, 0.14f);
                const float sun = std::pow(std::max(0.f, dir.dot(sunDirection)), 900.f) * 40.f;
                auto* out = &data[(static_cast<std::size_t>(y) * width + x) * 4u];
                out[0] = c.r + sun;
                out[1] = c.g + sun * 0.95f;
                out[2] = c.b + sun * 0.85f;
                out[3] = 1.f;
            }
        }
        auto texture = DataTexture::create(data, width, height);
        texture->type = Type::Float;
        texture->mapping = Mapping::EquirectangularReflection;
        texture->needsUpdate();
        return texture;
    }

    std::shared_ptr<DataTexture> makeChecker() {
        constexpr unsigned size = 64;
        std::vector<unsigned char> data(size * size * 4u);
        for (unsigned y = 0; y < size; ++y) {
            for (unsigned x = 0; x < size; ++x) {
                const bool light = ((x / 8) + (y / 8)) % 2 == 0;
                auto* out = &data[(y * size + x) * 4u];
                out[0] = light ? 235 : 150;
                out[1] = light ? 225 : 110;
                out[2] = light ? 200 : 80;
                out[3] = 255;
            }
        }
        auto texture = DataTexture::create(data, size, size);
        texture->colorSpace = ColorSpace::sRGB;
        texture->wrapS = texture->wrapT = TextureWrapping::Repeat;
        texture->repeat.set(4, 2);
        texture->needsUpdate();
        return texture;
    }

    std::shared_ptr<DataTexture> makeDisc() {
        constexpr unsigned size = 64;
        std::vector<unsigned char> data(size * size * 4u);
        for (unsigned y = 0; y < size; ++y) {
            for (unsigned x = 0; x < size; ++x) {
                const float dx = (static_cast<float>(x) + 0.5f) / size - 0.5f;
                const float dy = (static_cast<float>(y) + 0.5f) / size - 0.5f;
                const float r = std::sqrt(dx * dx + dy * dy) * 2.f;
                auto* out = &data[(y * size + x) * 4u];
                out[0] = 255;
                out[1] = 210;
                out[2] = 90;
                out[3] = static_cast<unsigned char>(std::clamp(1.f - r, 0.f, 1.f) * 255.f);
            }
        }
        auto texture = DataTexture::create(data, size, size);
        texture->colorSpace = ColorSpace::sRGB;
        texture->needsUpdate();
        return texture;
    }

}// namespace

int main() {
    Canvas canvas(Canvas::Parameters{}.title("threepp WebGPU").size(960, 540));
    WebGPURenderer renderer(canvas);
    renderer.toneMapping = ToneMapping::ACESFilmic;
    renderer.setClearColor(Color(0x87a9c8));

    auto scene = Scene::create();
    const Vector3 sunDirection = Vector3(0.6f, 0.55f, 0.4f).normalize();
    auto sky = makeSky(sunDirection);
    scene->background = Background(std::static_pointer_cast<Texture>(sky));
    scene->environment = sky;
    scene->fog = FogExp2(Color(0x9fb4c6), 0.02f);

    PerspectiveCamera camera(50, canvas.aspect(), 0.1f, 200.f);
    camera.position.set(0.f, 3.5f, 11.f);
    OrbitControls controls{camera, canvas};
    controls.target.set(0.f, 1.2f, 0.f);
    controls.update();

    auto sun = DirectionalLight::create(Color(0xfff2dd), 2.5f);
    sun->position.copy(sunDirection).multiplyScalar(20.f);
    scene->add(sun);
    scene->add(AmbientLight::create(Color(0xffffff), 0.15f));

    auto checker = makeChecker();
    auto sphereGeometry = SphereGeometry::create(0.42f, 48, 24);
    constexpr int columns = 5, rows = 4;
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            auto material = MeshStandardMaterial::create();
            material->map = checker;
            material->roughness = static_cast<float>(column) / (columns - 1);
            material->metalness = static_cast<float>(row) / (rows - 1);
            auto sphere = Mesh::create(sphereGeometry, material);
            sphere->position.set((static_cast<float>(column) - 2.f) * 1.1f, 0.5f + static_cast<float>(row) * 1.0f, 0.f);
            scene->add(sphere);
        }
    }

    auto ground = Mesh::create(PlaneGeometry::create(40, 40),
                               MeshStandardMaterial::create(MeshStandardMaterial::Params{}.color(Color(0x708060)).roughness(0.9f)));
    ground->rotation.x = -math::PI / 2;
    scene->add(ground);

    auto basicBox = Mesh::create(BoxGeometry::create(0.8f, 0.8f, 0.8f),
                                 MeshBasicMaterial::create(MeshBasicMaterial::Params{}.color(Color(0xe0457b))));
    basicBox->position.set(4.2f, 0.4f, 1.5f);
    scene->add(basicBox);

    constexpr int instanceCount = 12;
    auto instances = InstancedMesh::create(BoxGeometry::create(0.35f, 0.35f, 0.35f),
                                           MeshStandardMaterial::create(MeshStandardMaterial::Params{}.roughness(0.4f)),
                                           instanceCount);
    for (int i = 0; i < instanceCount; ++i) {
        const float angle = static_cast<float>(i) / instanceCount * 2.f * math::PI;
        Matrix4 matrix;
        matrix.makeTranslation(2.f * std::cos(angle), 0.2f, 3.2f + 0.8f * std::sin(angle));
        instances->setMatrixAt(i, matrix);
        Color color;
        color.setHSL(static_cast<float>(i) / instanceCount, 0.8f, 0.5f);
        instances->setColorAt(i, color);
    }
    scene->add(instances);

    auto disc = Sprite::create(SpriteMaterial::create(SpriteMaterial::Params{}.map(makeDisc())));
    disc->position.set(-4.2f, 3.2f, 0.5f);
    disc->scale.set(1.2f, 1.2f, 1.f);
    scene->add(disc);

    FontLoader fontLoader;
    auto label = TextSprite::create(fontLoader.defaultFont(), 0.45f);
    label->setText("threepp WebGPU");
    label->setColor(Color(0xffffff));
    label->position.set(0.f, 4.6f, 0.f);
    scene->add(label);

    auto panel = Sprite::create(SpriteMaterial::create(
            SpriteMaterial::Params{}.color(Color(0x2a7fd4)).opacity(0.85f)));
    panel->screenSpace = true;
    panel->screenAnchor.set(1.f, 0.f);
    panel->center.set(1.f, 0.f);
    panel->position.set(-16.f, 16.f, 0.f);
    panel->scale.set(180.f, 60.f, 1.f);
    scene->add(panel);

    int keys = 0;
    canvas.onKeyPressed([&](const KeyEvent&) { ++keys; });
    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer.setSize(size);
    });

    int frames = 0;
    canvas.animate([&] {
        instances->rotation.y += 0.004f;
        renderer.render(*scene, camera);
        const auto output = renderer.outputSize();
        publishState(++frames, camera.position.x, camera.position.y, camera.position.z, keys, output.width(),
                     output.height());
    });
}
