// Pixel probes of the material and object subset: a lit PBR sphere, the
// orientation of a 2x2 DataTexture, instance colours, a screen-space sprite at
// its anchored rectangle, FogExp2 on a far object, an environment furnace and
// the orientation of an equirectangular sky. Each stage renders its own scene
// for a few frames and reads the result back.

#include "WebGPUTestPage.hpp"

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/materials/SpriteMaterial.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Sprite.hpp"
#include "threepp/renderers/WebGPURenderer.hpp"
#include "threepp/scenes/FogExp2.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/DataTexture.hpp"

#include <functional>
#include <memory>

using namespace threepp;
using namespace webgputest;

namespace {

    constexpr int kWidth = 320;
    constexpr int kHeight = 240;

    struct Stage {
        std::string name;
        std::shared_ptr<Scene> scene;
        std::shared_ptr<Camera> camera;
        std::function<void(const Pixels&, Report&)> check;
    };

    std::shared_ptr<OrthographicCamera> orthographic() {
        auto camera = OrthographicCamera::create(-1, 1, 1, -1, 0.1f, 10.f);
        camera->position.z = 5;
        return camera;
    }

    Stage pbrStage() {
        auto scene = Scene::create();
        auto sphere = Mesh::create(SphereGeometry::create(1, 64, 32),
                                   MeshStandardMaterial::create(
                                           MeshStandardMaterial::Params{}.color(Color(0xffffff)).roughness(0.5f).metalness(0.f)));
        scene->add(sphere);
        auto sun = DirectionalLight::create(Color(0xffffff), 2.f);
        sun->position.set(5, 0, 2);
        scene->add(sun);
        auto camera = PerspectiveCamera::create(40, static_cast<float>(kWidth) / kHeight, 0.1f, 100.f);
        camera->position.set(0, 0, 4);
        camera->lookAt(0, 0, 0);
        return {"pbr", scene, camera, [](const Pixels& image, Report& report) {
                    const auto lit = image.atFraction(0.65f, 0.5f);
                    const auto unlit = image.atFraction(0.35f, 0.5f);
                    report.check(lit.luminance() > unlit.luminance() + 40,
                                 "pbr: the lit side " + lit.str() + " is brighter than the unlit side " + unlit.str());
                    report.check(lit.luminance() > 60, "pbr: the lit side is lit: " + lit.str());
                }};
    }

    Stage textureStage() {
        auto scene = Scene::create();
        // Row 0 is the first row of data. With three.js's PlaneGeometry uvs it
        // lands at v = 0, the bottom of the plane, as the GL backend shows it.
        std::vector<unsigned char> data{255, 0, 0, 255, 0, 255, 0, 255,// row 0: red, green
                                        0, 0, 255, 255, 255, 255, 255, 255};// row 1: blue, white
        auto texture = DataTexture::create(data, 2, 2);
        texture->magFilter = Filter::Nearest;
        texture->minFilter = Filter::Nearest;
        texture->generateMipmaps = false;
        texture->colorSpace = ColorSpace::sRGB;
        texture->needsUpdate();
        auto material = MeshBasicMaterial::create();
        material->map = texture;
        scene->add(Mesh::create(PlaneGeometry::create(2, 2), material));
        return {"texture", scene, orthographic(), [](const Pixels& image, Report& report) {
                    const std::array<std::pair<const char*, Rgb>, 4> expected{{
                            {"top-left blue", {0, 0, 255}},
                            {"top-right white", {255, 255, 255}},
                            {"bottom-left red", {255, 0, 0}},
                            {"bottom-right green", {0, 255, 0}},
                    }};
                    const std::array<std::pair<float, float>, 4> where{{{0.25f, 0.25f}, {0.75f, 0.25f}, {0.25f, 0.75f}, {0.75f, 0.75f}}};
                    for (std::size_t i = 0; i < 4; ++i) {
                        const auto pixel = image.atFraction(where[i].first, where[i].second);
                        report.check(difference(pixel, expected[i].second) <= 2,
                                     std::string("texture: ") + expected[i].first + " is " + pixel.str());
                    }
                }};
    }

    Stage instanceStage() {
        auto scene = Scene::create();
        auto mesh = InstancedMesh::create(BoxGeometry::create(0.4f, 0.4f, 0.4f),
                                          MeshBasicMaterial::create(MeshBasicMaterial::Params{}.color(Color(0xffffff))), 3);
        const std::array<float, 3> xs{-0.6f, 0.f, 0.6f};
        const std::array<Color, 3> colors{Color(0xff0000), Color(0x00ff00), Color(0x0000ff)};
        for (std::size_t i = 0; i < 3; ++i) {
            Matrix4 matrix;
            matrix.makeTranslation(xs[i], 0, 0);
            mesh->setMatrixAt(i, matrix);
            mesh->setColorAt(i, colors[i]);
        }
        scene->add(mesh);
        return {"instances", scene, orthographic(), [xs](const Pixels& image, Report& report) {
                    const std::array<Rgb, 3> expected{Rgb{255, 0, 0}, Rgb{0, 255, 0}, Rgb{0, 0, 255}};
                    for (std::size_t i = 0; i < 3; ++i) {
                        const auto pixel = image.atFraction((xs[i] + 1.f) / 2.f, 0.5f);
                        report.check(difference(pixel, expected[i]) <= 2,
                                     "instances: instance " + std::to_string(i) + " is " + pixel.str() +
                                             ", expected " + expected[i].str());
                    }
                }};
    }

    Stage spriteStage() {
        auto scene = Scene::create();
        auto sprite = Sprite::create(SpriteMaterial::create(SpriteMaterial::Params{}.color(Color(0x00ff00))));
        sprite->screenSpace = true;
        sprite->screenAnchor.set(1.f, 0.f);// bottom-right corner
        sprite->position.set(-40.f, 30.f, 0.f);
        sprite->scale.set(40.f, 20.f, 1.f);
        scene->add(sprite);
        return {"sprite", scene, orthographic(), [](const Pixels& image, Report& report) {
                    // Centre (280, 30) from the bottom-left, 40 x 20 pixels: rows
                    // 200..220 counted from the top of a 240-pixel image.
                    const Rgb green{0, 255, 0};
                    const auto inside = image.at(280, 210);
                    report.check(difference(inside, green) <= 2, "sprite: inside its rectangle " + inside.str());
                    for (const auto& [x, y]: {std::pair{280, 190}, {280, 228}, {255, 210}, {305, 210}}) {
                        const auto pixel = image.at(x, y);
                        report.check(difference(pixel, green) > 100,
                                     "sprite: outside at (" + std::to_string(x) + "," + std::to_string(y) + ") is " +
                                             pixel.str());
                    }
                }};
    }

    Stage fogStage() {
        auto scene = Scene::create();
        scene->fog = FogExp2(Color(0xff0000), 0.04f);
        auto white = MeshBasicMaterial::create(MeshBasicMaterial::Params{}.color(Color(0xffffff)));
        auto nearBox = Mesh::create(BoxGeometry::create(0.8f, 0.8f, 0.8f), white);
        nearBox->position.set(-0.8f, 0, 0);
        auto farBox = Mesh::create(BoxGeometry::create(10, 10, 10), white);
        farBox->position.set(12, 0, -60);
        scene->add(nearBox);
        scene->add(farBox);
        auto camera = PerspectiveCamera::create(50, static_cast<float>(kWidth) / kHeight, 0.1f, 200.f);
        camera->position.set(0, 0, 5);
        camera->lookAt(0, 0, 0);
        return {"fog", scene, camera, [](const Pixels& image, Report& report) {
                    const auto nearPixel = image.atFraction(0.371f, 0.5f);
                    const auto farPixel = image.atFraction(0.648f, 0.5f);
                    report.check(nearPixel.g > 200 && nearPixel.r > 240,
                                 "fog: the near box stays almost white: " + nearPixel.str());
                    report.check(farPixel.r > 240 && farPixel.g < 40,
                                 "fog: the far box takes the fog colour: " + farPixel.str());
                }};
    }

    // A white, rough, non-metallic sphere in a uniform environment and no
    // lights reflects about all the light it receives: the furnace test of the
    // SH irradiance, the GGX radiance chain and the BRDF table together. The
    // environment is mid grey so that too much energy shows instead of
    // clipping at white; linear 0.5 encodes to 188.
    Stage furnaceStage() {
        auto scene = Scene::create();
        std::vector<float> grey(16 * 8 * 4, 0.5f);
        auto environment = DataTexture::create(grey, 16, 8);
        environment->type = Type::Float;
        environment->mapping = Mapping::EquirectangularReflection;
        environment->needsUpdate();
        scene->environment = environment;
        scene->add(Mesh::create(SphereGeometry::create(1, 64, 32),
                                MeshStandardMaterial::create(
                                        MeshStandardMaterial::Params{}.color(Color(0xffffff)).roughness(1.f).metalness(0.f))));
        auto camera = PerspectiveCamera::create(40, static_cast<float>(kWidth) / kHeight, 0.1f, 100.f);
        camera->position.set(0, 0, 4);
        camera->lookAt(0, 0, 0);
        return {"furnace", scene, camera, [](const Pixels& image, Report& report) {
                    for (const auto& [fx, fy]: {std::pair{0.5f, 0.5f}, {0.4f, 0.45f}, {0.62f, 0.6f}}) {
                        const auto pixel = image.atFraction(fx, fy);
                        report.check(difference(pixel, Rgb{188, 188, 188}) <= 8,
                                     "furnace: the sphere reflects what it receives " + pixel.str() +
                                             ", expected (188,188,188) within 8");
                    }
                }};
    }

    // An equirectangular sky, green below the horizon and blue above: v = 0
    // is the nadir, as three.js maps it.
    Stage skyStage() {
        auto scene = Scene::create();
        std::vector<float> data(8 * 8 * 4, 0.f);
        for (int y = 0; y < 8; ++y) {
            for (int x = 0; x < 8; ++x) {
                auto* texel = &data[(y * 8 + x) * 4];
                texel[y < 4 ? 1 : 2] = 1.f;
                texel[3] = 1.f;
            }
        }
        auto sky = DataTexture::create(data, 8, 8);
        sky->type = Type::Float;
        sky->mapping = Mapping::EquirectangularReflection;
        sky->needsUpdate();
        scene->background = Background(std::static_pointer_cast<Texture>(sky));
        auto camera = PerspectiveCamera::create(90, static_cast<float>(kWidth) / kHeight, 0.1f, 100.f);
        camera->position.set(0, 0, 0);
        camera->lookAt(0, 0, -1);
        return {"sky", scene, camera, [](const Pixels& image, Report& report) {
                    const auto top = image.atFraction(0.5f, 0.15f);
                    const auto bottom = image.atFraction(0.5f, 0.85f);
                    report.check(difference(top, Rgb{0, 0, 255}) <= 2, "sky: blue above the horizon " + top.str());
                    report.check(difference(bottom, Rgb{0, 255, 0}) <= 2, "sky: green below the horizon " + bottom.str());
                }};
    }

}// namespace

int main() {
    Canvas canvas(Canvas::Parameters{}.title("webgpu_test_materials").size(kWidth, kHeight));
    WebGPURenderer renderer(canvas);
    renderer.toneMapping = ToneMapping::None;
    renderer.setClearColor(Color(0x000000));

    std::vector<Stage> stages{pbrStage(), textureStage(), instanceStage(), spriteStage(), fogStage(),
                              furnaceStage(), skyStage()};
    Report report;
    std::size_t stage = 0;
    int frame = 0;
    bool done = false;
    canvas.animate([&] {
        if (done) return;
        auto& current = stages[stage];
        renderer.render(*current.scene, *current.camera);
        if (++frame < 3) return;
        Pixels image{renderer.readRGBPixels(), renderer.outputSize().width(), renderer.outputSize().height()};
        report.check(image.valid(), current.name + ": readback is valid");
        if (image.valid()) current.check(image, report);
        frame = 0;
        if (++stage == stages.size()) {
            done = true;
            report.note("status: " + renderer.statusMessage());
            report.publish();
        }
    });
}
