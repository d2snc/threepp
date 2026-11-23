#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/WebGPURenderer.hpp"
#include "threepp/scenes/Scene.hpp"

#include <iostream>

using namespace threepp;

int main() {
    Canvas canvas(Canvas::Parameters{}.title("threepp WebGPU").size(960, 540));
    WebGPURenderer renderer(canvas);
    renderer.toneMapping = ToneMapping::ACESFilmic;
    renderer.setClearColor(Color(0x87a9c8));

    Scene scene;
    PerspectiveCamera camera(55, canvas.aspect(), 0.1f, 100.f);
    camera.position.set(3.f, 2.f, 4.f);
    camera.lookAt(0.f, 0.f, 0.f);

    auto material = MeshStandardMaterial::create(
            MeshStandardMaterial::Params{}.color(Color(0xe6a84a)).roughness(0.35f).metalness(0.1f));
    auto cube = Mesh::create(BoxGeometry::create(), material);
    scene.add(cube);
    renderer.setObjectInstanceId(*cube, 42);

    canvas.onWindowResize([&](WindowSize size) {
        camera.aspect = size.aspect();
        camera.updateProjectionMatrix();
        renderer.setSize(size);
    });

    canvas.animate([&] {
        cube->rotation.y += 0.01f;
        cube->rotation.x += 0.003f;
        renderer.render(scene, camera);
    });
}
