// The SensorRayTracer side of WebGPURenderer, as MarineRadar and ImagingSonar
// use it: rays find the nearest surface with its distance, face normal and
// instance id (InstancedMesh instances included), miss with id -1, respect the
// range limits, four scans can be in flight, and the traced scene follows
// objects leaving it.

#include "WebGPUTestPage.hpp"

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/WebGPURenderer.hpp"
#include "threepp/scenes/Scene.hpp"

#include <cmath>

using namespace threepp;
using namespace webgputest;

namespace {

    std::string describe(const LidarReturn& hit) {
        return "id " + std::to_string(hit.hitInstanceId) + ", distance " + std::to_string(hit.distance) +
               ", normal (" + std::to_string(hit.normal.x) + "," + std::to_string(hit.normal.y) + "," +
               std::to_string(hit.normal.z) + ")";
    }

    LidarBeam beam(float x, float y, float z) {
        return {Vector3(0, 0, 0), Vector3(x, y, z).normalize()};
    }

}// namespace

int main() {
    Canvas canvas(Canvas::Parameters{}.title("webgpu_test_sensors").size(160, 120));
    WebGPURenderer renderer(canvas);

    Scene scene;
    PerspectiveCamera camera(60, canvas.aspect(), 0.1f, 100.f);
    auto material = MeshBasicMaterial::create();
    auto box = BoxGeometry::create(1, 1, 1);
    auto front = Mesh::create(box, material);
    front->position.set(0, 0, -10);
    auto back = Mesh::create(box, material);
    back->position.set(0, 0, -20);
    auto unlabelled = Mesh::create(box, material);
    unlabelled->position.set(0, 5, -10);
    auto instances = InstancedMesh::create(box, material, 2);
    Matrix4 matrix;
    instances->setMatrixAt(0, matrix.makeTranslation(5, 0, -10));
    instances->setMatrixAt(1, matrix.makeTranslation(-5, 0, -10));
    scene.add(front);
    scene.add(back);
    scene.add(unlabelled);
    scene.add(instances);
    renderer.setObjectInstanceId(*front, 7);
    renderer.setObjectInstanceId(*back, 8);
    renderer.setObjectInstanceId(*instances, 9);

    const float diagonal = 9.5f * std::sqrt(1.25f);
    LidarParams params;
    params.maxRange = 100.f;
    const std::vector<LidarBeam> beams{beam(0, 0, -1), beam(5, 0, -10), beam(-5, 0, -10), beam(0, 5, -10),
                                       beam(1, 0, 0)};

    Report report;
    int frame = 0;
    int stage = 0;
    std::array<int, 4> handles{};
    bool done = false;
    canvas.animate([&] {
        if (done) return;
        renderer.render(scene, camera);
        if (++frame < 3) return;

        if (stage == 0) {
            for (auto& handle: handles) handle = renderer.scanLidarBegin(beams, params);
            bool all = true;
            for (const auto handle: handles) all = all && handle != SensorRayTracer::kNoScan;
            report.check(all, "four scans can be in flight at once");
            report.check(renderer.scanLidarBegin(beams, params) == SensorRayTracer::kNoScan,
                         "a fifth scan is refused while four are in flight");
            stage = 1;
            return;
        }
        if (stage == 1) {
            bool ready = true;
            for (const auto handle: handles) ready = ready && renderer.scanLidarReady(handle);
            if (!ready) {
                if (frame > 400) {
                    report.check(false, "scans did not complete within 400 frames");
                    report.publish();
                    done = true;
                }
                return;
            }
            std::vector<LidarReturn> hits;
            for (std::size_t i = 0; i < handles.size(); ++i) {
                report.check(renderer.scanLidarCollect(handles[i], hits) && hits.size() == beams.size(),
                             "scan " + std::to_string(i) + " collected " + std::to_string(hits.size()) + " returns");
            }
            if (hits.size() == beams.size()) {
                auto near = [](float a, float b) { return std::abs(a - b) < 1e-3f; };
                report.check(hits[0].hitInstanceId == 7 && near(hits[0].distance, 9.5f) && near(hits[0].normal.z, 1.f),
                             "the front box, not the one behind it: " + describe(hits[0]));
                report.check(hits[1].hitInstanceId == 9 && near(hits[1].distance, diagonal),
                             "instance 0 of the InstancedMesh: " + describe(hits[1]));
                report.check(hits[2].hitInstanceId == 9 && near(hits[2].distance, diagonal),
                             "instance 1 of the InstancedMesh: " + describe(hits[2]));
                report.check(hits[3].hitInstanceId == 0 && near(hits[3].distance, diagonal),
                             "an unlabelled object reports id 0: " + describe(hits[3]));
                report.check(hits[4].hitInstanceId == -1 && hits[4].returnNo == 0, "a miss reports -1: " + describe(hits[4]));
            }
            // Blocking form, with a range that stops short of the front box.
            LidarParams shortRange;
            shortRange.maxRange = 5.f;
            std::vector<LidarReturn> shortHits;
            renderer.scanLidar({beam(0, 0, -1)}, shortHits, shortRange);
            report.check(shortHits.size() == 1 && shortHits[0].hitInstanceId == -1,
                         "maxRange 5 m does not reach the box at 9.5 m: " +
                                 (shortHits.empty() ? std::string("no return") : describe(shortHits[0])));
            scene.remove(*front);
            stage = 2;
            frame = 0;
            return;
        }
        std::vector<LidarReturn> hits;
        renderer.scanLidar({beam(0, 0, -1)}, hits, params);
        report.check(hits.size() == 1 && hits[0].hitInstanceId == 8 && std::abs(hits[0].distance - 19.5f) < 1e-3f,
                     "with the front box removed the ray reaches the back one: " +
                             (hits.empty() ? std::string("no return") : describe(hits[0])));
        report.note("status: " + renderer.statusMessage());
        report.publish();
        done = true;
    });
}
