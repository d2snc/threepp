// The SensorRayTracer side of WebGPURenderer, as MarineRadar and ImagingSonar
// use it: rays find the nearest surface with its distance, face normal and
// instance id (InstancedMesh instances included), miss with id -1, respect the
// range limits, four scans can be in flight, and the traced scene follows
// objects leaving it.

#include "WebGPUTestPage.hpp"

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/geometries/BoxGeometry.hpp"
#include "threepp/geometries/PlaneGeometry.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/math/MathUtils.hpp"
#include "threepp/math/Ray.hpp"
#include "threepp/objects/DisplacedMesh.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/WebGPURenderer.hpp"
#include "threepp/scenes/Scene.hpp"

#include <cmath>
#include <random>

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

    void compareBruteForce(WebGPURenderer& renderer, Scene& scene, PerspectiveCamera& camera,
                           const std::shared_ptr<BoxGeometry>& box, const std::shared_ptr<Material>& material,
                           Report& report) {
        std::mt19937 rng(0x8098u);
        std::uniform_real_distribution<float> unit(-1.f, 1.f);
        std::vector<LidarBeam> rays;
        struct Triangle {
            Vector3 a, b, c;
            int id;
        };
        std::vector<Triangle> triangles;
        const auto* pos = box->getAttribute<float>("position");
        const auto* index = box->getIndex();
        for (unsigned row = 0; row < 2; ++row) {
            auto batch = InstancedMesh::create(box, material, 4);
            const int id = 201 + static_cast<int>(row);
            renderer.setObjectInstanceId(*batch, id);
            for (unsigned k = 0; k < 4; ++k) {
                const Vector3 centre((float(k) - 1.5f) * 3.f, 1.8f * unit(rng), -8.f - 6.f * float(row));
                auto rotation = Quaternion().setFromAxisAngle(Vector3(1, 2, 3).normalize(), unit(rng) * math::PI);
                const auto world = Matrix4().compose(centre, rotation, Vector3(1.5f, 0.7f, 2.1f));
                batch->setMatrixAt(k, world);
                auto vertex = [&](std::size_t i) {
                    const auto p = index->getX(i);
                    return Vector3(pos->getX(p), pos->getY(p), pos->getZ(p)).applyMatrix4(world);
                };
                for (std::size_t i = 0; i < index->count(); i += 3) {
                    triangles.push_back({vertex(i), vertex(i + 1), vertex(i + 2), id});
                }
                for (unsigned i = 0; i < 64; ++i) {
                    const Vector3 origin(unit(rng), unit(rng), unit(rng));
                    const Vector3 target = Vector3(centre).add(Vector3(unit(rng), unit(rng), unit(rng)));
                    rays.push_back({origin, Vector3(target).sub(origin).normalize()});
                }
            }
            scene.add(batch);
        }
        renderer.render(scene, camera);
        std::vector<LidarReturn> hits;
        renderer.scanLidar(rays, hits);
        report.check(hits.size() == rays.size(), "all randomized BVH rays returned");
        if (hits.size() != rays.size()) return;
        float worstError = 0.f;
        unsigned mismatches = 0, found = 0;
        for (std::size_t i = 0; i < rays.size(); ++i) {
            const Ray ray(rays[i].origin, rays[i].direction);
            float nearest = 100.f;
            int id = -1;
            Vector3 point;
            for (const auto& t: triangles) {
                if (!ray.intersectTriangle(t.a, t.b, t.c, false, point)) continue;
                const float distance = point.distanceTo(ray.origin);
                if (distance < nearest) {
                    nearest = distance;
                    id = t.id;
                }
            }
            mismatches += hits[i].hitInstanceId != id;
            if (id >= 0) {
                ++found;
                worstError = std::max(worstError, std::abs(hits[i].distance - nearest));
            }
        }
        report.check(mismatches == 0 && found > 0 && found < rays.size() && worstError <= 1e-4f,
                     "BVH vs brute force across " + std::to_string(rays.size()) + " randomized rays: " +
                             std::to_string(found) + " hits, " + std::to_string(mismatches) +
                             " incorrect ids, max error " + std::to_string(worstError) + " m");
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
    auto oceanGeometry = PlaneGeometry::create(8, 8, 2, 2);
    oceanGeometry->rotateX(-math::PI / 2.f);
    auto ocean = DisplacedMesh::create(oceanGeometry, material);
    ocean->position.y = -2.f;
    ocean->gridWidth = ocean->gridDepth = 3;
    ocean->warp.halfRange = 4.f;
    ocean->params.tileSize0 = 8.f;
    ocean->params.tileSize1 = ocean->params.tileSize2 = 0.f;
    ocean->params.textureSize0 = 8;
    ocean->externalCascades[0].dim = 8;
    ocean->externalCascades[0].height.assign(8u * 8u * 2u, 0.f);
    ocean->externalCascades[0].disp.assign(8u * 8u * 2u, 0.f);
    for (std::size_t i = 0; i < ocean->externalCascades[0].height.size(); i += 2u) {
        // Raw IFFT fields divide by tile size: 4 / 8 = a +0.5 m surface.
        ocean->externalCascades[0].height[i] = 4.f;
    }
    ocean->wakeField.resolution = 32;
    ocean->wakeField.patches = 1;
    ocean->wakeField.rippleResolution = 32;
    ocean->wakePatches[0].centerX = ocean->wakePatches[0].centerZ = 0.f;
    ocean->wakePatches[0].size = ocean->wakePatches[0].rippleSize = 8.f;
    scene.add(ocean);
    renderer.setObjectInstanceId(*front, 7);
    renderer.setObjectInstanceId(*back, 8);
    renderer.setObjectInstanceId(*instances, 9);
    renderer.setObjectInstanceId(*ocean, 42);

    const float diagonal = 9.5f * std::sqrt(1.25f);
    LidarParams params;
    params.maxRange = 100.f;
    const std::vector<LidarBeam> beams{beam(0, 0, -1), beam(5, 0, -10), beam(-5, 0, -10), beam(0, 5, -10),
                                       beam(1, 0, 0), beam(0, -1, 0)};

    Report report;
    int frame = 0;
    int stage = 0;
    double simTime = 0;
    std::array<int, 4> handles{};
    bool done = false;
    canvas.animate([&] {
        if (done) return;
        ocean->clearWakeSources();
        DisplacedMesh::WakeSource pressure;
        pressure.x0 = -1.f;
        pressure.x1 = 0.f;
        pressure.radius = 1.f;
        pressure.push = 5.0e5f;
        pressure.patch = 0;
        ocean->addWakeSource(pressure);
        simTime += 1.0 / 30.0;
        renderer.setSimTime(simTime);
        renderer.render(scene, camera);
        if (++frame < 8) return;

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
                report.check(hits[5].hitInstanceId == 42 && hits[5].distance > 1.51f && hits[5].distance < 2.5f &&
                                     hits[5].normal.y > 0.8f,
                             "the procedural FFT ocean includes its producer-wake height: " + describe(hits[5]));
            }
            // Blocking form, with a range that stops short of the front box.
            LidarParams shortRange;
            shortRange.maxRange = 5.f;
            std::vector<LidarReturn> shortHits;
            renderer.scanLidar({beam(0, 0, -1)}, shortHits, shortRange);
            report.check(shortHits.size() == 1 && shortHits[0].hitInstanceId == -1,
                         "maxRange 5 m does not reach the box at 9.5 m: " +
                                 (shortHits.empty() ? std::string("no return") : describe(shortHits[0])));
            front->position.z = -14.f;
            stage = 2;
            frame = 0;
            return;
        }
        std::vector<LidarReturn> hits;
        if (stage == 2) {
            renderer.scanLidar({beam(0, 0, -1)}, hits, params);
            report.check(hits.size() == 1 && hits[0].hitInstanceId == 7 && std::abs(hits[0].distance - 13.5f) < 1e-4f,
                         "the TLAS is refitted after moving the front box: " +
                                 (hits.empty() ? std::string("no return") : describe(hits[0])));
            scene.remove(*front);
            stage = 3;
            return;
        }
        if (stage == 3) {
            renderer.scanLidar({beam(0, 0, -1)}, hits, params);
            report.check(hits.size() == 1 && hits[0].hitInstanceId == 8 && std::abs(hits[0].distance - 19.5f) < 1e-4f,
                         "with the front box removed the ray reaches the back one: " +
                                 (hits.empty() ? std::string("no return") : describe(hits[0])));
            scene.remove(*back);
            scene.remove(*unlabelled);
            scene.remove(*instances);
            ocean->wakePatches[0].size = 0.f;
            stage = 4;
            return;
        }
        if (stage == 6) {
            const float x = -3.25f;
            renderer.scanLidar({{{x, -2.f, 0.f}, {1.f, 0.f, 0.f}}}, hits, params);
            report.check(hits.size() == 1 && hits[0].hitInstanceId == 42 &&
                                 std::abs(hits[0].distance - 1.25f) < 1e-4f,
                         "a horizontal ray hits the first of several FFT crests: " +
                                 (hits.empty() ? std::string("no return") : describe(hits[0])));
            scene.remove(*ocean);
            compareBruteForce(renderer, scene, camera, box, material, report);
            report.note("status: " + renderer.statusMessage());
            report.publish();
            done = true;
            return;
        }
        if (stage == 5) {
            renderer.scanLidar({beam(0, -1, 0)}, hits, params);
            report.check(hits.size() == 1 && hits[0].hitInstanceId == 42 &&
                                 std::abs(hits[0].distance - 1.875f) < 1e-4f,
                         "the sensor sees the wave attenuated by a live climate-map update");
            ocean->clearWaveClimate();
            auto& height = ocean->externalCascades[0].height;
            for (unsigned z = 0; z < 8; ++z) {
                for (unsigned x = 0; x < 8; ++x) {
                    height[2u * (8u * z + x)] = 8.f * std::sin(math::PI * (x + 0.5f) / 2.f);
                }
            }
            stage = 6;
            return;
        }
        renderer.scanLidar({beam(0, -1, 0)}, hits, params);
        report.check(hits.size() == 1 && hits[0].hitInstanceId == 42 && std::abs(hits[0].distance - 1.5f) < 1e-4f,
                     "the FFT sea remains traceable with an empty TLAS: " +
                             (hits.empty() ? std::string("no return") : describe(hits[0])));
        LidarParams clipsMeanPlane = params;
        clipsMeanPlane.maxRange = 1.75f;
        renderer.scanLidar({beam(0, -1, 0)}, hits, clipsMeanPlane);
        report.check(hits.size() == 1 && hits[0].hitInstanceId == 42 && std::abs(hits[0].distance - 1.5f) < 1e-4f,
                     "a crest remains in range with the mean plane beyond maxRange");
        renderer.scanLidar({{Vector3(0, -1.8f, 0), Vector3(0, 1, 0)}}, hits, params);
        report.check(hits.size() == 1 && hits[0].hitInstanceId == 42 && std::abs(hits[0].distance - 0.3f) < 1e-4f,
                     "an upward ray finds the displaced surface with the mean plane below its origin");
        ocean->setWaveClimate(std::vector<float>(16, 0.25f), 2, 2, -4.f, -4.f, 8.f, 8.f);
        stage = 5;
    });
}
