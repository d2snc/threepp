#include "WebGPUTestPage.hpp"

#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/geometries/SphereGeometry.hpp"
#include "threepp/helpers/ImagingSonarModel.hpp"
#include "threepp/helpers/MarineRadarModel.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/renderers/WebGPURenderer.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/scenes/Weather.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <future>
#include <span>

using namespace threepp;
using namespace webgputest;

namespace {

    constexpr int targetId = 7;
    constexpr int seeds = 48;
    constexpr float rmsSlope = 0.1f;

    std::vector<LidarReturn> sphereReference(std::span<const LidarBeam> beams, const Vector3& centre,
                                            double radius) {
        std::vector<LidarReturn> hits(beams.size());
        for (std::size_t i = 0; i < beams.size(); ++i) {
            const auto& [origin, direction] = beams[i];
            const double ox = origin.x - centre.x;
            const double oy = origin.y - centre.y;
            const double oz = origin.z - centre.z;
            const double b = ox * direction.x + oy * direction.y + oz * direction.z;
            const double disc = b * b - (ox * ox + oy * oy + oz * oz - radius * radius);
            if (disc < 0.0) continue;
            const double t = -b - std::sqrt(disc);
            if (t <= 0.0) continue;
            auto& hit = hits[i];
            hit.distance = static_cast<float>(t);
            hit.position = Vector3(direction).multiplyScalar(hit.distance).add(origin);
            hit.normal.set(static_cast<float>((ox + t * direction.x) / radius),
                           static_cast<float>((oy + t * direction.y) / radius),
                           static_cast<float>((oz + t * direction.z) / radius));
            hit.intensity = 1.f;
            hit.hitInstanceId = targetId;
            hit.returnNo = 1;
        }
        return hits;
    }

    struct EchoLevels {
        double gpu = 0.0;
        double reference = 0.0;
        int matchingLabels = 0;

        void add(float level, float analytic, bool labelsMatch, double noise = 0.0) {
            gpu += std::pow(10.0, 0.1 * level) - noise;
            reference += std::pow(10.0, 0.1 * analytic) - noise;
            matchingLabels += labelsMatch;
        }

        void check(Report& report, const char* name) const {
            const double delta = 10.0 * std::log10(gpu / reference);
            report.check(gpu > 0.0 && reference > 0.0 && std::abs(delta) <= 0.5,
                         std::string(name) + ": GPU minus analytic sphere = " + std::to_string(delta) + " dB");
            report.check(matchingLabels == seeds, std::string(name) + ": target labelled in " +
                                                          std::to_string(matchingLabels) + " of " + std::to_string(seeds) + " seeds");
        }
    };

    void checkSonar(WebGPURenderer& renderer, const Vector3& origin, const Vector3& centre,
                    const ImagingSonarModel& model, unsigned beam, unsigned bin, double radius, Report& report) {
        ImagingSonarModel m = model;
        ImagingSonarSynthesizer syn(m);
        AcousticMaterials mats;
        mats.set(targetId, AcousticMaterial{-300.f, 0.f, rmsSlope});
        std::vector<LidarBeam> rays;
        for (const auto& direction: syn.rayDirections()) rays.push_back({origin, direction});
        std::vector<LidarReturn> hits;
        LidarParams range;
        range.minRange = m.minRange;
        range.maxRange = m.maxRange;
        renderer.scanLidar(rays, hits, range);
        report.check(hits.size() == rays.size(), "sonar readback contains every ray");
        if (hits.size() != rays.size()) return;
        const auto reference = sphereReference(rays, centre, radius);
        auto fold = std::async(std::launch::async, [&] {
            EchoLevels levels;
            SonarFrame gpuFrame, analyticFrame;
            for (int seed = 0; seed < seeds; ++seed) {
                m.seed = 1000 + seed;
                syn.synthesize(m, mats, hits, origin, Matrix3{}, 1, gpuFrame, 4);
                syn.synthesize(m, mats, reference, origin, Matrix3{}, 1, analyticFrame, 1);
                const auto index = gpuFrame.index(beam, bin);
                levels.add(gpuFrame.levelDb[index], analyticFrame.levelDb[index],
                           gpuFrame.label[index] == targetId && analyticFrame.label[index] == targetId);
            }
            return levels;
        });
        // As in the app, let the browser recycle its pthread workers while
        // the sonar background job waits for each parallel partition.
        while (fold.wait_for(std::chrono::seconds(0)) != std::future_status::ready) emscripten_sleep(0);
        fold.get().check(report, "sonar");
    }

    struct Column {
        std::vector<std::complex<float>> iq;
        std::vector<std::int32_t> labels;
        std::vector<float> amplitude;

        explicit Column(unsigned bins): iq(bins), labels(bins, -1), amplitude(bins) {}
    };

    RadarSpoke foldRadar(MarineRadarSynthesizer& syn, const MarineRadarModel& model,
                         const RadarMaterials& mats, std::span<const LidarReturn> hits,
                         const std::array<std::vector<Vector3>, 3>& directions,
                         const std::array<std::vector<float>, 3>& solidAngles, const Vector3& origin) {
        const auto bins = model.rangeBins;
        std::array<Column, 3> columns{Column(bins), Column(bins), Column(bins)};
        const Column empty(bins);
        for (std::size_t i = 0; i < columns.size(); ++i) {
            auto& col = columns[i];
            syn.foldSlot(model, mats, Weather{}, 0.0, static_cast<int>(i) - 1,
                         hits.data() + i * syn.raysPerSlot(), directions[i].data(), solidAngles[i].data(),
                         origin, Matrix3{}, 1, col.iq.data(), col.labels.data(), col.amplitude.data(), bins);
        }
        auto column = [&](std::int64_t slot) -> const Column& { return slot >= -1 && slot <= 1 ? columns[slot + 1] : empty; };
        RadarSpoke spoke;
        syn.formSpoke(model, 0, [&](std::int64_t slot) { return column(slot).iq.data(); },
                      [&](std::int64_t slot) { return column(slot).labels.data(); },
                      [&](std::int64_t slot) { return column(slot).amplitude.data(); }, 1, spoke);
        return spoke;
    }

    bool sampleRadar(WebGPURenderer& renderer, const Vector3& origin, const Vector3& centre, MarineRadarModel m,
                     unsigned bin, double radius, int seed, EchoLevels& levels) {
        m.seed = 2000 + seed;
        MarineRadarSynthesizer syn(m);
        std::array<std::vector<Vector3>, 3> directions;
        std::array<std::vector<float>, 3> solidAngles;
        std::vector<LidarBeam> rays;
        rays.reserve(3 * syn.raysPerSlot());
        for (std::size_t i = 0; i < directions.size(); ++i) {
            syn.slotRays(static_cast<int>(i) - 1, origin.y - m.seaLevel, directions[i], solidAngles[i]);
            for (const auto& direction: directions[i]) rays.push_back({origin, direction});
        }
        std::vector<LidarReturn> hits;
        LidarParams range;
        range.minRange = m.minRange;
        range.maxRange = m.maxRange;
        renderer.scanLidar(rays, hits, range);
        if (hits.size() != rays.size()) return false;
        RadarMaterials mats;
        mats.set(targetId, RadarMaterial{-300.f, 0.f, rmsSlope, -400.f, false});
        const auto reference = sphereReference(rays, centre, radius);
        const auto gpu = foldRadar(syn, m, mats, hits, directions, solidAngles, origin);
        const auto analytic = foldRadar(syn, m, mats, reference, directions, solidAngles, origin);
        levels.add(gpu.snrDb[bin], analytic.snrDb[bin],
                   gpu.label[bin] == targetId && analytic.label[bin] == targetId, 1.0);
        return true;
    }

}// namespace

int main() {
    constexpr unsigned sonarBin = 400;
    constexpr unsigned radarBin = 1800;
    constexpr float sonarRadius = 0.1f;
    constexpr float radarRadius = 1.f;

    ImagingSonarModel sonar;
    sonar.horizontalFov = 1.5f;
    sonar.beams = 7;
    sonar.horizontalBeamwidth = sonar.verticalBeamwidth = 1.f;
    sonar.azimuthOversample = 24;
    sonar.verticalSamples = 180;
    sonar.minRange = 5.f;
    sonar.maxRange = 15.f;
    sonar.rangeBins = 800;
    sonar.rangeResolution = 0.05f;
    sonar.noiseSpectrumLevelDb = -150.f;
    sonar.volumeBackscatterDb = -300.f;
    sonar.surfaceMultipath = false;

    MarineRadarModel radar;
    radar.multipath = false;
    radar.verticalBeamwidth = 2.f;
    radar.azimuthSamples = 64;
    radar.elevationSamples = 300;
    radar.horizonShare = radar.aboveHorizonShare = 0.f;
    radar.minRange = 20.f;
    radar.maxRange = 420.f;
    radar.rangeBins = 4000;

    const Vector3 sonarOrigin(0, 0, 0);
    const Vector3 radarOrigin(0, 10, 0);
    const Vector3 sonarCentre(0, 0, -(sonar.minRange + (sonarBin + 0.5f) * sonar.binWidth() + sonarRadius));
    const float radarBinWidth = (radar.maxRange - radar.minRange) / radar.rangeBins;
    const Vector3 radarCentre(0, 10, -(radar.minRange + (radarBin + 0.5f) * radarBinWidth + radarRadius));

    Canvas canvas(Canvas::Parameters{}.title("webgpu_test_calibration").size(160, 120));
    WebGPURenderer renderer(canvas);
    Scene scene;
    PerspectiveCamera camera(60, canvas.aspect(), 0.1f, 500.f);
    auto geometry = SphereGeometry::create(1.f, 256, 128);
    auto material = MeshBasicMaterial::create();
    auto sonarTarget = Mesh::create(geometry, material);
    sonarTarget->scale.setScalar(sonarRadius);
    sonarTarget->position.copy(sonarCentre);
    auto radarTarget = Mesh::create(geometry, material);
    radarTarget->position.copy(radarCentre);
    scene.add(sonarTarget);
    scene.add(radarTarget);
    renderer.setObjectInstanceId(*sonarTarget, targetId);
    renderer.setObjectInstanceId(*radarTarget, targetId);
    renderer.render(scene, camera);

    Report report;
    EchoLevels radarLevels;
    int radarSeed = 0;
    bool done = false;
    bool running = false;
    bool sonarChecked = false;
    canvas.animate([&] {
        if (done || running) return;
        running = true;
        if (!sonarChecked) {
            checkSonar(renderer, sonarOrigin, sonarCentre, sonar, 3, sonarBin, sonarRadius, report);
            sonarChecked = true;
        } else if (!sampleRadar(renderer, radarOrigin, radarCentre, radar, radarBin, radarRadius, radarSeed, radarLevels)) {
            report.check(false, "radar readback does not contain every ray");
            done = true;
        } else if (++radarSeed == seeds) {
            radarLevels.check(report, "radar");
            done = true;
        }
        if (done) report.publish();
        running = false;
    });
}
