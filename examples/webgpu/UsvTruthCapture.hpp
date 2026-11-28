#ifndef THREEPP_EXAMPLES_USV_TRUTH_CAPTURE_HPP
#define THREEPP_EXAMPLES_USV_TRUTH_CAPTURE_HPP

#include "threepp/extras/terrain/GeoScene.hpp"
#include "threepp/helpers/ImagingSonar.hpp"
#include "threepp/helpers/MarineRadar.hpp"
#include "threepp/math/Box3.hpp"
#include "threepp/objects/DisplacedMesh.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace usvtruth {

    struct Target {
        std::uint32_t id;
        std::string name;
        threepp::Object3D* object;
        float radius = 0;
        int traffic = -1; // moving target's X/Z columns in the pose history
    };

    // Time, antenna X/Y/Z, crossing Otter X/Z, shuttle Otter X/Z.
    using PoseSample = std::array<double, 8>;

    class Capture {
    public:
        nlohmann::json header;

        template<class T>
        void array(const char* name, const char* dtype, const T* data, std::size_t count,
                   std::initializer_list<std::size_t> shape) {
            const size_t bytes = count * sizeof(T);
            const auto* start = reinterpret_cast<const char*>(data);
            header["arrays"][name] = {{"offset", size_}, {"dtype", dtype}, {"shape", shape}};
            if (bytes > 0) blocks_.emplace_back(start, bytes);
            size_ += bytes;
        }

        void write(const char* filename) const {
            auto headerText = header.dump();
            const auto length = static_cast<std::uint32_t>(headerText.size());
            std::ofstream out(filename, std::ios::binary);
            out.write("3PPUSV1", 8);
            out.write(reinterpret_cast<const char*>(&length), sizeof(length));
            out.write(headerText.data(), static_cast<std::streamsize>(length));
            for (const auto& [data, bytes]: blocks_) out.write(data, static_cast<std::streamsize>(bytes));
            if (!out) throw std::runtime_error("Writing the USV sensor audit failed");
        }

    private:
        std::vector<std::pair<const char*, std::size_t>> blocks_;
        std::size_t size_ = 0;
    };

    struct Grid {
        float x0, z0, step;
        std::size_t n;
        std::vector<float> heights;

        Grid(const threepp::terrain::GeoScene& terrain, float x, float z, float half, float stride)
            : x0(x - half), z0(z - half), step(stride), n(static_cast<std::size_t>(std::ceil(2.f * half / step)) + 1u),
              heights(n * n) {
            for (std::size_t j = 0; j < n; ++j) {
                for (std::size_t i = 0; i < n; ++i) {
                    heights[j * n + i] = terrain.heightAt(x0 + float(i) * step, z0 + float(j) * step);
                }
            }
        }

        void addTo(Capture& capture, const char* name) const {
            capture.header["grids"][name] = {{"x0", x0}, {"z0", z0}, {"step", step}, {"n", n}};
            capture.array(name, "<f4", heights.data(), heights.size(), {n, n});
        }
    };

    inline void write(const char* filename, const threepp::terrain::GeoScene& terrain, threepp::DisplacedMesh& ocean,
                      const threepp::MarineRadar& radar, const threepp::ImagingSonar& sonar,
                      const threepp::SonarFrame& frame, const std::array<float, 16>& sonarWorld,
                      const std::vector<PoseSample>& poses, const std::vector<Target>& radarTargets,
                      const std::vector<Target>& sonarTargets) {
        Capture capture;
        const auto& ri = radar.image();
        capture.header["radar"] = {
                {"spokes", ri.spokes}, {"bins", ri.bins}, {"min_range", ri.minRange}, {"max_range", ri.maxRange},
                {"pulse_length", radar.model.pulseLength}, {"horizontal_beamwidth", radar.model.horizontalBeamwidth},
                {"sea_level", radar.model.seaLevel}, {"threshold_db", radar.model.thresholdDb}};
        capture.header["sonar"] = {
                {"beams", frame.beams}, {"bins", frame.bins}, {"min_range", frame.minRange},
                {"max_range", frame.maxRange}, {"noise_level_db", frame.noiseLevelDb}, {"time", frame.time},
                {"horizontal_beamwidth", sonar.model.horizontalBeamwidth},
                {"vertical_beamwidth", sonar.model.verticalBeamwidth}, {"range_resolution", sonar.model.rangeResolution},
                {"world_column_major", sonarWorld}};

        const auto targetJson = [&](const Target& target) {
            const auto& p = target.object->position;
            const auto bounds = threepp::Box3().setFromObject(*target.object);
            threepp::Vector3 extent;
            bounds.getSize(extent);
            const float radius = target.radius > 0 ? target.radius : 0.5f * std::hypot(extent.x, extent.z);
            return nlohmann::json{{"id", target.id}, {"name", target.name}, {"position", {p.x, p.y, p.z}},
                                  {"radius", radius}, {"traffic", target.traffic},
                                  {"top", bounds.max().y - ocean.sampleHeight(p.x, p.z)}};
        };
        for (const auto& target: radarTargets) capture.header["radar_targets"].push_back(targetJson(target));
        for (const auto& target: sonarTargets) capture.header["sonar_targets"].push_back(targetJson(target));
        capture.array("radar_snr", "<f4", ri.snrDb.data(), ri.snrDb.size(), {ri.spokes, ri.bins});
        capture.array("radar_label", "<i4", ri.label.data(), ri.label.size(), {ri.spokes, ri.bins});
        capture.array("radar_time", "<f8", ri.time.data(), ri.time.size(), {ri.spokes});
        capture.array("radar_bearing", "<f4", ri.worldBearingDeg.data(), ri.worldBearingDeg.size(), {ri.spokes});
        capture.array("poses", "<f8", poses.data(), poses.size(), {poses.size(), 8});
        capture.array("sonar_level", "<f4", frame.levelDb.data(), frame.levelDb.size(), {frame.beams, frame.bins});
        capture.array("sonar_label", "<i4", frame.label.data(), frame.label.size(), {frame.beams, frame.bins});
        capture.array("sonar_kind", "|u1", frame.labelKind.data(), frame.labelKind.size(), {frame.beams, frame.bins});
        capture.array("sonar_bearing", "<f4", frame.bearingsDeg.data(), frame.bearingsDeg.size(), {frame.beams});
        const Grid radarGrid(terrain, static_cast<float>(poses.back()[1]), static_cast<float>(poses.back()[3]),
                             radar.model.maxRange + 60.f, 2.5f);
        const Grid sonarGrid(terrain, sonarWorld[12], sonarWorld[14], sonar.model.maxRange + 5.f, 0.5f);
        radarGrid.addTo(capture, "radar_height");
        sonarGrid.addTo(capture, "sonar_height");
        capture.write(filename);
    }

}// namespace usvtruth

#endif
