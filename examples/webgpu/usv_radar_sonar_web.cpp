#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/controls/OrbitControls.hpp"
#include "threepp/core/Clock.hpp"
#include "threepp/extras/imgui/ImguiContext.hpp"
#include "threepp/extras/marine/UsvRig.hpp"
#include "threepp/extras/marine/VesselWash.hpp"
#include "threepp/extras/terrain/GeoScene.hpp"
#include "threepp/geometries/ConeGeometry.hpp"
#include "threepp/geometries/CylinderGeometry.hpp"
#include "threepp/geometries/IcosahedronGeometry.hpp"
#include "threepp/geometries/OctahedronGeometry.hpp"
#include "threepp/helpers/ImagingSonar.hpp"
#include "threepp/helpers/MarineRadar.hpp"
#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/lights/HemisphereLight.hpp"
#include "threepp/loaders/GLTFLoader.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Ocean.hpp"
#include "threepp/renderers/WebGPURenderer.hpp"
#include "threepp/scenes/FogExp2.hpp"
#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/DataTexture.hpp"
#include "UsvTruthCapture.hpp"

#include <emscripten.h>
#include <emscripten/html5.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

using namespace threepp;

namespace {

    constexpr float PI = 3.14159265358979323846f;
    constexpr std::uint32_t ID_SEA = 60001;
    constexpr std::uint32_t ID_OWN = 60002;
    constexpr std::uint32_t ID_OTTERX = 60010;
    constexpr std::uint32_t ID_OTTER = 60011;
    constexpr std::uint32_t ID_BUOY = 60020;
    constexpr std::uint32_t ID_WRECK = 60030;
    constexpr std::uint32_t ID_ROCK = 60040;
    constexpr std::uint32_t ID_PROPS = 61000;
    constexpr std::uint32_t ID_BUILDINGS = 61001;
    constexpr std::uint32_t ID_BRIDGES = 61002;

    EM_JS(double, queryNumber, (const char* key, double fallback), {
        const value = new URLSearchParams(location.search).get(UTF8ToString(key));
        if (value === null || value.length === 0) return fallback;
        const parsed = Number(value);
        return Number.isFinite(parsed) ? parsed : fallback;
    });

    EM_JS(int, queryFlag, (const char* key), {
        const value = new URLSearchParams(location.search).get(UTF8ToString(key));
        return value !== null && value !== '0' && value !== 'false';
    });

    EM_JS(int, readQueryVector, (const char* key, float* output), {
        const value = new URLSearchParams(location.search).get(UTF8ToString(key));
        if (value === null) return 0;
        const values = value.trim().replace(/[;,]/g, ' ').split(' ').filter(Boolean)
                            .map(component => Math.fround(Number(component)));
        if (values.length !== 3 || !values.every(Number.isFinite)) return 0;
        HEAPF32.set(values, output >>> 2);
        return 1;
    });

    std::optional<Vector3> queryVector3(const char* key) {
        std::array<float, 3> values{};
        if (!readQueryVector(key, values.data())) return std::nullopt;
        return Vector3(values[0], values[1], values[2]);
    }

    EM_JS(void, createUsvHud, (), {
        const style = document.createElement('style');
        style.textContent = '#usv-status{position:fixed;left:14px;top:14px;z-index:20;color:#dceaf2;background:rgba(4,17,25,.82);border:1px solid #5e7682;border-radius:5px;padding:10px 12px;font:13px/1.45 monospace;white-space:pre;pointer-events:none}' +
          '.usv-panel{position:fixed;right:14px;z-index:20;background:#031016;border:1px solid #5e7682;max-width:42vw;height:auto}' +
          '#usv-ppi{top:14px;width:min(420px,36vw)}#usv-fan{bottom:14px;width:min(520px,42vw)}' +
          '#usv-error{position:fixed;inset:0;z-index:50;display:none;place-items:center;background:#0a1318;color:#f3d9d9;font:16px sans-serif;padding:10vw;text-align:center}';
        document.head.appendChild(style);
        const status = document.createElement('div'); status.id = 'usv-status';
        const ppi = document.createElement('canvas'); ppi.id = 'usv-ppi'; ppi.className = 'usv-panel';
        const fan = document.createElement('canvas'); fan.id = 'usv-fan'; fan.className = 'usv-panel';
        const error = document.createElement('div'); error.id = 'usv-error';
        document.body.append(status, ppi, fan, error);
    });

    EM_JS(void, updateUsvStatus,
          (double speed, double heading, int autopilot, double fps, double scale,
           int radarScans, int sonarPings, const char* rendererStatus,
           double eyeX, double eyeY, double eyeZ, double targetX, double targetY, double targetZ,
           int rangeIndex, int rain, int uiWantsMouse, double frameMs, double bearing,
           int pendingSpokes, double terrainMs, double renderMs, double radarMs, double ppiMs,
           double sonarTraceMs, double sonarFoldMs), {
        const node = document.getElementById('usv-status');
        if (!node) return;
        const adapter = UTF8ToString(rendererStatus);
        const now = performance.now();
        if (!node.usvStatusTime || now - node.usvStatusTime >= 150) {
            node.usvStatusTime = now;
            node.textContent = `MARINER  ${(speed / 0.5144).toFixed(1)} kn  ${heading.toFixed(1).padStart(5)} deg  ${autopilot ? 'AUTOPILOT' : 'MANUAL'}\n` +
              `WebGPU  ${fps.toFixed(0)} fps  escala ${scale.toFixed(2)}  ${adapter}\n` +
              `radar ${radarScans} leituras  |  sonar ${sonarPings} pings\n` +
              `W/S throttle  A/D leme  P piloto  N norte  L labels  M multipath  1-4 alcance`;
        }
        window.__threeppUsv = {speed, heading, autopilot: !!autopilot, fps, scale, adapter, radarScans, sonarPings,
                               eye: [eyeX, eyeY, eyeZ], target: [targetX, targetY, targetZ],
                               rangeIndex, rain: !!rain, uiWantsMouse: !!uiWantsMouse};
        window.__threeppUsvMeasurements?.push({time: now, frameMs, bearing, pendingSpokes,
                                               sonarFrames: sonarPings, terrainMs, renderMs, radarMs, ppiMs,
                                               sonarTraceMs, sonarFoldMs});
    });

    EM_JS(void, updateUsvPanel, (int panel, const std::uint8_t* rgba, int width, int height), {
        const canvas = document.getElementById(panel === 0 ? 'usv-ppi' : 'usv-fan');
        if (!canvas || !rgba || width <= 0 || height <= 0) return;
        const context = canvas.getContext('2d');
        if (!canvas.usvPixels || canvas.width !== width || canvas.height !== height) {
            canvas.width = width;
            canvas.height = height;
            canvas.usvPixels = context.createImageData(width, height);
        }
        canvas.usvPixels.data.set(HEAPU8.subarray(rgba, rgba + width * height * 4));
        context.putImageData(canvas.usvPixels, 0, 0);
    });

    EM_JS(void, showUsvError, (const char* message), {
        const node = document.getElementById('usv-error');
        if (node) { node.style.display = 'grid'; node.textContent = UTF8ToString(message); }
    });

    EM_JS(void, finishUsvShot, (const std::uint8_t* rgb, int width, int height, double time,
                                double x, double y, double z, double heading, double trim, double roll,
                                int radarScans, int sonarPings, double eyeX, double eyeY, double eyeZ,
                                double targetX, double targetY, double targetZ, int audit), {
        const frame = document.createElement('canvas');
        frame.width = width;
        frame.height = height;
        const context = frame.getContext('2d');
        const image = context.createImageData(width, height);
        for (let i = 0, src = rgb; i < image.data.length; i += 4, src += 3) {
            image.data[i] = HEAPU8[src];
            image.data[i + 1] = HEAPU8[src + 1];
            image.data[i + 2] = HEAPU8[src + 2];
            image.data[i + 3] = 255;
        }
        context.putImageData(image, 0, 0);
        const png = canvas => new Promise((resolve, reject) => {
            canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error('PNG encoding failed')), 'image/png');
        });
        const truth = {time, vessel:{position:[x,y,z], heading_deg:heading, trim_deg:trim, roll_deg:roll},
                       radar:{scans_collected:radarScans}, sonar:{pings:sonarPings},
                       camera:{eye:[eyeX,eyeY,eyeZ], target:[targetX,targetY,targetZ]}};
        const state = window.__threeppUsvShot = {state:'encoding', truth};
        Promise.all([png(frame), png(document.getElementById('usv-ppi')), png(document.getElementById('usv-fan'))])
            .then(blobs => {
                blobs.push(new Blob([JSON.stringify(truth, null, 2)], {type:'application/json'}));
                const names = ['usv.png', 'usv_ppi.png', 'usv_sonar.png', 'usv_truth.json'];
                const downloads = document.createElement('div');
                downloads.id = 'usv-downloads';
                Object.assign(downloads.style, {position:'fixed', left:'14px', bottom:'14px', zIndex:30,
                                               padding:'10px', background:'#031016', color:'#dceaf2'});
                downloads.append('Captura pronta ');
                state.files = {};
                for (const [index, blob] of blobs.entries()) {
                    const name = names[index];
                    const url = URL.createObjectURL(blob);
                    state.files[name] = {url, size:blob.size, type:blob.type};
                    const link = document.createElement('a');
                    link.href = url;
                    link.download = name;
                    link.textContent = name;
                    link.style.color = '#9ecdf5';
                    downloads.append(' ', link, ' ');
                }
                if (audit) {
                    const blob = new Blob([FS.readFile('/usv_audit.bin')], {type:'application/octet-stream'});
                    const link = document.createElement('a');
                    link.href = URL.createObjectURL(blob);
                    link.download = 'usv_audit.bin';
                    link.textContent = link.download;
                    link.style.color = '#9ecdf5';
                    state.audit = {url: link.href, size: blob.size, type: blob.type};
                    downloads.append(' ', link);
                }
                document.body.append(downloads);
                state.state = 'ready';
            }).catch(error => {
                state.state = 'error';
                state.message = error.message;
                document.getElementById('usv-status').textContent = error.message;
            });
    });

    float wrap(float value) {
        value = std::fmod(value + PI, 2.f * PI);
        if (value < 0) value += 2.f * PI;
        return value - PI;
    }

    // Small generated HDR environment: it gives the water and painted hulls
    // something physical to reflect without adding another packaged asset.
    std::shared_ptr<DataTexture> makeSky(const Vector3& sunDirection) {
        constexpr unsigned width = 256, height = 128;
        std::vector<float> data(static_cast<std::size_t>(width) * height * 4u);
        for (unsigned y = 0; y < height; ++y) {
            const float latitude = (static_cast<float>(y) + 0.5f) / height * PI - PI * 0.5f;
            for (unsigned x = 0; x < width; ++x) {
                const float longitude = (static_cast<float>(x) + 0.5f) / width * 2.f * PI - PI;
                const Vector3 direction(std::cos(latitude) * std::cos(longitude), std::sin(latitude),
                                        std::cos(latitude) * std::sin(longitude));
                const float up = std::max(0.f, direction.y);
                Color color = direction.y >= 0.f
                        ? Color(0.34f + 0.20f * (1.f - up), 0.52f + 0.18f * (1.f - up),
                                0.76f + 0.12f * up)
                        : Color(0.10f, 0.13f, 0.14f);
                const float sun = std::pow(std::max(0.f, direction.dot(sunDirection)), 1200.f) * 45.f;
                auto* output = &data[(static_cast<std::size_t>(y) * width + x) * 4u];
                output[0] = color.r + sun;
                output[1] = color.g + sun * 0.93f;
                output[2] = color.b + sun * 0.80f;
                output[3] = 1.f;
            }
        }
        auto texture = DataTexture::create(data, width, height);
        texture->type = Type::Float;
        texture->mapping = Mapping::EquirectangularReflection;
        texture->needsUpdate();
        return texture;
    }

    void tag(Object3D& root, WebGPURenderer& renderer, std::uint32_t id) {
        root.traverse([&](Object3D& object) {
            if (dynamic_cast<Mesh*>(&object)) renderer.setObjectInstanceId(object, id);
        });
    }

    void lightVessel(Object3D& root) {
        root.traverse([](Object3D& object) {
            if (dynamic_cast<Mesh*>(&object)) {
                object.castShadow = true;
                object.receiveShadow = true;
            }
        });
    }

    void floatOnSea(Object3D& object, const Ocean& ocean, const Vector3& p, float heading, float draft) {
        constexpr float fore = 1.2f, side = 0.8f;
        const float fx = std::cos(heading), fz = -std::sin(heading);
        const float bow = ocean.sampleHeight(p.x + fore * fx, p.z + fore * fz);
        const float stern = ocean.sampleHeight(p.x - fore * fx, p.z - fore * fz);
        const float port = ocean.sampleHeight(p.x - side * fz, p.z + side * fx);
        const float starboard = ocean.sampleHeight(p.x + side * fz, p.z - side * fx);
        object.position.set(p.x, 0.25f * (bow + stern + port + starboard) - draft, p.z);
        object.quaternion.setFromEuler(Euler(0.6f * std::atan2(port - starboard, 2.f * side), heading,
                                              0.6f * std::atan2(bow - stern, 2.f * fore), Euler::YXZ));
    }

    void bakeCoastalClimate(Ocean& ocean, const terrain::GeoScene& terrain, float waveHeight) {
        constexpr unsigned cells = 1024;
        constexpr float size = 4096.f, cell = size / cells;
        constexpr float originX = 430.f - size / 2.f, originZ = 690.f - size / 2.f;
        const float tiles[]{ocean.params.tileSize0, ocean.params.tileSize1, ocean.params.tileSize2};
        const float waveNumber[]{2.f * PI / std::sqrt(tiles[0] * tiles[1]),
                                  2.f * PI / std::sqrt(tiles[1] * tiles[2]), 4.f * PI / tiles[2]};
        // Approximate band heights from the weather's significant height.
        // Allocate the depth-limited energy to the finest band first, as
        // the native shoaling gain does with its measured band heights.
        constexpr float varianceShare[]{0.65f, 0.30f, 0.05f};
        std::vector<float> map(static_cast<std::size_t>(cells) * cells * 4u);
        for (unsigned z = 0; z < cells; ++z) {
            for (unsigned x = 0; x < cells; ++x) {
                const float depth = std::max(0.f, terrain.seaLevel() -
                        terrain.heightAt(originX + (x + 0.5f) * cell, originZ + (z + 0.5f) * cell));
                auto* bands = &map[(static_cast<std::size_t>(z) * cells + x) * 4u];
                bands[3] = depth;
                if (depth >= 60.f) {
                    bands[0] = bands[1] = bands[2] = 1.f;
                    continue;
                }
                const unsigned edge = std::min({x, z, cells - 1u - x, cells - 1u - z});
                const float edgeGain = std::min(static_cast<float>(edge) / 32.f, 1.f);
                float budget = 0.42f * 0.42f * depth * depth;
                for (int c = 2; c >= 0; --c) {
                    const float kd = std::clamp(waveNumber[c] * depth, 1e-4f, 10.f);
                    const float ks = 1.f / std::sqrt(std::tanh(kd) * (1.f + 2.f * kd / std::sinh(2.f * kd)));
                    const float shoal = std::lerp(std::min(1.f + 0.5f * (ks - 1.f), 1.15f), 1.f,
                                                  std::clamp((depth - 50.f) / 10.f, 0.f, 1.f));
                    const float energy = waveHeight * waveHeight * varianceShare[c] * shoal * shoal;
                    const float allowed = std::min(budget, energy);
                    budget -= allowed;
                    const float gain = energy > 1e-12f ? shoal * std::sqrt(allowed / energy) : 1.f;
                    bands[c] = std::lerp(1.f, gain, edgeGain);
                }
            }
        }
        ocean.setWaveClimate(std::move(map), cells, cells, originX, originZ, size, size);
    }

    Vector3 inWater(const terrain::GeoScene& terrain, const Vector3& from, const Vector3& toward) {
        for (int i = 0; i <= 40; ++i) {
            auto p = Vector3(from).lerp(toward, i / 40.f);
            if (terrain.heightAt(p.x, p.z) < -3.f) return p;
        }
        return toward;
    }

    std::shared_ptr<Group> makeBuoy(bool green) {
        const auto paint = MeshStandardMaterial::create();
        paint->color = Color(green ? 0x1f7a3a : 0xb3261e);
        paint->roughness = 0.55f;
        const auto steel = MeshStandardMaterial::create();
        steel->color = Color(0x8a8f94);
        steel->metalness = 0.8f;
        steel->roughness = 0.35f;
        auto buoy = Group::create();
        auto append = [&](const std::shared_ptr<BufferGeometry>& geometry, const std::shared_ptr<Material>& mat,
                          float y) {
            auto mesh = Mesh::create(geometry, mat);
            mesh->position.y = y;
            buoy->add(mesh);
        };
        append(CylinderGeometry::create(0.75f, 0.9f, 1.3f, 24), paint, 0.2f);
        append(CylinderGeometry::create(0.09f, 0.12f, 2.2f, 10), paint, 1.9f);
        if (green) append(ConeGeometry::create(0.35f, 0.6f, 16), paint, 3.25f);
        else append(CylinderGeometry::create(0.3f, 0.3f, 0.5f, 16), paint, 3.25f);
        append(OctahedronGeometry::create(0.32f), steel, 2.65f);
        return buoy;
    }

    struct RockSample {
        float dx, dz, radius, scaleY, scaleZ, yaw;
    };

    // NumPy PCG64 seed 7 from the Python scene. The offsets and shapes are
    // fixed, while their locations on the route still follow the start URL.
    constexpr RockSample rockSamples[] = {
            {0.011071380f, 2.688709838f, 1.353254259f, 0.567562157f, 0.920066514f, 5.485915637f},
            {0.541292423f, 12.061937210f, 1.376776372f, 0.640380486f, 0.921212971f, 1.748512844f},
            {0.948728241f, -8.374212402f, 1.055003085f, 0.666049206f, 1.198200113f, 4.977916853f},
            {-17.111004658f, -11.605839658f, 0.736839568f, 0.548063610f, 1.045015842f, 0.275955810f},
            {1.410759780f, -1.682378502f, 1.012826628f, 0.775150332f, 1.051690502f, 3.228658821f},
            {-13.771221890f, -4.299779484f, 0.711642358f, 0.707609636f, 0.880242690f, 2.320688031f},
            {-0.292695345f, 7.959508806f, 0.669907189f, 0.580279791f, 1.152132862f, 3.201486286f},
            {-11.025502438f, 0.685262073f, 1.315948042f, 0.527448682f, 1.016457529f, 3.188809644f},
            {-5.773233547f, 18.003748917f, 1.158002474f, 0.517775493f, 0.955052720f, 2.028668255f},
            {-1.699039128f, 6.146192405f, 0.917390789f, 0.793624365f, 1.035996677f, 3.799753274f},
            {1.828247494f, -4.169768189f, 0.665866821f, 0.632094040f, 0.895825585f, 2.527689312f},
            {8.088874849f, 10.306998067f, 0.736504441f, 0.701529549f, 0.920168033f, 5.489203724f},
            {-4.168528785f, -0.875582331f, 1.429581753f, 0.783484451f, 1.161566715f, 3.577836249f},
            {-2.251758605f, 13.711764604f, 1.520696253f, 0.665697946f, 0.872220999f, 5.551877296f},
    };

    struct HarbourLoop {
        std::vector<Vector3> points;
        std::vector<float> lengths;
        float total = 0;

        explicit HarbourLoop(const terrain::GeoScene& terrain) {
            auto contour = [&](float begin, float end, float dx, float z0, float z1, float dz) {
                for (float x = begin; dx > 0 ? x <= end : x >= end; x += dx) {
                    float z = z0;
                    if (terrain.heightAt(x, z) >= -14.f) continue;
                    while ((dz > 0 ? z + dz < z1 : z + dz > z1) && terrain.heightAt(x, z + dz) < -14.f) z += dz;
                    points.emplace_back(x, 0, z);
                }
            };
            contour(-200, 1000, 20, 700, 150, -2);
            contour(1000, -200, -20, 800, 1250, 2);
            if (points.size() < 4) {
                points = {{220, 0, 640}, {850, 0, 650}, {850, 0, 950}, {220, 0, 950}};
            }
            auto raw = points;
            for (std::size_t i = 0; i < points.size(); ++i) {
                Vector3 mean;
                for (int j = -2; j <= 2; ++j) mean.add(raw[(i + raw.size() + j) % raw.size()]);
                points[i].copy(mean.multiplyScalar(0.2f));
            }
            lengths.assign(points.size() + 1u, 0.f);
            for (std::size_t i = 0; i < points.size(); ++i) {
                total += points[i].distanceTo(points[(i + 1u) % points.size()]);
                lengths[i + 1u] = total;
            }
        }

        Vector3 at(float distance) const {
            distance = std::fmod(distance, total);
            if (distance < 0) distance += total;
            const auto upper = std::upper_bound(lengths.begin(), lengths.end(), distance);
            const std::size_t index = std::min<std::size_t>(points.size() - 1u,
                                                             std::distance(lengths.begin(), upper) - 1);
            const float span = std::max(1e-6f, lengths[index + 1u] - lengths[index]);
            return Vector3(points[index]).lerp(points[(index + 1u) % points.size()],
                                               (distance - lengths[index]) / span);
        }

        float nearest(const Vector3& position) const {
            float best = std::numeric_limits<float>::infinity(), result = 0;
            for (std::size_t i = 0; i < points.size(); ++i) {
                const float dx = position.x - points[i].x, dz = position.z - points[i].z;
                const float d = dx * dx + dz * dz;
                if (d < best) { best = d; result = lengths[i]; }
            }
            return result;
        }
    };

}// namespace

int main() {
    createUsvHud();
    try {
        constexpr int width = 1600, height = 900;
        Canvas canvas(Canvas::Parameters{}.title("threepp — USV WebGPU").size(width, height).vsync(false));
        WebGPURenderer renderer(canvas);
        renderer.toneMapping = ToneMapping::ACESFilmic;
        renderer.setClearColor(Color(0x7898ad));
        const double shotTime = queryNumber("shot", 0);
        const bool shotMode = std::isfinite(shotTime) && shotTime > 0.f;
        const bool auditMode = shotMode && queryFlag("audit");
        const double requestedScale = queryNumber("renderScale", -1.0);
        renderer.setRenderScale(requestedScale > 0 ? static_cast<float>(requestedScale) : 0.67f);
        renderer.setAutoRenderScale(!shotMode && requestedScale <= 0, 33.f);
        renderer.shadowMap().enabled = true;

        auto scene = Scene::create();
        const Vector3 sunDirection = Vector3(0.55f, 0.66f, -0.51f).normalize();
        auto sky = makeSky(sunDirection);
        scene->background = Background(std::static_pointer_cast<Texture>(sky));
        scene->environment = sky;
        scene->environmentIntensity = 0.85f;
        scene->fog = FogExp2(Color(0x91a8b8), 0.00042f);
        auto sun = DirectionalLight::create(Color(0xffefd8), 2.8f);
        sun->position.copy(sunDirection).multiplyScalar(2000.f);
        sun->castShadow = true;
        scene->add(sun);
        auto hemisphere = HemisphereLight::create(Color(0xb9d7ef), Color(0x263139), 0.45f);
        hemisphere->position.set(0, 1, 0);
        scene->add(hemisphere);
        scene->add(AmbientLight::create(Color(0xc8d8e3), 0.08f));
        terrain::GeoSceneOptions terrainOptions;
        terrainOptions.packDir = "/assets/aalesund";
        terrainOptions.focus.set(430, 0, 690);
        terrainOptions.scatter = false;
        terrainOptions.forest = false;
        terrainOptions.cars = false;
        terrainOptions.cliffShell = false;
        terrainOptions.tileBakesInFlight = 3;// five other workers are available for sonar
        auto terrain = terrain::GeoScene::create(terrainOptions);
        scene->add(terrain);
        for (const auto& [name, id]: std::array{
                     std::pair{"geo_urban_props", ID_PROPS},
                     std::pair{"geo_buildings", ID_BUILDINGS},
                     std::pair{"geo_road_bridges", ID_BRIDGES}}) {
            if (auto* root = terrain->getObjectByName(name)) tag(*root, renderer, id);
        }

        auto weather = std::make_shared<Weather>();
        weather->windSpeed = 9.6f;
        weather->windTheta = 0.5f;
        weather->fetch = 8000.f;
        bool rainEnabled = queryFlag("rain");
        auto applyRain = [&] {
            weather->rain.clear();
            if (rainEnabled) weather->rain.push_back({{820, 0, 760}, {0, 0, 0}, 300, 1400, 30});
        };
        applyRain();

        Ocean::Options oceanOptions;
        oceanOptions.size = 4000;
        oceanOptions.resolution = 512;
        oceanOptions.windSpeed = weather->windSpeed;
        oceanOptions.windTheta = weather->windTheta;
        oceanOptions.fetch = weather->fetch;
        oceanOptions.choppiness = 0.6f;
        oceanOptions.tileSize1 = 40.6f;
        oceanOptions.tileSize2 = 2.98f;
        oceanOptions.fftSize = 512;
        auto ocean = Ocean::create(oceanOptions);
        ocean->setWeather(*weather);
        ocean->params.tileSize0 = 320.f;
        ocean->params.foamAmount = 0.f;
        bakeCoastalClimate(*ocean, *terrain, static_cast<float>(weather->significantWaveHeight()));
        if (auto* water = ocean->materialAs<MeshPhysicalMaterial>()) {
            water->attenuationColor = Color(0.14f, 0.27f, 0.25f);
            water->attenuationDistance = 3.f;
        }
        // Producer wake: 256² is fine enough for the Mariner's 0.5 m draft
        // while leaving headroom for radar, sonar and the three FFT cascades.
        // These allocation knobs are latched by the renderer on first use.
        ocean->wakeField.resolution = 256;
        ocean->wakeField.patches = 1;
        ocean->wakeField.rippleResolution = 256;
        ocean->wakeField.rippleLife = 14.f;
        ocean->wakeField.rippleGain = 1.f;
        scene->add(ocean);
        renderer.setObjectInstanceId(*ocean, ID_SEA);

        GLTFLoader loader;
        auto marinerResult = loader.load("/assets/usv/mariner.glb");
        auto otterXResult = loader.load("/assets/usv/otterx.glb");
        auto otterResult = loader.load("/assets/usv/otter.glb");
        if (!marinerResult || !otterXResult || !otterResult) throw std::runtime_error("failed to load USV GLB assets");
        auto boat = marinerResult->scene;
        auto* jetSteering = boat->getObjectByName("jet_steering");
        auto otterX = otterXResult->scene;
        auto otter = otterResult->scene;
        auto wreck = otterX->clone();
        tag(*boat, renderer, ID_OWN);
        tag(*otterX, renderer, ID_OTTERX);
        tag(*otter, renderer, ID_OTTER);
        tag(*wreck, renderer, ID_WRECK);
        lightVessel(*boat);
        lightVessel(*otterX);
        lightVessel(*otter);
        scene->add(boat);
        scene->add(otterX);
        scene->add(otter);

        marine::UsvRig rig("mariner", "/assets/usv",
                           [&](float x, float z, unsigned mask) { return ocean->sampleHeight(x, z, mask); });
        rig.setDriveEnabled(true);
        HarbourLoop route(*terrain);
        const float startDistance = static_cast<float>(queryNumber("start", 760));
        const auto initial = route.at(startDistance);
        const auto ahead = route.at(startDistance + 10.f);
        const float initialHeading = std::atan2(-(ahead.z - initial.z), ahead.x - initial.x);
        rig.seat(initial.x, initial.z, initialHeading);
        rig.place(*boat);
        marine::VesselWash::Hull washHull;
        washHull.length = 5.98f;
        washHull.halfLength = 2.95f;
        washHull.halfBeam = 0.85f;
        washHull.centre = -0.10f;
        washHull.mass = rig.mass();
        washHull.draft = 0.50f;
        washHull.waves = marine::VesselWash::Waves::Strips;
        const float rippleSize = marine::VesselWash::rippleCell(washHull.length, 4.f) *
                                 static_cast<float>(ocean->wakeField.rippleResolution);
        marine::VesselWash wash(*ocean, 0, washHull, 120.f, std::clamp(rippleSize, 30.f, 90.f));

        const bool openArray = queryFlag("array");
        MarineRadarModel radarModel = openArray ? MarineRadarModel::OpenArray4ft() : MarineRadarModel::Radome24in();
        if (!openArray) {
            radarModel.horizontalBeamwidth = 5.2f;
            radarModel.verticalBeamwidth = 25.f;
            radarModel.rpm = 24.f;
        }
        radarModel.minRange = 25;
        radarModel.maxRange = 1852;
        radarModel.rangeBins = 1024;
        auto radar = std::make_shared<MarineRadar>(radarModel);
        radar->weather = weather;
        radar->materials.set(ID_SEA, RadarMaterial::Sea());
        radar->materials.set(ID_OTTERX, RadarMaterial::Fibreglass());
        radar->materials.set(ID_OTTER, RadarMaterial::Fibreglass());
        if (auto* mount = boat->getObjectByName("radar")) mount->add(radar);
        else { radar->position.set(-1.4f, 2.26f, 0); boat->add(radar); }

        auto sonarModel = ImagingSonarModel::OculusM750d();
        sonarModel.maxRange = 50;
        sonarModel.rangeBins = 768;
        sonarModel.water.temperature = 8;
        sonarModel.water.salinity = 33;
        sonarModel.surfaceY = 0;
        sonarModel.surfaceRmsHeight = static_cast<float>(weather->significantWaveHeight() / 4.0);
        auto sonar = std::make_shared<ImagingSonar>(sonarModel);
        sonar->threads = 5;
        sonar->materials.set(ID_SEA, AcousticMaterial::SeaSurface());
        sonar->materials.set(ID_WRECK, AcousticMaterial::Steel());
        sonar->materials.set(ID_OTTERX, AcousticMaterial::Steel());
        sonar->materials.set(ID_OTTER, AcousticMaterial::Steel());
        sonar->position.set(-0.38f, -0.122f, 0);
        Euler sonarEuler(-24.f * PI / 180.f, -0.5f * PI, 0, Euler::YXZ);
        sonar->quaternion.setFromEuler(sonarEuler);
        boat->add(sonar);

        constexpr std::array buoyDistances{360.f, 900.f, 1500.f};
        constexpr std::array buoyOffsets{30.f, 35.f, -40.f};
        std::array<std::shared_ptr<Group>, 4> buoys;
        std::array<Vector3, 4> buoyPositions;
        std::vector<usvtruth::Target> radarTargets{
                {ID_OTTERX, "Otter X", otterX.get(), 0.f, 4},
                {ID_OTTER, "Otter", otter.get(), 0.f, 6}};
        for (std::size_t i = 0; i < buoyDistances.size(); ++i) {
            const auto center = route.at(buoyDistances[i]);
            buoyPositions[i] = inWater(*terrain, Vector3(center).add(Vector3(0, 0, buoyOffsets[i])), center);
        }
        buoyPositions.back().set(370.f, 0.f, 730.f);
        for (std::uint32_t i = 0; i < buoys.size(); ++i) {
            buoys[i] = makeBuoy(i % 2u == 0u);
            tag(*buoys[i], renderer, ID_BUOY + i);
            radar->materials.set(ID_BUOY + i, RadarMaterial::RadarReflector());
            sonar->materials.set(ID_BUOY + i, AcousticMaterial::Steel());
            scene->add(buoys[i]);
            radarTargets.push_back({ID_BUOY + i, "buoy " + std::to_string(i), buoys[i].get(), 0.9f});
        }

        const auto wreckPoint = route.at(startDistance + 70.f).add(Vector3(0, 0, 6));
        wreck->position.set(wreckPoint.x, terrain->heightAt(wreckPoint.x, wreckPoint.z) + 0.3f, wreckPoint.z);
        wreck->quaternion.setFromEuler(Euler(100.f * PI / 180.f, 35.f * PI / 180.f, 8.f * PI / 180.f, Euler::YXZ));
        scene->add(wreck);
        std::vector<usvtruth::Target> sonarTargets{{ID_WRECK, "wreck", wreck.get()}};

        auto rockMaterial = MeshStandardMaterial::create();
        rockMaterial->color = Color(0x4a4740);
        rockMaterial->roughness = 0.95f;
        for (std::uint32_t i = 0; i < std::size(rockSamples); ++i) {
            const auto& sample = rockSamples[i];
            auto p = route.at(startDistance + 30.f + 14.f * static_cast<float>(i));
            p.x += sample.dx;
            p.z += sample.dz;
            auto rock = Mesh::create(IcosahedronGeometry::create(sample.radius, 1), rockMaterial);
            rock->scale.set(1.f, sample.scaleY, sample.scaleZ);
            rock->position.set(p.x, terrain->heightAt(p.x, p.z) + 0.3f * sample.radius, p.z);
            rock->rotation.y = sample.yaw;
            renderer.setObjectInstanceId(*rock, ID_ROCK + i);
            sonar->materials.set(ID_ROCK + i, AcousticMaterial::Rock());
            sonarTargets.push_back({ID_ROCK + i, "rock " + std::to_string(i), rock.get(), sample.radius});
            scene->add(rock);
        }

        WebGPURain webgpuRain;

        PerspectiveCamera camera(48, canvas.aspect(), 0.2f, 9000);
        const auto queryEye = queryVector3("eye");
        const auto queryTarget = queryVector3("target");
        const bool orbitView = !shotMode && !queryEye && !queryTarget;
        camera.position.copy(queryEye.value_or(Vector3(initial.x - 15, 7.5f, initial.z + 12)));
        Vector3 viewTarget = queryTarget.value_or(Vector3(initial.x, 1.f, initial.z));
        camera.lookAt(viewTarget);
        OrbitControls orbit(camera, canvas);
        orbit.enabled = orbitView;
        orbit.enableKeys = false;
        orbit.enablePan = false;
        orbit.enableDamping = true;
        orbit.minDistance = 5.f;
        orbit.maxDistance = 400.f;
        orbit.target.copy(viewTarget);
        canvas.onWindowResize([&](const WindowSize& size) {
            renderer.setSize(size);
            camera.aspect = size.aspect();
            camera.updateProjectionMatrix();
        });

        RadarPpiDisplay ppi(420);
        ppi.style.trailSeconds = 6;
        SonarFanDisplay fan(520, 300);
        SonarFrame sonarFrame;
        bool haveSonarFrame = false;
        int sonarFrames = 0;
        bool autopilot = true, northUp = false, labels = false;
        bool multipath = true;
        std::optional<float> uiSteeringCommand;
        int rangeIndex = 2;
        constexpr float rangesNm[] = {0.25f, 0.5f, 0.75f, 1.f};
        float throttleIntegral = 0;
        double simTime = 0, nextPing = 0;
        std::vector<usvtruth::PoseSample> sensorPoses;
        std::array<float, 16> sonarPose{};
        std::array<float, 16> pendingSonarPose{}, foldingSonarPose{};
        double captureStarted = 0;
        double terrainWarmStart = 0;
        unsigned terrainStableFrames = 0;
        std::uint64_t previousTerrain = 0;
        bool warmingTerrain = shotMode;
        double sonarTraceStarted = 0, sonarFoldStarted = 0, sonarFoldTime = 0;
        double tracedSonarMs = 0, sonarTraceMs = 0, sonarFoldMs = 0;
        double radarMs = 0, ppiMs = 0;
        double lastPpiDraw = -1000;
        std::optional<float> chaseYaw;
        struct {
            std::vector<unsigned char> rgb;
            int width = 0;
            int height = 0;
            bool delivered = false;
        } capture;
        double frameStarted = emscripten_get_now();
        Clock clock;

        ImguiFunctionalContext ui(canvas, renderer, [&] {
            ImGui::SetNextWindowPos(ImVec2(14, 132), ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowSize(ImVec2(328, 360), ImGuiCond_FirstUseEver);
            ImGui::Begin("USV controls");
            ImGui::Text("MARINER / WebGPU");
            ImGui::Separator();
            ImGui::Checkbox("Autopilot (P)", &autopilot);
            float throttle = rig.throttle();
            if (ImGui::SliderFloat("Throttle", &throttle, 0.f, 1.f, "%.2f")) {
                autopilot = false;
                rig.setThrottle(throttle);
            }
            float steering = rig.steering() * 180.f / PI;
            const float steeringLimit = rig.steeringLimit() * 180.f / PI;
            if (ImGui::SliderFloat("Steering", &steering, -steeringLimit, steeringLimit, "%.1f deg")) {
                autopilot = false;
                uiSteeringCommand = steering * PI / 180.f;
                rig.setSteering(*uiSteeringCommand);
            }
            ImGui::Separator();
            ImGui::Checkbox("North-up PPI (N)", &northUp);
            ImGui::Checkbox("Sensor labels (L)", &labels);
            ImGui::Checkbox("Sonar multipath (M)", &multipath);
            ImGui::Combo("Radar range", &rangeIndex, "0.25 NM\0" "0.50 NM\0" "0.75 NM\0" "1.00 NM\0");
            if (ImGui::Checkbox("Rain", &rainEnabled)) applyRain();
            ImGui::Separator();
            bool autoScale = renderer.autoRenderScale();
            if (ImGui::Checkbox("Dynamic render scale", &autoScale)) renderer.setAutoRenderScale(autoScale, 33.f);
            float scale = renderer.renderScale();
            if (ImGui::SliderFloat("Render scale", &scale, 0.35f, 1.f, "%.2f")) {
                renderer.setAutoRenderScale(false, 33.f);
                renderer.setRenderScale(scale);
            }
            const auto status = rig.readout();
            ImGui::Text("Speed %.2f kn", status.surgeSpeed / 0.5144f);
            ImGui::Text("Heading %.1f deg", std::fmod(status.headingDeg + 360.f, 360.f));
            ImGui::Text("Radar %llu / Sonar %llu",
                        static_cast<unsigned long long>(radar->scansCollected()),
                        static_cast<unsigned long long>(sonar->pingCount()));
            ImGui::TextDisabled("Fullscreen: Shift+F");
            ImGui::End();
        });

        canvas.onKeyPressed([&](const KeyEvent& event) {
            if (shotMode || ImGui::GetIO().WantCaptureKeyboard) return;
            if (event.key == Key::P) autopilot = !autopilot;
            else if (event.key == Key::N) northUp = !northUp;
            else if (event.key == Key::L) labels = !labels;
            else if (event.key == Key::M) multipath = !multipath;
            else if (event.key >= Key::NUM_1 && event.key <= Key::NUM_4) rangeIndex = static_cast<int>(event.key) - static_cast<int>(Key::NUM_1);
        });

        auto drawPpi = [&] {
            ppi.style.showLabels = labels;
            ppi.draw(radar->image(), simTime, radar->headingDeg(), radar->antennaBearingDeg(), northUp,
                     rangesNm[rangeIndex] * 1852.f);
            updateUsvPanel(0, ppi.rgba().data(), ppi.size(), ppi.size());
        };

        auto updateSensors = [&](bool fireSonar) {
            const double radarStarted = emscripten_get_now();
            radar->setSimTime(simTime);
            radar->update(renderer);
            if (auditMode && (sensorPoses.empty() || sensorPoses.back()[0] < simTime)) {
                Vector3 p;
                radar->getWorldPosition(p);
                sensorPoses.push_back({simTime, p.x, p.y, p.z, otterX->position.x, otterX->position.z,
                                       otter->position.x, otter->position.z});
            }
            const double ppiStarted = emscripten_get_now();
            radarMs = ppiStarted - radarStarted;
            ppiMs = 0;
            if (!shotMode && ppiStarted - lastPpiDraw >= 1000.0 / 30.0) {
                drawPpi();
                lastPpiDraw = ppiStarted;
                ppiMs = emscripten_get_now() - ppiStarted;
            }

            sonarTraceMs = sonarFoldMs = 0;
            if (sonar->frameReady() && sonar->takeFrame(sonarFrame)) {
                haveSonarFrame = true;
                ++sonarFrames;
                sonarTraceMs = tracedSonarMs;
                sonarFoldMs = emscripten_get_now() - sonarFoldStarted;
                if (auditMode) sonarPose = foldingSonarPose;
                fan.showLabels = labels;
                fan.draw(sonarFrame, sonar->model.horizontalFov);
                updateUsvPanel(1, fan.rgba().data(), fan.width(), fan.height());
            }
            if (!sonar->folding() && sonar->pingFired() && sonar->pingReady(renderer) && sonar->pingCollectAsync(renderer)) {
                sonarFoldStarted = emscripten_get_now();
                sonarFoldTime = sonar->lastScanTime();
                tracedSonarMs = sonarFoldStarted - sonarTraceStarted;
                if (auditMode) foldingSonarPose = pendingSonarPose;
            }
            constexpr double pingPeriod = 0.1;
            const double sincePingDeadline = simTime - nextPing + 1e-9;
            const bool finalPingStarted = captureStarted > 0 &&
                    ((haveSonarFrame && sonarFrame.time == simTime) || (sonar->folding() && sonarFoldTime == simTime));
            // A new GPU scan can overlap the CPU synthesis of the previous ping.
            if (fireSonar && !finalPingStarted && !sonar->pingFired() && sincePingDeadline >= 0) {
                sonar->model.surfaceMultipath = multipath;
                sonar->setSimTime(simTime);
                sonar->pingBegin(renderer);
                if (sonar->pingFired()) {
                    sonarTraceStarted = emscripten_get_now();
                    if (auditMode) pendingSonarPose = sonar->matrixWorld->elements;
                    // Keep the 10 Hz phase across uneven frame intervals.
                    // If folding took too long, skip expired deadlines.
                    nextPing += (1 + std::floor(sincePingDeadline / pingPeriod)) * pingPeriod;
                }
            }
        };

        canvas.animate([&] {
            const double now = emscripten_get_now();
            if (warmingTerrain) {
                if (terrainWarmStart == 0) terrainWarmStart = now;
                terrain->update(camera.position, {rig.position()});
                const auto state = terrain->stats();
                terrainStableFrames = state.tiles > 0 && state.baking == 0 && state.treeSignature == previousTerrain
                        ? terrainStableFrames + 1u : 0u;
                previousTerrain = state.treeSignature;
                warmingTerrain = terrainStableFrames < 20u && now - terrainWarmStart < 60000;
                return;
            }
            if (captureStarted > 0) {
                if (!haveSonarFrame || sonarFrame.time != simTime) nextPing = std::min(nextPing, simTime);
                updateSensors(!haveSonarFrame || sonarFrame.time != simTime);
                const auto status = rig.readout();
                if (capture.delivered && !capture.rgb.empty() && haveSonarFrame && sonarFrame.time == simTime && !sonar->pingFired() &&
                    !sonar->folding() && radar->scansCollected() > 0 && radar->pendingSpokes() == 0) {
                    drawPpi();
                    if (auditMode) {
                        try {
                            usvtruth::write("/usv_audit.bin", *terrain, *ocean, *radar, *sonar, sonarFrame, sonarPose,
                                            sensorPoses, radarTargets, sonarTargets);
                        } catch (const std::exception& error) {
                            showUsvError(error.what());
                            emscripten_cancel_main_loop();
                            return;
                        }
                    }
                    finishUsvShot(capture.rgb.data(), capture.width, capture.height, simTime, rig.position().x,
                                  rig.position().y, rig.position().z, status.headingDeg, status.trimDeg,
                                  status.rollDeg, static_cast<int>(radar->scansCollected()),
                                  sonarFrames, camera.position.x, camera.position.y,
                                  camera.position.z, viewTarget.x, viewTarget.y, viewTarget.z, auditMode);
                    capture.rgb.clear();
                    emscripten_cancel_main_loop();
                } else if ((capture.delivered && capture.rgb.empty()) || now - captureStarted > 30000) {
                    showUsvError("Falha na captura WebGPU: o quadro ou os sensores não ficaram disponíveis.");
                    emscripten_cancel_main_loop();
                }
                return;
            }
            const double frameStep = shotMode ? 1.0 / 30.0 : std::clamp(clock.getDelta(), 1.f / 240.f, 0.25f);
            const double nextTime = shotMode && simTime + frameStep + 1e-9 >= shotTime
                    ? shotTime : simTime + frameStep;
            const float dt = static_cast<float>(nextTime - simTime);
            simTime = nextTime;
            const bool uiCapturesKeyboard = shotMode || ImGui::GetIO().WantCaptureKeyboard;
            const bool manualInput = !uiCapturesKeyboard &&
                                     (canvas.isKeyDown(Key::W) || canvas.isKeyDown(Key::S) ||
                                      canvas.isKeyDown(Key::A) || canvas.isKeyDown(Key::D));
            if (manualInput) autopilot = false;
            if (autopilot) {
                uiSteeringCommand.reset();
                const float routeDistance = route.nearest(rig.position());
                const auto target = route.at(routeDistance + 35.f);
                const auto status = rig.readout();
                const float heading = status.headingDeg * PI / 180.f;
                const float wanted = std::atan2(-(target.z - rig.position().z), target.x - rig.position().x);
                rig.setSteering(std::clamp(-1.4f * wrap(wanted - heading), -rig.steeringLimit(), rig.steeringLimit()));
                const float error = 4.f - status.surgeSpeed;
                throttleIntegral = std::clamp(throttleIntegral + 0.04f * dt * error, -0.2f, 0.4f);
                rig.setThrottle(std::clamp(0.18f + throttleIntegral + 0.06f * error, 0.f, 0.7f));
            } else {
                if (!uiCapturesKeyboard && canvas.isKeyDown(Key::W)) rig.setThrottle(rig.throttle() + 0.5f * dt);
                if (!uiCapturesKeyboard && canvas.isKeyDown(Key::S)) rig.setThrottle(rig.throttle() - 0.5f * dt);
                const float steer = !uiCapturesKeyboard
                        ? (canvas.isKeyDown(Key::D) ? 1.f : 0.f) - (canvas.isKeyDown(Key::A) ? 1.f : 0.f)
                        : 0.f;
                if (steer != 0.f) {
                    uiSteeringCommand.reset();
                    rig.setSteering(steer * rig.steeringLimit());
                } else {
                    rig.setSteering(uiSteeringCommand.value_or(0.f));
                }
            }
            rig.advance(dt, std::max(1, static_cast<int>(std::ceil(dt * 240.f))));
            rig.place(*boat);
            if (jetSteering) jetSteering->rotation.y = rig.steering();
            rig.updateFootprint(*ocean);
            ocean->warpToward(rig.position().x, rig.position().z, 0.07f);
            Vector3 forward(1, 0, 0);
            forward.applyQuaternion(rig.orientation());
            ocean->clearWakeSources();
            wash.update(dt, rig.position(), forward, rig.velocity(), rig.propulsors());

            const float trafficAngle = 0.012f * static_cast<float>(simTime) + 1.f;
            const Vector3 otterXPosition(430.f + 210.f * std::cos(trafficAngle), 0.f,
                                         690.f + 210.f * std::sin(trafficAngle));
            floatOnSea(*otterX, *ocean, otterXPosition, std::atan2(-std::cos(trafficAngle), -std::sin(trafficAngle)),
                       0.365f);
            const float shuttlePhase = 0.004f * static_cast<float>(simTime) * 2.f * PI;
            const float shuttle = 0.5f * (1.f - std::cos(shuttlePhase));
            const auto otterPosition = route.at(route.total * 0.62f + 300.f * shuttle);
            floatOnSea(*otter, *ocean, Vector3(otterPosition).add(Vector3(0, 0, -45)),
                       std::sin(shuttlePhase) >= 0.f ? PI : 0.f, 0.25f);
            for (std::size_t i = 0; i < buoys.size(); ++i) {
                const auto& p = buoyPositions[i];
                buoys[i]->position.set(p.x, ocean->sampleHeight(p.x, p.z) - 0.35f, p.z);
            }

            if (orbitView) {
                const Vector3 anchor(rig.position().x, rig.position().y + 1.f, rig.position().z);
                camera.position.add(Vector3(anchor).sub(orbit.target));
                orbit.target.copy(anchor);
                orbit.update();
                viewTarget.copy(orbit.target);
            } else {
                viewTarget.copy(rig.position()).addScaledVector(forward, 14.f);
                viewTarget.y = 0.5f;
                if (queryTarget) viewTarget.copy(*queryTarget);
                const float yaw = std::atan2(forward.x, forward.z);
                chaseYaw = chaseYaw.value_or(yaw);
                *chaseYaw += wrap(yaw - *chaseYaw) * (1.f - std::exp(-dt / 1.5f));
                const float chase = *chaseYaw + 205.f * PI / 180.f;
                camera.position.copy(queryEye.value_or(Vector3(rig.position().x + 19.f * std::sin(chase), 7.5f,
                                                                rig.position().z + 19.f * std::cos(chase))));
                camera.lookAt(viewTarget);
            }
            const double terrainStarted = emscripten_get_now();
            terrain->update(camera.position, {rig.position()});
            const double terrainMs = emscripten_get_now() - terrainStarted;

            renderer.setSimTime(simTime);
            webgpuRain.update(*weather, simTime, camera.position);
            renderer.setRain(webgpuRain);
            if (shotMode && simTime >= shotTime) {
                captureStarted = now;
                renderer.captureAsync([&capture](std::vector<unsigned char> rgb, int w, int h) {
                    capture.rgb = std::move(rgb);
                    capture.width = w;
                    capture.height = h;
                    capture.delivered = true;
                });
            }
            if (!shotMode) {
                ui.render();
                orbit.enabled = orbitView && !ImGui::GetIO().WantCaptureMouse;
            }
            const double renderStarted = emscripten_get_now();
            renderer.render(*scene, camera);
            const double renderMs = emscripten_get_now() - renderStarted;
            updateSensors(true);

            const double frameMs = emscripten_get_now() - frameStarted;
            frameStarted = emscripten_get_now();
            const auto status = rig.readout();
            updateUsvStatus(status.surgeSpeed, std::fmod(status.headingDeg + 360.f, 360.f), autopilot,
                            frameMs > 0 ? 1000.0 / frameMs : 0, renderer.renderScale(),
                            static_cast<int>(radar->scansCollected()), sonarFrames,
                            renderer.statusMessage().c_str(), camera.position.x, camera.position.y, camera.position.z,
                            viewTarget.x, viewTarget.y, viewTarget.z, rangeIndex, rainEnabled,
                            ImGui::GetIO().WantCaptureMouse, frameMs, radar->antennaBearingDeg(),
                            static_cast<int>(radar->pendingSpokes()), terrainMs, renderMs, radarMs, ppiMs,
                            sonarTraceMs, sonarFoldMs);
        });
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        showUsvError(error.what());
        return 1;
    }
}
