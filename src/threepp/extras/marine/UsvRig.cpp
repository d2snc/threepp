#include "threepp/extras/marine/UsvRig.hpp"

#include "threepp/core/Object3D.hpp"
#include "threepp/objects/DisplacedMesh.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <utility>
#include <vector>

using json = nlohmann::json;

namespace threepp::marine {

    namespace {

        constexpr float kPi = 3.14159265358979323846f;
        constexpr unsigned kBuoyMask = 0b011;

        float radians(float degrees) { return degrees * kPi / 180.f; }
        float degrees(float value) { return value * 180.f / kPi; }
        float clamp01(float value) { return std::clamp(value, 0.f, 1.f); }
        float smoothstep(float a, float b, float value) {
            const float t = clamp01((value - a) / (b - a));
            return t * t * (3.f - 2.f * t);
        }
        float wrap(float value) {
            value = std::fmod(value + kPi, 2.f * kPi);
            if (value < 0) value += 2.f * kPi;
            return value - kPi;
        }
        float slew(float value, float target, float rate, float seconds) {
            return value + std::clamp(target - value, -rate * seconds, rate * seconds);
        }
        json readJson(const std::filesystem::path& path) {
            std::ifstream stream(path);
            if (!stream) throw std::runtime_error("UsvRig: cannot read " + path.string());
            json value;
            stream >> value;
            return value;
        }
        Vector3 jsonVector(const json& value) {
            return {value.at(0).get<float>(), value.at(1).get<float>(), value.at(2).get<float>()};
        }
        Vector3 mul(const Quaternion& rotation, const Vector3& value) {
            return Vector3(value).applyQuaternion(rotation);
        }
        Vector3 mulT(const Quaternion& rotation, const Vector3& value) {
            Quaternion inverse = rotation.clone().conjugate();
            return Vector3(value).applyQuaternion(inverse);
        }
        Vector3 divide(const Vector3& a, const Vector3& b) {
            return {a.x / b.x, a.y / b.y, a.z / b.z};
        }
        Vector3 componentMultiply(const Vector3& a, const Vector3& b) {
            return {a.x * b.x, a.y * b.y, a.z * b.z};
        }
        void addPointLoad(Vector3& forceSum, Vector3& momentSum, const Vector3& force,
                          const Vector3& at, const Vector3& centreOfMass) {
            forceSum.add(force);
            Vector3 moment;
            moment.crossVectors(Vector3(at).sub(centreOfMass), force);
            momentSum.add(moment);
        }

    }// namespace

    struct UsvRig::Impl {
        explicit Impl(std::string boat, const std::filesystem::path& directory,
                      HeightSampler sampler, std::string condition)
            : boat(std::move(boat)), sample(std::move(sampler)) {
            if (!sample) sample = [](float, float, unsigned) { return 0.f; };
            const auto spec = readJson(directory / (this->boat + "_spec.json"));
            const auto hydro = readJson(directory / (this->boat + "_hydro.json"));
            if (condition.empty()) condition = spec.at("mass").at("design_condition").get<std::string>();

            rho = hydro.at("rho").get<float>();
            gravity = hydro.at("g").get<float>();
            const auto accumulateItems = [&](const json& items) {
                for (const auto& item: items) {
                    const float itemMass = item.at("mass").get<float>();
                    massValue += itemMass;
                    centreOfMassValue.addScaledVector(jsonVector(item.at("centroid")), itemMass);
                }
            };
            accumulateItems(spec.at("mass").at("budget"));
            accumulateItems(spec.at("mass").at("conditions").at(condition).at("extra"));
            centreOfMassValue.multiplyScalar(1.f / massValue);

            const auto& design = hydro.at("conditions").at(condition);
            designWaterline = design.at("waterline_y_at_x0").get<float>();
            designTrim = radians(design.at("trim_deg").get<float>());
            lowest = spec.at("principal").at("lowest_point_y").get<float>();
            const auto& gyr = spec.at("mass").at("gyradius");
            const auto& strip = spec.value("strip_model", json::object());
            const float rollAdded = strip.value("roll_added", 0.25f);
            effectiveMass.set(massValue * 1.05f, massValue * 1.80f, massValue * 1.60f);
            effectiveInertia.set(
                    massValue * std::pow(gyr.at("roll").get<float>(), 2.f) * (1.f + rollAdded),
                    massValue * std::pow(gyr.at("yaw").get<float>(), 2.f) * 1.30f,
                    massValue * std::pow(gyr.at("pitch").get<float>(), 2.f) * 1.60f);

            const auto& bonjean = hydro.at("bonjean");
            stationX = bonjean.at("station_x").get<std::vector<float>>();
            stationDx = bonjean.at("station_dx").get<float>();
            const auto heights = bonjean.at("heights").get<std::vector<float>>();
            height0 = heights.front();
            heightStep = heights.at(1) - heights.front();
            heightCount = heights.size();
            areaHalf = bonjean.at("area_half").get<std::vector<std::vector<float>>>();
            zCentreHalf = bonjean.at("zc_half").get<std::vector<std::vector<float>>>();
            yCentreHalf = bonjean.at("yc_half").get<std::vector<std::vector<float>>>();
            water.assign(stationX.size() * 2u, 0.f);
            waterLocations.resize(water.size());
            immersedArea.assign(stationX.size() * 2u, 0.f);
            if (strip.contains("probe_z")) probeZ = strip.at("probe_z").get<float>();
            else probeZ = 0.314f * design.at("bwl").get<float>();
            const auto footprint = strip.value("footprint", json::object());
            footprintHalfLength = footprint.value("half_length", 0.5f * design.at("lwl").get<float>());
            footprintHalfBeam = footprint.value("half_beam", 0.42f * design.at("bwl").get<float>());
            footprintCenter = footprint.value("x_centre", design.at("lcf").get<float>());

            const float restoring = rho * gravity;
            const float kHeave = restoring * design.at("waterplane_area").get<float>();
            const float kRoll = restoring * design.at("displacement_m3").get<float>() *
                                design.at("gm_t").get<float>();
            const float kPitch = restoring * design.at("displacement_m3").get<float>() *
                                 design.at("gm_l").get<float>();
            cHeave = 2.f * 0.35f * std::sqrt(kHeave * effectiveMass.y);
            cRoll = 2.f * strip.value("roll_zeta", 0.15f) * std::sqrt(kRoll * effectiveInertia.x);
            cPitch = 2.f * 0.45f * std::sqrt(kPitch * effectiveInertia.z);
            liftRollArm = kRoll / (massValue * gravity * 0.45f);

            const auto& propulsion = spec.at("propulsion");
            const auto& jet = propulsion.at("waterjet");
            bollardThrust = jet.at("bollard_thrust_n").get<float>();
            topSpeedValue = propulsion.at("top_speed_mps").get<float>();
            jetAt = jsonVector(jet.at("thrust_point"));
            nozzleRadius = jet.at("tailpipe").at("radius").at(0).get<float>();
            steeringMaxValue = radians(jet.at("steering").at("limit_deg").get<float>());
            bucketMax = radians(jet.at("reverse_bucket").at("limit_deg").at(1).get<float>());
            bowThrusterAt = jsonVector(propulsion.at("bow_thruster").at("position"));
            bowThrusterForce = propulsion.at("bow_thruster").at("thrust_n").get<float>();
            bowThrusterRadius = propulsion.at("bow_thruster").at("tunnel_radius").get<float>();
            const float trimPlane = radians(3.5f);
            resistanceQuad = (thrustMax(topSpeedValue) - massValue * gravity * std::sin(trimPlane) -
                              80.f * topSpeedValue) /
                             (topSpeedValue * topSpeedValue);
        }

        std::string boat;
        HeightSampler sample;
        float rho = 1025.f, gravity = 9.81f, massValue = 0;
        Vector3 centreOfMassValue, effectiveMass, effectiveInertia;
        float designWaterline = 0, designTrim = 0, lowest = 0;
        std::vector<float> stationX;
        std::vector<std::vector<float>> areaHalf, zCentreHalf, yCentreHalf;
        std::vector<float> water;
        std::vector<Vector3> waterLocations;
        std::vector<float> immersedArea;
        float stationDx = 0, height0 = 0, heightStep = 0, probeZ = 0;
        float footprintHalfLength = 0, footprintHalfBeam = 0, footprintCenter = 0;
        std::size_t heightCount = 0;
        float cHeave = 0, cRoll = 0, cPitch = 0, liftRollArm = 0;
        Vector3 positionValue, velocityValue, angularVelocityValue;
        Quaternion orientationValue;
        Vector3 target, targetVelocity, targetAcceleration;
        float targetHeadingRate = 0;
        bool powered = false;
        float throttleValue = 0, throttleCommand = 0;
        float steeringValue = 0, steeringCommand = 0;
        float bucketValue = 0, bucketCommand = 0, bowThruster = 0;
        float bollardThrust = 0, topSpeedValue = 0, steeringMaxValue = 0, bucketMax = 0;
        Vector3 jetAt, bowThrusterAt;
        float bowThrusterForce = 0, resistanceQuad = 0, nozzleRadius = 0, bowThrusterRadius = 0;
        float buoyancyValue = 0, surge = 0;

        [[nodiscard]] Vector3 forward() const { return mul(orientationValue, {1, 0, 0}); }
        [[nodiscard]] Vector3 up() const { return mul(orientationValue, {0, 1, 0}); }
        [[nodiscard]] Vector3 starboard() const { return mul(orientationValue, {0, 0, 1}); }

        [[nodiscard]] float heading() const {
            const auto f = forward();
            return std::atan2(-f.z, f.x);
        }
        [[nodiscard]] float trim() const { return std::asin(std::clamp(forward().y, -1.f, 1.f)); }
        [[nodiscard]] float roll() const {
            return std::atan2(-starboard().y, up().y);
        }
        [[nodiscard]] Vector3 toWorld(const Vector3& point) const {
            return Vector3(positionValue).add(mul(orientationValue, Vector3(point).sub(centreOfMassValue)));
        }

        void sampleWater() {
            const auto f = forward();
            const auto u = up();
            const auto s = starboard();
            const std::size_t count = stationX.size();
            for (std::size_t sideIndex = 0; sideIndex < 2; ++sideIndex) {
                const float side = sideIndex == 0 ? 1.f : -1.f;
                for (std::size_t i = 0; i < count; ++i) {
                    Vector3 point(positionValue);
                    point.addScaledVector(f, stationX[i] - centreOfMassValue.x);
                    point.addScaledVector(u, -centreOfMassValue.y);
                    point.addScaledVector(s, side * probeZ - centreOfMassValue.z);
                    const auto index = sideIndex * count + i;
                    waterLocations[index] = point;
                    water[index] = sample(point.x, point.z, kBuoyMask);
                }
            }
        }

        std::pair<Vector3, Vector3> buoyancy() {
            const auto f = forward();
            const auto u = up();
            const auto s = starboard();
            Vector3 worldMoment;
            float total = 0;
            const std::size_t count = stationX.size();
            for (std::size_t sideIndex = 0; sideIndex < 2; ++sideIndex) {
                const float side = sideIndex == 0 ? 1.f : -1.f;
                for (std::size_t i = 0; i < count; ++i) {
                    const float rx = stationX[i] - centreOfMassValue.x;
                    const float rz = side * probeZ - centreOfMassValue.z;
                    const float vesselWaterY = centreOfMassValue.y +
                                               (water[sideIndex * count + i] - positionValue.y -
                                                f.y * rx - s.y * rz) /
                                                       std::max(u.y, 0.3f);
                    const float table = std::clamp((vesselWaterY - height0) / heightStep, 0.f,
                                                   static_cast<float>(heightCount) - 1.001f);
                    const auto lower = static_cast<std::size_t>(table);
                    const float fraction = table - static_cast<float>(lower);
                    const auto interpolate = [&](const std::vector<std::vector<float>>& values) {
                        return values[i][lower] + (values[i][lower + 1] - values[i][lower]) * fraction;
                    };
                    const float area = interpolate(areaHalf);
                    immersedArea[sideIndex * count + i] = area;
                    const float zc = interpolate(zCentreHalf);
                    const float yc = interpolate(yCentreHalf);
                    const float force = rho * gravity * stationDx * area;
                    total += force;
                    Vector3 arm;
                    arm.addScaledVector(f, stationX[i] - centreOfMassValue.x);
                    arm.addScaledVector(u, yc - centreOfMassValue.y);
                    arm.addScaledVector(s, side * zc - centreOfMassValue.z);
                    worldMoment.x -= arm.z * force;
                    worldMoment.z += arm.x * force;
                }
            }
            buoyancyValue = total;
            return {{0, total - massValue * gravity, 0}, worldMoment};
        }

        float thrustMax(float speed) const {
            return bollardThrust * (1.f - 0.45f * std::clamp(speed / topSpeedValue, 0.f, 1.3f));
        }
        float resistance(float speed) const {
            const float magnitude = std::abs(speed);
            const float result = 80.f * magnitude + resistanceQuad * magnitude * magnitude +
                                 1600.f * std::exp(-std::pow((magnitude - 4.2f) / 1.8f, 2.f));
            return std::copysign(result, speed);
        }

        std::pair<Vector3, Vector3> dpLoads(const Vector3& bodyVelocity) const {
            constexpr float wn = 0.35f, wnYaw = 0.5f, zeta = 0.9f;
            Vector3 acceleration(
                    targetAcceleration.x + wn * wn * (target.x - positionValue.x) +
                            2.f * zeta * wn * (targetVelocity.x - velocityValue.x),
                    0,
                    targetAcceleration.z + wn * wn * (target.z - positionValue.z) +
                            2.f * zeta * wn * (targetVelocity.z - velocityValue.z));
            acceleration.multiplyScalar(massValue * 1.3f);
            Vector3 bodyForce = mulT(orientationValue, acceleration);
            bodyForce.y -= cHeave * bodyVelocity.y;
            const float yawMoment = effectiveInertia.y *
                                    (wnYaw * wnYaw * wrap(target.y - heading()) +
                                     2.f * zeta * wnYaw * (targetHeadingRate - angularVelocityValue.y));
            return {bodyForce, {-cRoll * angularVelocityValue.x, yawMoment,
                                -cPitch * angularVelocityValue.z}};
        }

        std::pair<Vector3, Vector3> driveLoads(const Vector3& bodyVelocity) const {
            const float speed = bodyVelocity.x;
            const float heave = bodyVelocity.y;
            const float sway = bodyVelocity.z;
            const float wet = clamp01(buoyancyValue / (0.35f * massValue * gravity));
            const float upright = clamp01(up().y * 2.f);
            const float trimDegrees = degrees(trim());
            const float bank = roll();
            float aftArea = 0;
            for (std::size_t sideIndex = 0; sideIndex < 2; ++sideIndex) {
                for (std::size_t i = 0; i < stationX.size(); ++i) {
                    if (stationX[i] > -2.2f && stationX[i] < -1.4f) {
                        aftArea += immersedArea[sideIndex * stationX.size() + i];
                    }
                }
            }
            const float jetWet = clamp01(aftArea / 0.25f) * upright;
            Vector3 force, moment;
            addPointLoad(force, moment, {-resistance(speed) * wet, -cHeave * heave, 0},
                         centreOfMassValue, centreOfMassValue);
            addPointLoad(force, moment,
                         {0, 0, -(1500.f * (std::abs(speed) + 1.f) * sway +
                                  3000.f * sway * std::abs(sway)) * wet},
                         {centreOfMassValue.x, 0.35f, centreOfMassValue.z}, centreOfMassValue);
            const float lift = massValue * gravity * 0.45f * smoothstep(2.5f, 9.f, speed) * wet *
                               upright * std::clamp((trimDegrees + 1.5f) / 5.f, 0.f, 1.4f);
            const float centreX = centreOfMassValue.x + std::clamp(0.8f - 0.22f * (trimDegrees - 2.f), -1.2f, 1.f);
            const float centreZ = std::clamp(liftRollArm * bank, -0.8f, 0.8f);
            addPointLoad(force, moment, {0, lift, 0},
                         {centreX, centreOfMassValue.y, centreZ}, centreOfMassValue);
            const float axial = throttleValue * thrustMax(speed) * (1.f - 1.6f * bucketValue) * jetWet;
            addPointLoad(force, moment,
                         {axial * std::cos(steeringValue), 0, -axial * std::sin(steeringValue)},
                         jetAt, centreOfMassValue);
            addPointLoad(force, moment,
                         {0, 0, bowThrusterForce * bowThruster * std::max(0.f, 1.f - std::abs(speed) / 3.f) * wet},
                         bowThrusterAt, centreOfMassValue);
            moment.x += -cRoll * angularVelocityValue.x - 1200.f * speed * angularVelocityValue.y * wet;
            moment.y += -(575.f * (std::abs(speed) + 1.f) * angularVelocityValue.y +
                          32000.f * angularVelocityValue.y * std::abs(angularVelocityValue.y)) *
                        std::max(wet, 0.2f);
            moment.z += -cPitch * angularVelocityValue.z +
                        15000.f * std::exp(-std::pow((speed - 4.2f) / 2.f, 2.f)) * wet *
                                std::clamp(1.f - trimDegrees / 8.f, 0.f, 1.f);
            return {force, moment};
        }

        void tick(float seconds) {
            throttleValue = slew(throttleValue, throttleCommand, 0.8f, seconds);
            steeringValue = slew(steeringValue, steeringCommand, steeringMaxValue / 0.7f, seconds);
            bucketValue = slew(bucketValue, bucketCommand, 1.f / 0.8f, seconds);
        }

        void step(float seconds) {
            const auto [worldForce, worldMoment] = buoyancy();
            const Vector3 bodyVelocity = mulT(orientationValue, velocityValue);
            surge = bodyVelocity.x;
            const auto [otherForce, otherMoment] = powered ? driveLoads(bodyVelocity) : dpLoads(bodyVelocity);
            Vector3 bodyForce = mulT(orientationValue, worldForce).add(otherForce);
            Vector3 bodyMoment = mulT(orientationValue, worldMoment).add(otherMoment);
            velocityValue.addScaledVector(mul(orientationValue, divide(bodyForce, effectiveMass)), seconds);
            positionValue.addScaledVector(velocityValue, seconds);

            const Vector3 angularMomentum = componentMultiply(effectiveInertia, angularVelocityValue);
            Vector3 gyroscopic;
            gyroscopic.crossVectors(angularVelocityValue, angularMomentum);
            const Vector3 angularAcceleration = divide(Vector3(bodyMoment).sub(gyroscopic), effectiveInertia);
            angularVelocityValue.addScaledVector(angularAcceleration, seconds);
            const float angle = angularVelocityValue.length() * seconds;
            if (angle > 1e-12f) {
                Quaternion delta;
                delta.setFromAxisAngle(Vector3(angularVelocityValue).normalize(), angle);
                orientationValue.multiply(delta).normalize();
            }
        }
    };

    UsvRig::UsvRig(std::string boat, const std::filesystem::path& assetDirectory,
                   HeightSampler sampler, std::string loadCondition)
        : pimpl_(std::make_unique<Impl>(std::move(boat), assetDirectory,
                                       std::move(sampler), std::move(loadCondition))) {}
    UsvRig::~UsvRig() = default;

    void UsvRig::seat(float worldX, float worldZ, float headingRadians) {
        Quaternion yaw, trim;
        yaw.setFromAxisAngle({0, 1, 0}, headingRadians);
        trim.setFromAxisAngle({0, 0, 1}, pimpl_->designTrim);
        pimpl_->orientationValue.multiplyQuaternions(yaw, trim).normalize();
        pimpl_->positionValue.set(worldX, 0, worldZ);
        pimpl_->sampleWater();
        float mean = 0;
        for (const float height: pimpl_->water) mean += height;
        mean /= static_cast<float>(pimpl_->water.size());
        const Vector3 waterline = mul(pimpl_->orientationValue,
                                      Vector3(0, pimpl_->designWaterline, 0).sub(pimpl_->centreOfMassValue));
        pimpl_->positionValue.y = mean - waterline.y;
        pimpl_->velocityValue.set(0, 0, 0);
        pimpl_->angularVelocityValue.set(0, 0, 0);
        pimpl_->target.set(worldX, headingRadians, worldZ);
    }

    void UsvRig::advance(float seconds, unsigned substeps) {
        substeps = std::max(1u, substeps);
        pimpl_->sampleWater();
        const float dt = seconds / static_cast<float>(substeps);
        pimpl_->tick(seconds);
        for (unsigned i = 0; i < substeps; ++i) {
            pimpl_->step(dt);
        }
    }

    void UsvRig::place(Object3D& object) const {
        const Vector3 origin = Vector3(pimpl_->positionValue).sub(mul(pimpl_->orientationValue,
                                                                      pimpl_->centreOfMassValue));
        object.position.copy(origin);
        object.quaternion.copy(pimpl_->orientationValue);
    }

    void UsvRig::updateFootprint(DisplacedMesh& ocean) const {
        const auto& rig = *pimpl_;
        const auto center = rig.toWorld({rig.footprintCenter, 0, 0});
        const auto forward = rig.forward();
        const float yaw = std::atan2(forward.x, forward.z);
        auto& footprint = ocean.hullExclusion;
        footprint.centerX = center.x;
        footprint.centerZ = center.z;
        footprint.sinYaw = std::sin(yaw);
        footprint.cosYaw = std::cos(yaw);
        footprint.halfLength = rig.footprintHalfLength;
        footprint.halfBeam = rig.footprintHalfBeam;

        // Centered covariance form of the least-squares fit y = h0 + gx*x + gz*z.
        double x = 0, z = 0, h = 0, xx = 0, xz = 0, zz = 0, xh = 0, zh = 0;
        for (std::size_t i = 0; i < rig.water.size(); ++i) {
            const double dx = double(rig.waterLocations[i].x) - center.x;
            const double dz = double(rig.waterLocations[i].z) - center.z;
            const double height = rig.water[i];
            x += dx;
            z += dz;
            h += height;
            xx += dx * dx;
            xz += dx * dz;
            zz += dz * dz;
            xh += dx * height;
            zh += dz * height;
        }
        const double inverseCount = 1.0 / static_cast<double>(rig.water.size());
        x *= inverseCount;
        z *= inverseCount;
        h *= inverseCount;
        xx = xx * inverseCount - x * x;
        xz = xz * inverseCount - x * z;
        zz = zz * inverseCount - z * z;
        xh = xh * inverseCount - x * h;
        zh = zh * inverseCount - z * h;
        const double det = xx * zz - xz * xz;
        const double gx = det > 1e-12 ? (zz * xh - xz * zh) / det : 0.0;
        const double gz = det > 1e-12 ? (xx * zh - xz * xh) / det : 0.0;
        footprint.centerY = static_cast<float>(h - gx * x - gz * z);
        footprint.pitch = static_cast<float>(std::atan(gx * forward.x + gz * forward.z));
        footprint.roll = static_cast<float>(std::atan(gx * footprint.cosYaw - gz * footprint.sinYaw));
    }

    std::vector<VesselWash::Propulsor> UsvRig::propulsors() const {
        const auto& rig = *pimpl_;
        const float speed = rig.forward().dot(rig.velocityValue);
        const float thrust = rig.powered
                ? rig.throttleValue * rig.thrustMax(speed) * (1.f - 1.6f * rig.bucketValue)
                : rig.resistance(speed);
        const Vector3 bodyThrust(thrust * std::cos(rig.steeringValue), 0, -thrust * std::sin(rig.steeringValue));
        std::vector<VesselWash::Propulsor> result;
        result.push_back({"jet", rig.toWorld(rig.jetAt), mul(rig.orientationValue, bodyThrust), rig.nozzleRadius, true});
        if (std::abs(rig.bowThruster) > 0.05f) {
            result.push_back({"bow_thruster", rig.toWorld(rig.bowThrusterAt),
                              mul(rig.orientationValue, {0, 0, rig.bowThrusterForce * rig.bowThruster}),
                              rig.bowThrusterRadius, false});
        }
        return result;
    }

    void UsvRig::setTarget(float x, float z, float heading, float vx, float vz,
                           float headingRate, float ax, float az) {
        pimpl_->target.set(x, heading, z);
        pimpl_->targetVelocity.set(vx, 0, vz);
        pimpl_->targetAcceleration.set(ax, 0, az);
        pimpl_->targetHeadingRate = headingRate;
    }
    void UsvRig::setDriveEnabled(bool enabled) { pimpl_->powered = enabled; }
    bool UsvRig::driveEnabled() const { return pimpl_->powered; }
    void UsvRig::setThrottle(float command) { pimpl_->throttleCommand = std::clamp(command, 0.f, 1.f); }
    void UsvRig::setSteering(float radians) {
        pimpl_->steeringCommand = std::clamp(radians, -pimpl_->steeringMaxValue, pimpl_->steeringMaxValue);
    }
    void UsvRig::setReverseBucket(float command) { pimpl_->bucketCommand = clamp01(command); }
    void UsvRig::setBowThruster(float command) { pimpl_->bowThruster = std::clamp(command, -1.f, 1.f); }
    float UsvRig::throttle() const { return pimpl_->throttleValue; }
    float UsvRig::steering() const { return pimpl_->steeringValue; }
    float UsvRig::steeringLimit() const { return pimpl_->steeringMaxValue; }
    float UsvRig::topSpeed() const { return pimpl_->topSpeedValue; }
    float UsvRig::mass() const { return pimpl_->massValue; }
    const Vector3& UsvRig::centreOfMass() const { return pimpl_->centreOfMassValue; }
    const Vector3& UsvRig::position() const { return pimpl_->positionValue; }
    const Vector3& UsvRig::velocity() const { return pimpl_->velocityValue; }
    const Vector3& UsvRig::angularVelocity() const { return pimpl_->angularVelocityValue; }
    const Quaternion& UsvRig::orientation() const { return pimpl_->orientationValue; }
    Vector3 UsvRig::toWorld(const Vector3& point) const { return pimpl_->toWorld(point); }
    UsvReadout UsvRig::readout() const {
        float mean = 0;
        for (const float height: pimpl_->water) mean += height;
        mean /= static_cast<float>(pimpl_->water.size());
        return {degrees(pimpl_->heading()), degrees(pimpl_->trim()), degrees(pimpl_->roll()),
                mean - pimpl_->toWorld({0, pimpl_->lowest, 0}).y, pimpl_->surge};
    }

}// namespace threepp::marine
