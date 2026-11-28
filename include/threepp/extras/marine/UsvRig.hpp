// Six-degree-of-freedom USV strip-hull dynamics shared by native and WebGPU demos.

#ifndef THREEPP_EXTRAS_MARINE_USVRIG_HPP
#define THREEPP_EXTRAS_MARINE_USVRIG_HPP

#include "threepp/extras/marine/VesselWash.hpp"
#include "threepp/math/Quaternion.hpp"
#include "threepp/math/Vector3.hpp"

#include <filesystem>
#include <functional>
#include <memory>
#include <string>

namespace threepp {

    class Object3D;

    namespace marine {

        struct UsvReadout {
            float headingDeg = 0;
            float trimDeg = 0;
            float rollDeg = 0;
            float draft = 0;
            float surgeSpeed = 0;
        };

        /**
         * Bonjean-strip rigid body used by the USV examples.
         *
         * The height callback is deliberately renderer independent. WebGPU's
         * Ocean supplies its last asynchronously read field while tests can use
         * a flat or analytic surface.
         */
        class UsvRig {

        public:
            using HeightSampler = std::function<float(float worldX, float worldZ, unsigned cascadeMask)>;

            UsvRig(std::string boat, const std::filesystem::path& assetDirectory,
                   HeightSampler heightSampler, std::string loadCondition = {});
            ~UsvRig();

            UsvRig(const UsvRig&) = delete;
            UsvRig& operator=(const UsvRig&) = delete;

            void seat(float worldX, float worldZ, float headingRadians);
            void advance(float seconds, unsigned substeps = 1);
            void place(Object3D& object) const;
            // Fit the water plane through the last hydrostatic strip samples.
            void updateFootprint(DisplacedMesh& ocean) const;
            [[nodiscard]] std::vector<VesselWash::Propulsor> propulsors() const;

            void setTarget(float worldX, float worldZ, float headingRadians,
                           float velocityX = 0, float velocityZ = 0,
                           float headingRate = 0, float accelerationX = 0,
                           float accelerationZ = 0);

            void setDriveEnabled(bool enabled);
            [[nodiscard]] bool driveEnabled() const;
            void setThrottle(float command);
            void setSteering(float radians);
            void setReverseBucket(float command);
            void setBowThruster(float command);

            [[nodiscard]] float throttle() const;
            [[nodiscard]] float steering() const;
            [[nodiscard]] float steeringLimit() const;
            [[nodiscard]] float topSpeed() const;
            [[nodiscard]] float mass() const;
            [[nodiscard]] const Vector3& centreOfMass() const;
            [[nodiscard]] const Vector3& position() const;
            [[nodiscard]] const Vector3& velocity() const;
            [[nodiscard]] const Vector3& angularVelocity() const;
            [[nodiscard]] const Quaternion& orientation() const;
            [[nodiscard]] Vector3 toWorld(const Vector3& vesselPoint) const;
            [[nodiscard]] UsvReadout readout() const;

        private:
            struct Impl;
            std::unique_ptr<Impl> pimpl_;
        };

    }// namespace marine

}// namespace threepp

#endif// THREEPP_EXTRAS_MARINE_USVRIG_HPP
