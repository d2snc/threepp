// Backend-neutral ray-query contract used by active sensors.
//
// VulkanRenderer implements it with the device TLAS and WebGPURenderer with
// its software BVH. Keeping this interface below the sensor models means the
// radar/sonar equations, clocks and displays do not know which graphics API
// produced their geometric returns.

#ifndef THREEPP_SENSORRAYTRACER_HPP
#define THREEPP_SENSORRAYTRACER_HPP

#include "threepp/helpers/LidarTypes.hpp"

#include <cstdint>
#include <vector>

namespace threepp {

    class Object3D;

    class SensorRayTracer {

    public:
        static constexpr int kNoScan = -1;

        virtual void scanLidar(const std::vector<LidarBeam>& beams,
                               std::vector<LidarReturn>& results,
                               const LidarParams& params = {},
                               std::vector<LidarReturn>* cleanResults = nullptr) = 0;

        [[nodiscard]] virtual int scanLidarBegin(const std::vector<LidarBeam>& beams,
                                                 const LidarParams& params = {}) = 0;

        // Poll without waiting. A non-negative handle is settled both when
        // the scan is ready and when it expired. Collect distinguishes them.
        [[nodiscard]] virtual bool scanLidarReady(int handle) const = 0;

        virtual bool scanLidarCollect(int handle,
                                      std::vector<LidarReturn>& results,
                                      std::vector<LidarReturn>* cleanResults = nullptr) = 0;

        virtual void setObjectInstanceId(const Object3D& object, std::uint32_t instanceId) = 0;

        virtual ~SensorRayTracer() = default;
    };

}// namespace threepp

#endif// THREEPP_SENSORRAYTRACER_HPP
