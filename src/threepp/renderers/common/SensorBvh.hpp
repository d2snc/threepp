// CPU builder/reference tracer for the stackless BVH consumed by WebGPU.

#ifndef THREEPP_RENDERERS_COMMON_SENSORBVH_HPP
#define THREEPP_RENDERERS_COMMON_SENSORBVH_HPP

#include "threepp/math/Vector3.hpp"

#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <vector>

namespace threepp::sensor {

    struct SourceTriangle {
        Vector3 a;
        Vector3 b;
        Vector3 c;
        std::int32_t instanceId = -1;
        std::uint32_t materialIndex = 0;
        std::uint32_t primitiveIndex = 0;
    };

    // The layout deliberately mirrors WGSL: two vec3+u32 rows followed by one
    // u32 and padding to the next 16-byte boundary.
    struct alignas(16) BvhNode {
        float minX = 0, minY = 0, minZ = 0;
        std::uint32_t first = 0;
        float maxX = 0, maxY = 0, maxZ = 0;
        std::uint32_t count = 0;// zero = branch
        std::uint32_t escape = 0;
        std::uint32_t pad0 = 0, pad1 = 0, pad2 = 0;
    };

    struct alignas(16) BvhTriangle {
        float ax = 0, ay = 0, az = 0;
        std::uint32_t instanceId = 0;
        float e1x = 0, e1y = 0, e1z = 0;
        std::uint32_t materialIndex = 0;
        float e2x = 0, e2y = 0, e2z = 0;
        std::uint32_t primitiveIndex = 0;
    };

    static_assert(sizeof(BvhNode) == 48);
    static_assert(sizeof(BvhTriangle) == 48);

    struct BvhHit {
        float distance = std::numeric_limits<float>::infinity();
        Vector3 position;
        Vector3 normal;
        std::int32_t instanceId = -1;
        std::uint32_t materialIndex = 0;
        std::uint32_t primitiveIndex = 0;
    };

    class SensorBvh {

    public:
        explicit SensorBvh(std::vector<SourceTriangle> triangles, std::uint32_t leafSize = 4);

        [[nodiscard]] const std::vector<BvhNode>& nodes() const { return nodes_; }
        [[nodiscard]] const std::vector<BvhTriangle>& triangles() const { return triangles_; }
        [[nodiscard]] bool empty() const { return triangles_.empty(); }
        [[nodiscard]] Vector3 boundsMin() const {
            return nodes_.empty() ? Vector3{} : Vector3(nodes_[0].minX, nodes_[0].minY, nodes_[0].minZ);
        }
        [[nodiscard]] Vector3 boundsMax() const {
            return nodes_.empty() ? Vector3{} : Vector3(nodes_[0].maxX, nodes_[0].maxY, nodes_[0].maxZ);
        }

        [[nodiscard]] std::optional<BvhHit> trace(const Vector3& origin,
                                                  const Vector3& direction,
                                                  float minDistance = 0.f,
                                                  float maxDistance = std::numeric_limits<float>::infinity()) const;

    private:
        std::vector<SourceTriangle> source_;
        std::vector<BvhNode> nodes_;
        std::vector<BvhTriangle> triangles_;
        std::uint32_t leafSize_ = 4;

        std::uint32_t build(std::uint32_t begin, std::uint32_t end);
    };

    struct TlasSource {
        Vector3 min;
        Vector3 max;
        std::uint32_t instanceIndex = 0;
    };

    /** Stackless SAH BVH over transformed instance bounds. */
    class SensorTlas {

    public:
        explicit SensorTlas(std::vector<TlasSource> instances, std::uint32_t leafSize = 4);

        // Refit the same topology with new bounds indexed by instanceIndex.
        void refit(std::span<const TlasSource> bounds);

        [[nodiscard]] const std::vector<BvhNode>& nodes() const { return nodes_; }
        [[nodiscard]] const std::vector<std::uint32_t>& instanceIndices() const { return instanceIndices_; }
        [[nodiscard]] bool empty() const { return nodes_.empty(); }

    private:
        std::vector<TlasSource> source_;
        std::vector<BvhNode> nodes_;
        std::vector<std::uint32_t> instanceIndices_;
        std::uint32_t leafSize_ = 4;

        std::uint32_t build(std::uint32_t begin, std::uint32_t end);
    };

}// namespace threepp::sensor

#endif// THREEPP_RENDERERS_COMMON_SENSORBVH_HPP
