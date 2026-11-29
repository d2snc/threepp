// SensorRayTracer for the WebGPU backend: radar and sonar rays traced through
// a two-level stackless BVH in a WGSL compute shader (sensor_bvh.wgsl), with
// up to four scans in flight and their hits read back asynchronously.
//
// Each geometry's BLAS is built on the CPU (SensorBvh), uploaded into a shared
// GPU arena and its CPU copy released. The kernel reads BLAS indices relative
// to an instance's offsets, so the arena can be compacted with buffer copies
// when geometries leave the scene; nothing has to stay on the CPU heap.

#ifndef THREEPP_WEBGPU_SENSORS_HPP
#define THREEPP_WEBGPU_SENSORS_HPP

#include "WebGPUPipelines.hpp"

#include "threepp/helpers/LidarTypes.hpp"
#include "threepp/helpers/SensorRayTracer.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/renderers/common/SensorBvh.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace threepp {
    class BufferGeometry;
    class DisplacedMesh;
    class Object3D;
}// namespace threepp

namespace threepp::webgpu {

    class Oceans;

    class Sensors {

    public:
        // Frames a geometry may be absent from the scene before its BLAS is
        // dropped. Short absences (a tile toggled off for a moment) keep it.
        static constexpr std::uint64_t kEvictAfterFrames = 120;

        Sensors();
        ~Sensors();
        Sensors(const Sensors&) = delete;
        Sensors& operator=(const Sensors&) = delete;

        void create(Context& context, Pipelines& pipelines, Oceans& oceans);
        // Drops every GPU object (device loss or re-initialisation). Scans in
        // flight complete as misses.
        void reset();

        void update(Object3D& scene, std::uint64_t frame);

        int beginScan(const std::vector<LidarBeam>& beams, const LidarParams& params);
        [[nodiscard]] bool scanReady(int handle) const;
        bool collectScan(int handle, std::vector<LidarReturn>& results, std::vector<LidarReturn>* cleanResults);

        void setObjectInstanceId(const Object3D& object, std::uint32_t instanceId);

        struct Stats {
            std::size_t geometries = 0;
            std::uint32_t arenaNodes = 0;
            std::uint32_t arenaTriangles = 0;
            std::uint32_t liveNodes = 0;
            std::uint32_t liveTriangles = 0;
            std::uint32_t instances = 0;
            unsigned compactions = 0;
        };
        [[nodiscard]] Stats stats() const;

    private:
        struct SensorGeometry {
            std::unique_ptr<sensor::SensorBvh> bvh;// until uploaded
            Vector3 boundsMin;
            Vector3 boundsMax;
            std::uint32_t nodeCount = 0;
            std::uint32_t triangleCount = 0;
            std::uint32_t nodeOffset = 0;
            std::uint32_t triangleOffset = 0;
            bool resident = false;
            unsigned positionVersion = 0;
            unsigned indexVersion = 0;
            const void* positionSource = nullptr;
            const void* indexSource = nullptr;
            std::uint64_t lastSeen = 0;
        };
        struct alignas(16) GpuInstance {
            std::array<float, 16> model{};
            std::array<float, 16> inverseModel{};
            std::uint32_t nodeOffset = 0;
            std::uint32_t nodeCount = 0;
            std::uint32_t triangleOffset = 0;
            std::int32_t instanceId = -1;
        };
        struct alignas(16) GpuRay {
            float ox = 0, oy = 0, oz = 0, minDistance = 0;
            float dx = 0, dy = 0, dz = 0, maxDistance = 0;
        };
        struct alignas(16) GpuHit {
            float px = 0, py = 0, pz = 0, distance = 0;
            float nx = 0, ny = 0, nz = 0;
            std::int32_t instanceId = -1;
            std::int32_t returnNo = 0;
            std::int32_t returnKind = 0;
            std::uint32_t pad0 = 0, pad1 = 0;
        };
        static_assert(sizeof(GpuInstance) == 144);
        static_assert(sizeof(GpuRay) == 32);
        static_assert(sizeof(GpuHit) == 48);

        struct alignas(16) GpuOcean {
            std::array<std::uint32_t, 4> counts{};
            std::array<std::uint32_t, 4> offsets{};
            std::array<float, 4> tiles{};
            std::array<float, 4> extent{};
            std::array<float, 4> shape{};
            std::array<std::int32_t, 4> ids{-1, 0, 0, 0};
            std::array<std::uint32_t, 4> wake{};
            std::array<std::array<float, 4>, 8> wakePatches{};
            std::array<float, 4> climate{};
            std::array<std::uint32_t, 4> boundsOffsets{};
            std::array<float, 4> minGain{};
            std::array<float, 4> maxGain{};
        };
        static_assert(sizeof(GpuOcean) == 304);

        // One storage buffer of 48-byte records (BvhNode or BvhTriangle).
        struct Arena {
            wgpu::Buffer buffer;
            std::uint32_t capacity = 0;// records the buffer holds
            std::uint32_t used = 0;    // append cursor
            std::uint32_t live = 0;    // records of resident geometries
        };

        struct ScanSlot {
            std::uint32_t generation = 0;
            bool occupied = false;
            std::atomic_bool ready{false};
            std::uint32_t resultCount = 0;
            bool gpu = false;
            wgpu::Buffer rayBuffer;
            wgpu::Buffer outputBuffer;
            wgpu::Buffer readbackBuffer;
            wgpu::Buffer infoBuffer;
            wgpu::BindGroup bindGroup;
            std::array<const void*, 11> bindings{};

            ScanSlot() = default;
            ScanSlot(const ScanSlot&) = delete;
            ScanSlot& operator=(const ScanSlot&) = delete;
        };

        Context* context_ = nullptr;
        Pipelines* pipelines_ = nullptr;
        Oceans* oceans_ = nullptr;
        std::unordered_map<unsigned, SensorGeometry> geometries_;
        Arena nodes_;
        Arena triangles_;
        unsigned compactions_ = 0;
        wgpu::Buffer tlasNodeBuffer_;
        wgpu::Buffer instanceRefBuffer_;
        wgpu::Buffer instanceBuffer_;
        std::optional<sensor::SensorTlas> tlas_;
        std::vector<std::pair<unsigned, std::size_t>> tlasMeshes_;
        std::uint32_t tlasNodeCount_ = 0;
        std::uint32_t instanceCount_ = 0;
        bool sceneReady_ = false;
        DisplacedMesh* ocean_ = nullptr;
        wgpu::Buffer oceanInfoBuffer_;
        wgpu::Buffer oceanDummyBuffer_;
        wgpu::Buffer emptySceneBuffer_;
        std::unordered_map<unsigned, std::uint32_t> instanceIds_;// keyed by Object3D::id
        std::array<ScanSlot, 4> slots_{};
        std::uint32_t nextScan_ = 0;
        std::vector<GpuRay> raysCpu_;
        // Map callbacks hold a weak copy: a readback that settles after this
        // object is gone finds the token expired and touches nothing.
        std::shared_ptr<int> alive_ = std::make_shared<int>(0);

        bool refresh(BufferGeometry& geometry, std::uint64_t frame);
        void uploadPending();
        bool compact(std::uint32_t extraNodes, std::uint32_t extraTriangles);
        wgpu::Buffer uploadBuffer(const void* data, std::size_t bytes, wgpu::BufferUsage usage, const char* label) const;
        void writeOrGrow(wgpu::Buffer& buffer, const void* data, std::size_t bytes, const char* label) const;
        static LidarReturn miss();
    };

}// namespace threepp::webgpu

#endif// THREEPP_WEBGPU_SENSORS_HPP
