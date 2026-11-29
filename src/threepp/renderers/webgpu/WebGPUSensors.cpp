#include "WebGPUSensors.hpp"
#include "WebGPUOcean.hpp"

#include "threepp/core/BufferGeometry.hpp"
#include "threepp/core/Object3D.hpp"
#include "threepp/materials/Material.hpp"
#include "threepp/math/Matrix4.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/DisplacedMesh.hpp"
#include "threepp/objects/Mesh.hpp"

#include <algorithm>
#include <limits>

namespace threepp::webgpu {

    namespace {

        constexpr std::uint64_t kRecordBytes = 48;// sizeof(BvhNode) == sizeof(BvhTriangle)
        static_assert(sizeof(sensor::BvhNode) == kRecordBytes && sizeof(sensor::BvhTriangle) == kRecordBytes);

        std::pair<Vector3, Vector3> transformedBounds(const Vector3& lo, const Vector3& hi, const Matrix4& matrix) {
            Vector3 outLo(std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::infinity());
            Vector3 outHi(-std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity());
            for (int x = 0; x < 2; ++x) {
                for (int y = 0; y < 2; ++y) {
                    for (int z = 0; z < 2; ++z) {
                        Vector3 p(x ? hi.x : lo.x, y ? hi.y : lo.y, z ? hi.z : lo.z);
                        p.applyMatrix4(matrix);
                        outLo.x = std::min(outLo.x, p.x);
                        outLo.y = std::min(outLo.y, p.y);
                        outLo.z = std::min(outLo.z, p.z);
                        outHi.x = std::max(outHi.x, p.x);
                        outHi.y = std::max(outHi.y, p.y);
                        outHi.z = std::max(outHi.z, p.z);
                    }
                }
            }
            return {outLo, outHi};
        }

    }// namespace

    Sensors::Sensors() = default;

    Sensors::~Sensors() {
        alive_.reset();
    }

    void Sensors::create(Context& context, Pipelines& pipelines, Oceans& oceans) {
        reset();
        context_ = &context;
        pipelines_ = &pipelines;
        oceans_ = &oceans;
        GpuOcean disabled;
        oceanInfoBuffer_ = uploadBuffer(&disabled, sizeof(disabled), wgpu::BufferUsage::Uniform,
                                        "threepp sensor ocean parameters");
        const std::array<float, 4> zeros{};
        oceanDummyBuffer_ = uploadBuffer(zeros.data(), sizeof(zeros), wgpu::BufferUsage::Storage,
                                         "threepp sensor disabled ocean field");
        emptySceneBuffer_ = uploadBuffer(nullptr, sizeof(GpuInstance), wgpu::BufferUsage::Storage,
                                         "threepp sensor empty geometry");
    }

    void Sensors::reset() {
        geometries_.clear();
        nodes_ = {};
        triangles_ = {};
        tlasNodeBuffer_ = nullptr;
        instanceRefBuffer_ = nullptr;
        instanceBuffer_ = nullptr;
        tlas_.reset();
        tlasMeshes_.clear();
        tlasNodeCount_ = 0;
        instanceCount_ = 0;
        sceneReady_ = false;
        ocean_ = nullptr;
        oceanInfoBuffer_ = nullptr;
        oceanDummyBuffer_ = nullptr;
        emptySceneBuffer_ = nullptr;
        for (auto& slot: slots_) {
            // Pending readbacks settle as failures; their callbacks check the
            // generation, so bumping it here detaches them from the slot.
            slot.generation = (slot.generation + 1u) & 0x1fffffffu;
            slot.occupied = false;
            slot.ready.store(false, std::memory_order_release);
            slot.gpu = false;
            slot.resultCount = 0;
            slot.bindGroup = nullptr;
            slot.bindings.fill(nullptr);
            slot.rayBuffer = nullptr;
            slot.outputBuffer = nullptr;
            slot.readbackBuffer = nullptr;
            slot.infoBuffer = nullptr;
        }
        context_ = nullptr;
        pipelines_ = nullptr;
        oceans_ = nullptr;
    }

    Sensors::Stats Sensors::stats() const {
        Stats s;
        s.geometries = geometries_.size();
        s.arenaNodes = nodes_.capacity;
        s.arenaTriangles = triangles_.capacity;
        s.liveNodes = nodes_.live;
        s.liveTriangles = triangles_.live;
        s.instances = instanceCount_;
        s.compactions = compactions_;
        return s;
    }

    wgpu::Buffer Sensors::uploadBuffer(const void* data, std::size_t bytes, wgpu::BufferUsage usage,
                                       const char* label) const {
        wgpu::BufferDescriptor descriptor{};
        descriptor.label = label;
        descriptor.size = std::max<std::uint64_t>(16u, alignTo(bytes, 4u));
        descriptor.usage = usage | wgpu::BufferUsage::CopyDst;
        auto buffer = context_->device.CreateBuffer(&descriptor);
        if (data && bytes) context_->queue.WriteBuffer(buffer, 0, data, alignTo(bytes, 4u));
        return buffer;
    }

    void Sensors::writeOrGrow(wgpu::Buffer& buffer, const void* data, std::size_t bytes, const char* label) const {
        // In place when it fits: WriteBuffer runs after the scans already
        // submitted, so a scan in flight still reads the scene it was given.
        const auto size = std::max<std::uint64_t>(16u, alignTo(bytes, 4u));
        if (buffer && buffer.GetSize() >= size) {
            context_->queue.WriteBuffer(buffer, 0, data, alignTo(bytes, 4u));
            return;
        }
        buffer = uploadBuffer(nullptr, static_cast<std::size_t>(std::max<std::uint64_t>(size, bytes * 3 / 2)),
                              wgpu::BufferUsage::Storage, label);
        context_->queue.WriteBuffer(buffer, 0, data, alignTo(bytes, 4u));
    }

    bool Sensors::refresh(BufferGeometry& geometry, std::uint64_t frame) {
        const auto* position = geometry.getAttribute("position");
        if (!position || position->itemSize() < 3 || position->count() < 3) return false;
        const auto* index = geometry.getIndex();
        auto& cached = geometries_[geometry.id];
        cached.lastSeen = frame;
        const unsigned indexVersion = index ? index->version : 0;
        if (cached.positionSource == position && cached.indexSource == index &&
            cached.positionVersion == position->version && cached.indexVersion == indexVersion) {
            return false;
        }

        const std::uint32_t vertexCount = position->count();
        const std::size_t elementCount = index ? index->count() : vertexCount;
        const auto* indices = index ? static_cast<const unsigned*>(index->data()) : nullptr;
        const auto* positions = position->type() == AttributeType::Float
                ? static_cast<const float*>(position->data()) : nullptr;
        const auto stride = position->itemSize();
        std::vector<sensor::SourceTriangle> triangles;
        triangles.reserve(elementCount / 3u);
        auto vertex = [&](std::uint32_t i) {
            const auto p = static_cast<std::size_t>(i) * stride;
            if (positions) return Vector3(positions[p], positions[p + 1u], positions[p + 2u]);
            return Vector3(component(*position, p), component(*position, p + 1u), component(*position, p + 2u));
        };
        for (std::size_t i = 0; i + 2u < elementCount; i += 3u) {
            const auto ia = indices ? indices[i] : static_cast<std::uint32_t>(i);
            const auto ib = indices ? indices[i + 1u] : static_cast<std::uint32_t>(i + 1u);
            const auto ic = indices ? indices[i + 2u] : static_cast<std::uint32_t>(i + 2u);
            if (ia >= vertexCount || ib >= vertexCount || ic >= vertexCount) {
                continue;
            }
            sensor::SourceTriangle triangle;
            triangle.a = vertex(ia);
            triangle.b = vertex(ib);
            triangle.c = vertex(ic);
            triangle.primitiveIndex = static_cast<std::uint32_t>(i / 3u);
            triangles.push_back(triangle);
        }
        auto bvh = std::make_unique<sensor::SensorBvh>(std::move(triangles));

        if (cached.resident) {
            nodes_.live -= cached.nodeCount;
            triangles_.live -= cached.triangleCount;
            cached.resident = false;
        }
        cached.nodeCount = static_cast<std::uint32_t>(bvh->nodes().size());
        cached.triangleCount = static_cast<std::uint32_t>(bvh->triangles().size());
        cached.boundsMin = bvh->boundsMin();
        cached.boundsMax = bvh->boundsMax();
        cached.bvh = bvh->empty() ? nullptr : std::move(bvh);
        cached.positionSource = position;
        cached.indexSource = index;
        cached.positionVersion = position->version;
        cached.indexVersion = indexVersion;
        return true;
    }

    bool Sensors::compact(std::uint32_t extraNodes, std::uint32_t extraTriangles) {
        const auto limit = std::min(context_->limits.maxStorageBufferBindingSize, context_->limits.maxBufferSize);
        const auto maxRecords = static_cast<std::uint32_t>(std::min<std::uint64_t>(limit / kRecordBytes, 0xffffffffu));
        auto capacityFor = [&](std::uint32_t live, std::uint32_t extra) {
            const auto wanted = (static_cast<std::uint64_t>(live) + extra) * 3u / 2u + 4096u;
            return static_cast<std::uint32_t>(std::min<std::uint64_t>(wanted, maxRecords));
        };
        const auto nodeCapacity = capacityFor(nodes_.live, extraNodes);
        const auto triangleCapacity = capacityFor(triangles_.live, extraTriangles);
        if (nodeCapacity <= nodes_.capacity && triangleCapacity <= triangles_.capacity &&
            nodes_.used == nodes_.live && triangles_.used == triangles_.live) {
            return false;// already packed and as large as the device allows
        }

        const auto usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc;
        auto newNodes = uploadBuffer(nullptr, static_cast<std::size_t>(nodeCapacity) * kRecordBytes, usage,
                                     "threepp sensor BLAS nodes");
        auto newTriangles = uploadBuffer(nullptr, static_cast<std::size_t>(triangleCapacity) * kRecordBytes, usage,
                                         "threepp sensor triangles");
        auto encoder = context_->device.CreateCommandEncoder();
        std::uint32_t nodeCursor = 0, triangleCursor = 0;
        for (auto& [id, geometry]: geometries_) {
            if (!geometry.resident) continue;
            encoder.CopyBufferToBuffer(nodes_.buffer, geometry.nodeOffset * kRecordBytes, newNodes,
                                       nodeCursor * kRecordBytes, geometry.nodeCount * kRecordBytes);
            encoder.CopyBufferToBuffer(triangles_.buffer, geometry.triangleOffset * kRecordBytes, newTriangles,
                                       triangleCursor * kRecordBytes, geometry.triangleCount * kRecordBytes);
            geometry.nodeOffset = nodeCursor;
            geometry.triangleOffset = triangleCursor;
            nodeCursor += geometry.nodeCount;
            triangleCursor += geometry.triangleCount;
        }
        auto commands = encoder.Finish();
        context_->queue.Submit(1, &commands);
        nodes_ = {newNodes, nodeCapacity, nodeCursor, nodeCursor};
        triangles_ = {newTriangles, triangleCapacity, triangleCursor, triangleCursor};
        ++compactions_;
        return true;
    }

    void Sensors::uploadPending() {
        std::uint32_t extraNodes = 0, extraTriangles = 0;
        for (const auto& [id, geometry]: geometries_) {
            if (geometry.bvh && !geometry.resident) {
                extraNodes += geometry.nodeCount;
                extraTriangles += geometry.triangleCount;
            }
        }
        if (extraNodes == 0) return;
        if (nodes_.used + extraNodes > nodes_.capacity || triangles_.used + extraTriangles > triangles_.capacity) {
            compact(extraNodes, extraTriangles);
        }
        for (auto& [id, geometry]: geometries_) {
            if (!geometry.bvh || geometry.resident) continue;
            if (nodes_.used + geometry.nodeCount > nodes_.capacity ||
                triangles_.used + geometry.triangleCount > triangles_.capacity) {
                warnOnce("the sensor scene exceeds the device's storage-buffer limit; some geometry is not traced");
                continue;
            }
            context_->queue.WriteBuffer(nodes_.buffer, nodes_.used * kRecordBytes, geometry.bvh->nodes().data(),
                                        geometry.nodeCount * kRecordBytes);
            context_->queue.WriteBuffer(triangles_.buffer, triangles_.used * kRecordBytes,
                                        geometry.bvh->triangles().data(), geometry.triangleCount * kRecordBytes);
            geometry.nodeOffset = nodes_.used;
            geometry.triangleOffset = triangles_.used;
            nodes_.used += geometry.nodeCount;
            triangles_.used += geometry.triangleCount;
            nodes_.live += geometry.nodeCount;
            triangles_.live += geometry.triangleCount;
            geometry.resident = true;
            // The GPU copy is the only one from now on; the CPU nodes and
            // triangles were what exhausted the 2 GiB heap as tiles streamed.
            geometry.bvh.reset();
        }
    }

    void Sensors::update(Object3D& scene, std::uint64_t frame) {
        if (!context_ || !context_->valid()) return;
        std::vector<Mesh*> meshes;
        ocean_ = nullptr;
        scene.traverseVisible([&](Object3D& object) {
            auto* mesh = dynamic_cast<Mesh*>(&object);
            if (!mesh || !mesh->geometry() || !mesh->material() || !mesh->material()->visible) return;
            // The FFT surface is traced procedurally from the same GPU fields;
            // its million-triangle placeholder topology is neither current
            // after compute displacement nor a useful BLAS to build in WASM.
            if (auto* displaced = dynamic_cast<DisplacedMesh*>(mesh)) {
                if (!ocean_) ocean_ = displaced;
                return;
            }
            refresh(*mesh->geometry(), frame);
            const auto it = geometries_.find(mesh->geometry()->id);
            if (it == geometries_.end() || it->second.triangleCount == 0) return;
            meshes.push_back(mesh);
        });

        // Geometries that left the scene (terrain tiles streamed out) give
        // their arena space back; compaction reclaims it when space runs out.
        for (auto it = geometries_.begin(); it != geometries_.end();) {
            if (it->second.lastSeen + kEvictAfterFrames < frame) {
                if (it->second.resident) {
                    nodes_.live -= it->second.nodeCount;
                    triangles_.live -= it->second.triangleCount;
                }
                it = geometries_.erase(it);
            } else {
                ++it;
            }
        }
        uploadPending();

        std::vector<GpuInstance> instancesCpu;
        std::vector<sensor::TlasSource> bounds;
        std::vector<std::pair<unsigned, std::size_t>> meshKeys;
        meshKeys.reserve(meshes.size());
        auto addInstance = [&](Mesh& mesh, const SensorGeometry& geometry, const Matrix4& model) {
            GpuInstance instance{};
            instance.model = model.elements;
            Matrix4 inverse(model);
            inverse.invert();
            instance.inverseModel = inverse.elements;
            instance.nodeOffset = geometry.nodeOffset;
            instance.nodeCount = geometry.nodeCount;
            instance.triangleOffset = geometry.triangleOffset;
            const auto id = instanceIds_.find(mesh.id);
            instance.instanceId = static_cast<std::int32_t>(id == instanceIds_.end() ? 0u : id->second);
            const auto instanceIndex = static_cast<std::uint32_t>(instancesCpu.size());
            instancesCpu.push_back(instance);
            const auto box = transformedBounds(geometry.boundsMin, geometry.boundsMax, model);
            bounds.push_back({box.first, box.second, instanceIndex});
        };
        for (auto* mesh: meshes) {
            const auto& geometry = geometries_.at(mesh->geometry()->id);
            if (!geometry.resident) continue;
            if (auto* instanced = dynamic_cast<InstancedMesh*>(mesh)) {
                meshKeys.emplace_back(mesh->id, instanced->count());
                Matrix4 local, model;
                for (std::size_t i = 0; i < instanced->count(); ++i) {
                    instanced->getMatrixAt(i, local);
                    model.multiplyMatrices(*instanced->matrixWorld, local);
                    addInstance(*mesh, geometry, model);
                }
            } else {
                meshKeys.emplace_back(mesh->id, 1u);
                addInstance(*mesh, geometry, *mesh->matrixWorld);
            }
        }
        if (instancesCpu.empty()) {
            tlasNodeCount_ = instanceCount_ = 0;
            sceneReady_ = ocean_ != nullptr;
            return;
        }
        if (tlas_ && meshKeys == tlasMeshes_) {
            tlas_->refit(bounds);
        } else {
            tlas_.emplace(std::move(bounds));
            tlasMeshes_ = std::move(meshKeys);
            writeOrGrow(instanceRefBuffer_, tlas_->instanceIndices().data(),
                        tlas_->instanceIndices().size() * sizeof(std::uint32_t), "threepp sensor instance refs");
        }
        writeOrGrow(tlasNodeBuffer_, tlas_->nodes().data(), tlas_->nodes().size() * sizeof(sensor::BvhNode),
                    "threepp sensor TLAS nodes");
        writeOrGrow(instanceBuffer_, instancesCpu.data(), instancesCpu.size() * sizeof(GpuInstance),
                    "threepp sensor instances");
        tlasNodeCount_ = static_cast<std::uint32_t>(tlas_->nodes().size());
        instanceCount_ = static_cast<std::uint32_t>(instancesCpu.size());
        sceneReady_ = true;
    }

    int Sensors::beginScan(const std::vector<LidarBeam>& beams, const LidarParams& params) {
        std::uint32_t slotIndex = 0;
        ScanSlot* selected = nullptr;
        for (std::uint32_t attempt = 0; attempt < slots_.size(); ++attempt) {
            slotIndex = nextScan_++ % static_cast<std::uint32_t>(slots_.size());
            if (!slots_[slotIndex].occupied) {
                selected = &slots_[slotIndex];
                break;
            }
        }
        if (!selected) return SensorRayTracer::kNoScan;
        auto& slot = *selected;
        slot.generation = (slot.generation + 1u) & 0x1fffffffu;
        slot.occupied = true;
        slot.ready.store(false, std::memory_order_release);
        slot.gpu = false;

        const auto samples = std::max(1u, params.samplesPerBeam);
        const auto returns = std::max(1u, params.maxReturns);
        slot.resultCount = static_cast<std::uint32_t>(beams.size()) * samples * returns;
        const bool lost = !context_ || !context_->valid() || context_->lost();
        if (slot.resultCount == 0 || !sceneReady_ || lost) {
            slot.ready.store(true, std::memory_order_release);
            return static_cast<int>((slot.generation << 2u) | slotIndex);
        }

        raysCpu_.resize(slot.resultCount);
        std::uint32_t outIndex = 0;
        for (const auto& beam: beams) {
            Vector3 direction(beam.direction);
            if (direction.lengthSq() > 1e-20f) direction.normalize();
            for (std::uint32_t sample = 0; sample < samples; ++sample) {
                for (std::uint32_t returnIndex = 0; returnIndex < returns; ++returnIndex) {
                    auto& ray = raysCpu_[outIndex++];
                    ray.ox = beam.origin.x;
                    ray.oy = beam.origin.y;
                    ray.oz = beam.origin.z;
                    ray.minDistance = params.minRange;
                    ray.dx = direction.x;
                    ray.dy = direction.y;
                    ray.dz = direction.z;
                    ray.maxDistance = params.maxRange;
                }
            }
        }
        const auto outputBytes = static_cast<std::size_t>(slot.resultCount) * sizeof(GpuHit);
        const auto rayBytes = raysCpu_.size() * sizeof(GpuRay);
        if (!slot.rayBuffer || slot.rayBuffer.GetSize() < rayBytes) {
            slot.rayBuffer = uploadBuffer(nullptr, rayBytes, wgpu::BufferUsage::Storage, "threepp sensor rays");
        }
        context_->queue.WriteBuffer(slot.rayBuffer, 0, raysCpu_.data(), rayBytes);
        if (!slot.outputBuffer || slot.outputBuffer.GetSize() < outputBytes) {
            slot.outputBuffer = uploadBuffer(nullptr, outputBytes,
                                             wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc, "threepp sensor hits");
            wgpu::BufferDescriptor readback{};
            readback.label = "threepp sensor readback";
            readback.size = outputBytes;
            readback.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead;
            slot.readbackBuffer = context_->device.CreateBuffer(&readback);
        }
        const std::array<std::uint32_t, 4> info{slot.resultCount, tlasNodeCount_, 0, 0};
        if (!slot.infoBuffer) {
            slot.infoBuffer = uploadBuffer(nullptr, sizeof(info), wgpu::BufferUsage::Uniform, "threepp sensor scan info");
        }
        context_->queue.WriteBuffer(slot.infoBuffer, 0, info.data(), sizeof(info));

        // A sea-only scene binds empty geometry and has zero TLAS nodes.
        GpuOcean oceanInfo;
        wgpu::Buffer oceanHeights = oceanDummyBuffer_;
        wgpu::TextureView oceanClimate = oceans_->defaultClimate();
        Oceans::SensorData oceanData;
        if (ocean_ && oceans_ && oceans_->sensorData(ocean_->id, oceanData)) {
            oceanInfo.counts = oceanData.counts;
            oceanInfo.offsets = oceanData.offsets;
            oceanInfo.tiles = oceanData.tiles;
            oceanInfo.extent = oceanData.extent;
            oceanInfo.shape = oceanData.shape;
            oceanInfo.wake = oceanData.wake;
            oceanInfo.wakePatches = oceanData.wakePatches;
            oceanInfo.climate = oceanData.climate;
            oceanInfo.boundsOffsets = oceanData.boundsOffsets;
            oceanInfo.minGain = oceanData.minGain;
            oceanInfo.maxGain = oceanData.maxGain;
            oceanClimate = oceanData.climateView;
            const auto id = instanceIds_.find(ocean_->id);
            oceanInfo.ids[0] = static_cast<std::int32_t>(id == instanceIds_.end() ? 0u : id->second);
            oceanHeights = oceanData.heights;
        }
        context_->queue.WriteBuffer(oceanInfoBuffer_, 0, &oceanInfo, sizeof(oceanInfo));

        const bool hasInstances = tlasNodeCount_ > 0;
        const std::array<wgpu::Buffer, 10> buffers{
                hasInstances ? tlasNodeBuffer_ : emptySceneBuffer_,
                hasInstances ? instanceRefBuffer_ : emptySceneBuffer_,
                hasInstances ? instanceBuffer_ : emptySceneBuffer_,
                hasInstances ? nodes_.buffer : emptySceneBuffer_,
                hasInstances ? triangles_.buffer : emptySceneBuffer_,
                slot.rayBuffer, slot.outputBuffer, slot.infoBuffer, oceanInfoBuffer_, oceanHeights};
        std::array<const void*, 11> bindings{};
        for (std::size_t i = 0; i < buffers.size(); ++i) bindings[i] = buffers[i].Get();
        bindings.back() = oceanClimate.Get();
        if (!slot.bindGroup || slot.bindings != bindings) {
            std::array<wgpu::BindGroupEntry, 11> entries{};
            for (std::uint32_t i = 0; i < buffers.size(); ++i) {
                entries[i].binding = i;
                entries[i].buffer = buffers[i];
                entries[i].size = std::min<std::uint64_t>(buffers[i].GetSize(), context_->limits.maxStorageBufferBindingSize);
            }
            entries.back().binding = 10;
            entries.back().textureView = oceanClimate;
            wgpu::BindGroupDescriptor group{};
            group.label = "threepp sensor scan bind group";
            group.layout = pipelines_->sensor().GetBindGroupLayout(0);
            group.entryCount = entries.size();
            group.entries = entries.data();
            slot.bindGroup = context_->device.CreateBindGroup(&group);
            slot.bindings = bindings;
        }

        wgpu::CommandEncoderDescriptor encoderDescriptor{};
        encoderDescriptor.label = "threepp sensor scan";
        auto encoder = context_->device.CreateCommandEncoder(&encoderDescriptor);
        wgpu::ComputePassDescriptor passDescriptor{};
        passDescriptor.label = "threepp sensor BVH pass";
        auto pass = encoder.BeginComputePass(&passDescriptor);
        pass.SetPipeline(pipelines_->sensor());
        pass.SetBindGroup(0, slot.bindGroup);
        pass.DispatchWorkgroups((slot.resultCount + 63u) / 64u);
        pass.End();
        encoder.CopyBufferToBuffer(slot.outputBuffer, 0, slot.readbackBuffer, 0, outputBytes);
        const auto commands = encoder.Finish();
        context_->queue.Submit(1, &commands);
        slot.gpu = true;
        auto* slotPtr = &slot;
        const auto generation = slot.generation;
        slot.readbackBuffer.MapAsync(
                wgpu::MapMode::Read, 0, outputBytes, wgpu::CallbackMode::AllowSpontaneous,
                [alive = std::weak_ptr<int>(alive_), slotPtr, generation](wgpu::MapAsyncStatus mapStatus,
                                                                          wgpu::StringView message) {
                    if (alive.expired() || slotPtr->generation != generation) return;
                    if (mapStatus != wgpu::MapAsyncStatus::Success) {
                        std::cerr << "WebGPU sensor readback failed: " << toString(message) << '\n';
                        slotPtr->gpu = false;
                    }
                    slotPtr->ready.store(true, std::memory_order_release);
                });
        return static_cast<int>((slot.generation << 2u) | slotIndex);
    }

    bool Sensors::scanReady(int handle) const {
        if (handle < 0) return false;
        const auto slotIndex = static_cast<std::uint32_t>(handle) & 3u;
        const auto generation = static_cast<std::uint32_t>(handle) >> 2u;
        const auto& slot = slots_[slotIndex];
        // A stale ticket (including one invalidated during device recovery) is
        // settled. Collection will return false and lets its owner fire again.
        return !slot.occupied || slot.generation != generation || slot.ready.load(std::memory_order_acquire);
    }

    bool Sensors::collectScan(int handle, std::vector<LidarReturn>& results, std::vector<LidarReturn>* cleanResults) {
        if (!scanReady(handle)) return false;
        auto& slot = slots_[static_cast<std::uint32_t>(handle) & 3u];
        if (!slot.occupied || slot.generation != (static_cast<std::uint32_t>(handle) >> 2u)) return false;
        if (slot.gpu && slot.resultCount) {
            const auto bytes = static_cast<std::size_t>(slot.resultCount) * sizeof(GpuHit);
            const auto* hits = static_cast<const GpuHit*>(slot.readbackBuffer.GetConstMappedRange(0, bytes));
            if (hits) {
                results.resize(slot.resultCount);
                for (std::uint32_t i = 0; i < slot.resultCount; ++i) {
                    const auto& hit = hits[i];
                    auto& result = results[i];
                    result.position.set(hit.px, hit.py, hit.pz);
                    result.normal.set(hit.nx, hit.ny, hit.nz);
                    result.distance = hit.distance;
                    result.intensity = hit.returnNo ? 1.f : 0.f;
                    result.hitInstanceId = hit.instanceId;
                    result.returnNo = hit.returnNo;
                    result.returnKind = hit.returnKind;
                }
            } else {
                results.assign(slot.resultCount, miss());
            }
            slot.readbackBuffer.Unmap();
        } else {
            results.assign(slot.resultCount, miss());
        }
        if (cleanResults) *cleanResults = results;
        slot.resultCount = 0;
        slot.gpu = false;
        slot.ready.store(false, std::memory_order_release);
        slot.occupied = false;
        return true;
    }

    void Sensors::setObjectInstanceId(const Object3D& object, std::uint32_t instanceId) {
        instanceIds_[object.id] = instanceId;
    }

    LidarReturn Sensors::miss() {
        LidarReturn result{};
        result.hitInstanceId = -1;
        return result;
    }

}// namespace threepp::webgpu
