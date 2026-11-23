// GPU copies of threepp geometry, instance and texture data, the sampler cache
// and the per-render uniform ring.
//
// Every cache entry records the frame it was last used in and sweep() drops
// entries nobody used for a while. Streaming scenes depend on it: GeoScene
// replaces terrain tiles continuously, and caches keyed by ids of geometries
// that no longer exist would otherwise grow without bound.

#ifndef THREEPP_WEBGPU_RESOURCES_HPP
#define THREEPP_WEBGPU_RESOURCES_HPP

#include "WebGPUPipelines.hpp"

#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace threepp {
    class BufferGeometry;
    class InstancedMesh;
    class Texture;
}// namespace threepp

namespace threepp::webgpu {

    struct GeometryBuffers {
        // Indexed by VertexSlot (position .. tangent) plus the index buffer.
        static constexpr std::size_t kIndexSlot = 6;
        std::array<wgpu::Buffer, 7> buffers{};
        std::array<unsigned, 7> versions{};
        std::array<const void*, 7> sources{};
        std::uint8_t attributes = 0;// AttributeBit
        std::uint32_t vertexCount = 0;
        std::uint32_t indexCount = 0;
        std::uint64_t lastUsed = 0;
    };

    struct InstanceBuffers {
        // Per instance, this render()'s matrix and the previous one's (128
        // bytes), for the motion vectors of instances that move.
        wgpu::Buffer matrices;
        wgpu::Buffer colors;
        std::vector<float> current;// the matrices last uploaded, to become "previous"
        unsigned matrixVersion = ~0u;
        unsigned colorVersion = ~0u;
        std::uint32_t capacity = 0;
        std::uint64_t changedFrame = 0;// the frame the matrices last changed in
        bool previousDiffers = false;  // the uploaded previous half is not the current one
        std::uint64_t lastUsed = 0;
    };

    struct TextureEntry {
        wgpu::Texture texture;
        wgpu::TextureView view;
        wgpu::Sampler sampler;
        wgpu::TextureFormat format = wgpu::TextureFormat::Undefined;
        unsigned version = ~0u;
        std::uint32_t width = 0;
        std::uint32_t height = 0;
        std::uint32_t mipLevels = 1;
        std::uint32_t samplerKey = 0;
        bool srgb = false;
        bool valid = false;
        bool forcedMipmaps = false;
        std::uint64_t lastUsed = 0;
    };

    class Resources {

    public:
        // Frames an entry may go unused before sweep() drops it.
        static constexpr std::uint64_t kEvictAfterFrames = 300;

        void create(Context& context, Pipelines& pipelines);
        void reset();

        // nullptr when the geometry has no usable position attribute.
        GeometryBuffers* geometry(BufferGeometry& geometry, std::uint64_t frame);
        InstanceBuffers* instances(InstancedMesh& mesh, std::uint64_t frame);
        // Uploads (or refreshes) the texture and its mip chain. nullptr when the
        // texture has no image the backend can use; the caller binds a default.
        // forceMipmaps builds the chain whatever the texture's filter says: the
        // environment prefilter and a blurred sky read from it.
        TextureEntry* texture(Texture& texture, std::uint64_t frame, bool forceMipmaps = false);
        // Keeps a cached entry alive without uploading anything (an object that
        // is culled this frame still owns its resources).
        void touchGeometry(unsigned id, std::uint64_t frame);
        void touchTexture(const Texture* texture, std::uint64_t frame);

        void sweep(std::uint64_t frame);

        // Uniform ring: each render() call packs every dynamic-offset block into
        // one buffer and uploads it once, instead of one buffer per object.
        void beginUniforms();
        std::uint32_t pushUniform(const void* data, std::size_t size);
        void flushUniforms();
        [[nodiscard]] const wgpu::Buffer& uniformBuffer() const { return ringBuffer_; }
        // Changes whenever the ring buffer is reallocated, so bind groups on it
        // know to be rebuilt.
        [[nodiscard]] unsigned uniformGeneration() const { return ringGeneration_; }

        // Zero-stride constants for attributes a geometry lacks: identity
        // instance matrices (current and previous) at 0, white at
        // kOnesOffset, zeros at kZerosOffset.
        static constexpr std::uint64_t kOnesOffset = 128;
        static constexpr std::uint64_t kZerosOffset = 144;
        wgpu::Buffer defaults;
        wgpu::TextureView whiteView;
        wgpu::Sampler defaultSampler;

        wgpu::Sampler sampler(std::uint32_t key);
        static std::uint32_t samplerKey(const Texture& texture, bool mipmapped);

        [[nodiscard]] std::size_t geometryCount() const { return geometries_.size(); }
        [[nodiscard]] std::size_t textureCount() const { return textures_.size(); }

    private:
        Context* context_ = nullptr;
        Pipelines* pipelines_ = nullptr;
        std::unordered_map<unsigned, GeometryBuffers> geometries_;
        std::unordered_map<unsigned, InstanceBuffers> instances_;
        std::unordered_map<unsigned, TextureEntry> textures_;
        std::unordered_map<std::uint32_t, wgpu::Sampler> samplers_;
        wgpu::Texture white_;

        std::vector<std::uint8_t> ring_;
        wgpu::Buffer ringBuffer_;
        unsigned ringGeneration_ = 0;
        std::uint32_t ringAlignment_ = 256;

        wgpu::Buffer upload(const void* data, std::uint64_t bytes, wgpu::BufferUsage usage, const char* label) const;
        bool uploadTexture(Texture& texture, TextureEntry& entry, bool forceMipmaps);
        void generateMipmaps(TextureEntry& entry);
    };

}// namespace threepp::webgpu

#endif// THREEPP_WEBGPU_RESOURCES_HPP
