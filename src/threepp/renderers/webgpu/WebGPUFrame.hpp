// One render() call of the WebGPU backend: walk the scene the way GLRenderer
// does (visibility, layers, frustum culling, render order), gather lights and
// fog, sort the draws, pack their uniforms into the ring and record them.

#ifndef THREEPP_WEBGPU_FRAME_HPP
#define THREEPP_WEBGPU_FRAME_HPP

#include "WebGPUEnvironment.hpp"
#include "WebGPUUniforms.hpp"

#include "threepp/math/Frustum.hpp"
#include "threepp/math/Matrix4.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <vector>

namespace threepp {
    class BufferGeometry;
    class Camera;
    class Light;
    class Material;
    class Mesh;
    class Object3D;
    class Scene;
    class Sprite;
}// namespace threepp

namespace threepp::webgpu {

    // What render() needs from the Renderer's public settings.
    struct FrameSettings {
        std::uint32_t internalWidth = 1;
        std::uint32_t internalHeight = 1;
        std::uint32_t outputWidth = 1;
        std::uint32_t outputHeight = 1;
        wgpu::TextureFormat outputFormat = wgpu::TextureFormat::RGBA8Unorm;
        std::uint32_t toneMapping = 0;// common.wgsl code
        float exposure = 1.f;
        bool srgbOutput = true;
        bool legacyLights = false;
        bool sortObjects = true;
    };

    struct DrawItem {
        Object3D* object = nullptr;
        Mesh* mesh = nullptr;
        Sprite* sprite = nullptr;// set for sprites, which draw without geometry
        BufferGeometry* geometry = nullptr;
        Material* material = nullptr;
        int groupOrder = 0;
        int renderOrder = 0;
        float z = 0.f;
        std::uint32_t start = 0;
        std::uint32_t count = 0;
        std::uint32_t instances = 1;
        // Filled by prepare().
        bool ready = false;
        wgpu::RenderPipeline pipeline;
        std::uint64_t pipelineKey = 0;
        wgpu::BindGroup textures;
        GeometryBuffers* buffers = nullptr;
        InstanceBuffers* instanceBuffers = nullptr;
        std::uint32_t objectOffset = 0;
        std::uint32_t materialOffset = 0;
    };

    class FrameRenderer {

    public:
        void create(Context& context, Pipelines& pipelines, Resources& resources, Environment& environment);
        void reset();

        // Walks the scene and fills the frame uniforms and draw lists.
        void collect(Object3D& scene, Camera& camera, const FrameSettings& settings, std::uint64_t frame);
        // Uploads what the draws reference and packs their uniforms.
        void prepare(std::uint64_t frame);
        void encodeScene(wgpu::RenderPassEncoder& pass);
        void encodeScreen(wgpu::RenderPassEncoder& pass);
        void sweep(std::uint64_t frame);

        [[nodiscard]] bool hasScreenSprites() const { return !screen_.empty(); }
        // scene.background as a colour, which three.js clears with (and clears
        // even when autoClear is off).
        [[nodiscard]] bool backgroundColor(Color& color) const;
        [[nodiscard]] std::size_t drawCount() const { return opaque_.size() + transparent_.size() + screen_.size(); }

    private:
        Context* context_ = nullptr;
        Pipelines* pipelines_ = nullptr;
        Resources* resources_ = nullptr;
        Environment* environment_ = nullptr;

        FrameSettings settings_;
        FrameUniforms uniforms_{};
        Matrix4 viewMatrix_;
        Frustum frustum_;
        Scene* scene_ = nullptr;
        bool fog_ = false;
        std::uint64_t frame_ = 0;
        std::uint32_t directionalCount_ = 0;
        bool hemisphere_ = false;

        std::vector<DrawItem> opaque_;
        std::vector<DrawItem> transparent_;
        std::vector<DrawItem> screen_;

        wgpu::Buffer frameBuffer_;
        wgpu::BindGroup frameBindGroup_;
        unsigned frameBindingVersion_ = ~0u;
        wgpu::BindGroup drawBindGroup_;
        wgpu::BindGroup spriteDrawBindGroup_;
        unsigned ringGeneration_ = ~0u;

        struct CachedBindGroup {
            wgpu::BindGroup group;
            std::uint64_t lastUsed = 0;
        };
        // Keyed by the texture views and samplers bound. The group holds
        // references, so a key cannot be reused by a different object while
        // its entry exists.
        std::map<std::array<const void*, 12>, CachedBindGroup> materialGroups_;
        std::map<std::array<const void*, 2>, CachedBindGroup> spriteGroups_;
        // Per render() call: one uniform block per material.
        std::map<std::pair<const Material*, std::uint8_t>, std::uint32_t> materialOffsets_;

        void project(Object3D& object, Camera& camera, int groupOrder);
        void collectLight(Light& light);
        void collectMesh(Mesh& mesh, int groupOrder);
        void collectSprite(Sprite& sprite, int groupOrder);
        void touchMaterial(const Material* material);
        void prepareMesh(DrawItem& item);
        void prepareSprite(DrawItem& item, bool screen);
        wgpu::BindGroup materialTextures(Material& material, MaterialUniforms& uniforms, const BufferGeometry& geometry);
        wgpu::BindGroup spriteTexture(Material& material, bool& hasMap, std::array<Vec4, 2>& transform);
        void drawItem(wgpu::RenderPassEncoder& pass, const DrawItem& item, const wgpu::RenderPipeline*& boundPipeline);
    };

}// namespace threepp::webgpu

#endif// THREEPP_WEBGPU_FRAME_HPP
