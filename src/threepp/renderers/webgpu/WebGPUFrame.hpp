// One render() call of the WebGPU backend: walk the scene the way GLRenderer
// does (visibility, layers, frustum culling, render order), gather lights, fog
// and shadow casters, sort the draws, pack their uniforms into the ring and
// record them. It also keeps what motion vectors need from one render() to the
// next: the camera's previous view-projection and every object's previous
// world matrix.

#ifndef THREEPP_WEBGPU_FRAME_HPP
#define THREEPP_WEBGPU_FRAME_HPP

#include "WebGPUEnvironment.hpp"
#include "WebGPUOcean.hpp"
#include "WebGPUShadows.hpp"
#include "WebGPUUniforms.hpp"

#include "threepp/math/Frustum.hpp"
#include "threepp/math/Matrix4.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <unordered_map>
#include <vector>

namespace threepp {
    class BufferGeometry;
    class Camera;
    class DirectionalLight;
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
        // Clip-space offset of this frame's sub-pixel jitter (0 without the
        // temporal resolve).
        std::array<float, 2> jitter{0.f, 0.f};
        // renderer.shadowMap().enabled: look for a shadow-casting sun and
        // collect the casters.
        bool shadows = false;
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
        // World bounding sphere, for culling shadow casters per cascade
        // (radius < 0: never culled).
        Vector3 center;
        float radius = -1.f;
        // Filled by prepare().
        bool ready = false;
        bool physicalTransmission = false;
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
        void create(Context& context, Pipelines& pipelines, Resources& resources, Environment& environment,
                    Shadows& shadows, Oceans& oceans);
        void reset();

        // Walks the scene and fills the frame uniforms and draw lists.
        void collect(Object3D& scene, Camera& camera, const FrameSettings& settings, std::uint64_t frame);
        // The cascades Shadows planned for this frame (after collect, before
        // prepare). An empty plan draws no shadows.
        void setShadows(const ShadowPlan& plan);
        // Uploads what the draws reference and packs their uniforms.
        void prepare(std::uint64_t frame);
        void encodeOceanCompute(wgpu::CommandEncoder& encoder, float elapsedSeconds);
        void encodeShadow(wgpu::RenderPassEncoder& pass, std::uint32_t cascade);
        // Opaque objects and the sky, then the blended ones: two calls so a
        // pass that reads the opaque image (the rain medium) can run between.
        void encodeOpaque(wgpu::RenderPassEncoder& pass);
        void encodeWater(wgpu::RenderPassEncoder& pass, const wgpu::BindGroup& transmissionSources);
        void encodeTransparent(wgpu::RenderPassEncoder& pass);
        void encodeScreen(wgpu::RenderPassEncoder& pass);
        void sweep(std::uint64_t frame);

        [[nodiscard]] bool hasScreenSprites() const { return !screen_.empty(); }
        [[nodiscard]] bool hasTransparent() const { return !transparent_.empty(); }
        [[nodiscard]] bool hasWater() const { return !water_.empty(); }
        // scene.background as a colour, which three.js clears with (and clears
        // even when autoClear is off).
        [[nodiscard]] bool backgroundColor(Color& color) const;
        [[nodiscard]] std::size_t drawCount() const { return opaque_.size() + water_.size() + transparent_.size() + screen_.size(); }
        [[nodiscard]] std::size_t shadowDrawCount() const { return shadowDraws_; }

        // The first visible DirectionalLight with castShadow when the settings
        // ask for shadows, and its slot among the frame's directional lights.
        [[nodiscard]] DirectionalLight* shadowLight() const { return shadowLight_; }
        [[nodiscard]] std::uint32_t shadowLightSlot() const { return shadowLightSlot_; }

        [[nodiscard]] const wgpu::BindGroup& frameBindGroup() const { return frameBindGroup_; }
        [[nodiscard]] const FrameUniforms& uniforms() const { return uniforms_; }

        // What the temporal resolve reprojects with.
        [[nodiscard]] const Matrix4& inverseViewProjection() const { return inverseViewProjection_; }
        [[nodiscard]] const Matrix4& previousViewProjection() const { return previousViewProjection_; }
        [[nodiscard]] const Matrix4& previousProjection() const { return previousProjection_; }
        [[nodiscard]] bool previousPerspective() const { return previousPerspective_; }
        // The camera is not the one of the previous render(), or it jumped:
        // how far (m) and by what angle (radians) it moved since then.
        [[nodiscard]] bool cameraChanged() const { return cameraChanged_; }
        [[nodiscard]] float cameraMoved() const { return cameraMoved_; }
        [[nodiscard]] float cameraTurned() const { return cameraTurned_; }

    private:
        Context* context_ = nullptr;
        Pipelines* pipelines_ = nullptr;
        Resources* resources_ = nullptr;
        Environment* environment_ = nullptr;
        Shadows* shadows_ = nullptr;
        Oceans* oceans_ = nullptr;

        FrameSettings settings_;
        FrameUniforms uniforms_{};
        Matrix4 viewMatrix_;
        Frustum frustum_;
        Scene* scene_ = nullptr;
        bool fog_ = false;
        std::uint64_t frame_ = 0;
        std::uint32_t directionalCount_ = 0;
        bool hemisphere_ = false;
        DirectionalLight* shadowLight_ = nullptr;
        std::uint32_t shadowLightSlot_ = 0;

        std::vector<DrawItem> opaque_;
        std::vector<DrawItem> water_;
        std::vector<DrawItem> transparent_;
        std::vector<DrawItem> screen_;
        std::vector<DrawItem> casters_;
        ShadowPlan shadowPlan_;
        std::array<std::vector<std::uint32_t>, 4> cascadeCasters_;
        std::array<std::uint32_t, 4> shadowPassOffsets_{};
        std::size_t shadowDraws_ = 0;

        // Camera history for motion vectors and cut detection.
        unsigned cameraId_ = ~0u;
        bool havePrevious_ = false;
        Matrix4 lastViewProjection_;// unjittered
        Matrix4 lastProjection_;
        bool lastPerspective_ = true;
        Vector3 lastCameraPosition_;
        Vector3 lastCameraForward_;
        Matrix4 inverseViewProjection_;
        Matrix4 previousViewProjection_;
        Matrix4 previousProjection_;
        bool previousPerspective_ = true;
        bool cameraChanged_ = true;
        float cameraMoved_ = 0.f;
        float cameraTurned_ = 0.f;

        // Every drawn object's world matrix this render() and the one before.
        struct Transform {
            Matrix4 current;
            Matrix4 previous;
            std::uint64_t frame = 0;
        };
        std::unordered_map<unsigned, Transform> transforms_;

        wgpu::Buffer frameBuffer_;
        wgpu::BindGroup frameBindGroup_;
        unsigned frameBindingVersion_ = ~0u;
        unsigned shadowBindingVersion_ = ~0u;
        wgpu::BindGroup drawBindGroup_;
        wgpu::BindGroup spriteDrawBindGroup_;
        wgpu::BindGroup shadowPassBindGroup_;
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
        bool prepareGeometry(DrawItem& item);
        void prepareMaterial(DrawItem& item);
        void prepareObject(DrawItem& item);
        void prepareMesh(DrawItem& item);
        void prepareCaster(DrawItem& item);
        void prepareSprite(DrawItem& item, bool screen);
        const Matrix4& previousWorld(const Object3D& object);
        wgpu::BindGroup materialTextures(Material& material, MaterialUniforms& uniforms, const BufferGeometry& geometry);
        wgpu::BindGroup spriteTexture(Material& material, bool& hasMap, std::array<Vec4, 2>& transform);
        void bindGeometry(wgpu::RenderPassEncoder& pass, const DrawItem& item);
        void drawItem(wgpu::RenderPassEncoder& pass, const DrawItem& item, const wgpu::RenderPipeline*& boundPipeline);
    };

}// namespace threepp::webgpu

#endif// THREEPP_WEBGPU_FRAME_HPP
