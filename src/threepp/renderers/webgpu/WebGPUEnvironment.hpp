// scene.environment and scene.background for the WebGPU backend.
//
// An equirectangular environment is prefiltered on the GPU once per texture
// version: a GGX radiance chain (mip i = roughness i / (levels - 1)) for
// specular reflections, and an order-2 spherical-harmonic projection for
// diffuse irradiance. The split-sum BRDF table both need is computed once per
// device. A background texture is drawn as a sky at the far plane.

#ifndef THREEPP_WEBGPU_ENVIRONMENT_HPP
#define THREEPP_WEBGPU_ENVIRONMENT_HPP

#include "WebGPUResources.hpp"

#include <cstdint>

namespace threepp {
    class Scene;
    class Texture;
}// namespace threepp

namespace threepp::webgpu {

    class Environment {

    public:
        void create(Context& context, Pipelines& pipelines, Resources& resources);
        void reset();

        // Brings the GPU copies in step with the scene. Prefiltering is
        // submitted on its own, ahead of the frame that first uses it.
        void update(const Scene* scene, std::uint64_t frame);

        [[nodiscard]] bool hasEnvironment() const { return hasEnvironment_; }
        [[nodiscard]] float radianceMaxLod() const { return static_cast<float>(radianceLevels_ - 1u); }
        [[nodiscard]] const wgpu::TextureView& radianceView() const;
        [[nodiscard]] const wgpu::TextureView& brdfView() const { return brdfView_; }
        [[nodiscard]] const wgpu::Buffer& shBuffer() const { return shBuffer_; }
        [[nodiscard]] const wgpu::Sampler& sampler() const { return sampler_; }

        [[nodiscard]] bool hasSky() const { return hasSky_; }
        [[nodiscard]] float skyMaxLod() const { return skyMaxLod_; }
        [[nodiscard]] const wgpu::BindGroup& skyBindGroup() const { return skyBindGroup_; }

        // Changes whenever a view or buffer the frame bind group holds changes.
        [[nodiscard]] unsigned bindingVersion() const { return bindingVersion_; }

    private:
        Context* context_ = nullptr;
        Pipelines* pipelines_ = nullptr;
        Resources* resources_ = nullptr;

        wgpu::Texture brdfTexture_;
        wgpu::TextureView brdfView_;
        wgpu::Sampler sampler_;
        wgpu::Buffer shBuffer_;
        wgpu::Texture radiance_;
        wgpu::TextureView radianceView_;
        std::uint32_t radianceLevels_ = 1;
        unsigned sourceId_ = ~0u;
        unsigned sourceVersion_ = ~0u;
        bool hasEnvironment_ = false;

        bool hasSky_ = false;
        float skyMaxLod_ = 0.f;
        wgpu::BindGroup skyBindGroup_;
        const void* skyViewHandle_ = nullptr;

        unsigned bindingVersion_ = 0;

        void createBrdfTable();
        void prefilter(Texture& source, TextureEntry& entry);
    };

}// namespace threepp::webgpu

#endif// THREEPP_WEBGPU_ENVIRONMENT_HPP
