// Bind group layouts, shader modules and the render/compute pipeline caches of
// the WebGPU backend.

#ifndef THREEPP_WEBGPU_PIPELINES_HPP
#define THREEPP_WEBGPU_PIPELINES_HPP

#include "WebGPUContext.hpp"

#include <array>
#include <cstdint>
#include <unordered_map>

namespace threepp::webgpu {

    constexpr wgpu::TextureFormat kSceneColorFormat = wgpu::TextureFormat::RGBA16Float;
    constexpr wgpu::TextureFormat kSceneDepthFormat = wgpu::TextureFormat::Depth32Float;
    // Screen motion of the surfaces, uv offset per frame, for the temporal resolve.
    constexpr wgpu::TextureFormat kMotionFormat = wgpu::TextureFormat::RG16Float;
    constexpr wgpu::TextureFormat kShadowFormat = wgpu::TextureFormat::Depth32Float;
    constexpr wgpu::TextureFormat kEnvironmentFormat = wgpu::TextureFormat::RGBA16Float;
    constexpr wgpu::TextureFormat kBrdfLutFormat = wgpu::TextureFormat::RG16Float;

    // Vertex buffer slots of mesh.wgsl, in location order.
    enum VertexSlot : std::uint32_t {
        SlotPosition = 0,
        SlotNormal,
        SlotUv,
        SlotUv2,
        SlotColor,
        SlotTangent,
        SlotInstance,
        SlotInstanceColor,
        SlotCount
    };

    // MeshPipelineKey::attributes bits: the geometry supplies the attribute. A
    // missing one is read through a zero-stride constant buffer instead, which
    // keeps one vertex shader for every geometry; the stride is part of the
    // pipeline, hence the key.
    enum AttributeBit : std::uint8_t {
        HasNormal = 1u << 0u,
        HasUv = 1u << 1u,
        HasUv2 = 1u << 2u,
        HasColor = 1u << 3u,
        HasTangent = 1u << 4u,
        HasInstances = 1u << 5u,
        HasInstanceColor = 1u << 6u,
    };

    struct BlendKey {
        bool enabled = false;
        wgpu::BlendOperation colorOperation = wgpu::BlendOperation::Add;
        wgpu::BlendFactor colorSource = wgpu::BlendFactor::One;
        wgpu::BlendFactor colorDestination = wgpu::BlendFactor::Zero;
        wgpu::BlendOperation alphaOperation = wgpu::BlendOperation::Add;
        wgpu::BlendFactor alphaSource = wgpu::BlendFactor::One;
        wgpu::BlendFactor alphaDestination = wgpu::BlendFactor::Zero;

        [[nodiscard]] std::uint64_t packed() const;
    };

    struct MeshPipelineKey {
        std::uint8_t attributes = 0;
        wgpu::CullMode cull = wgpu::CullMode::Back;
        wgpu::FrontFace frontFace = wgpu::FrontFace::CCW;
        bool depthWrite = true;
        wgpu::CompareFunction depthCompare = wgpu::CompareFunction::LessEqual;
        bool colorWrite = true;
        // Opaque surfaces write their motion; blended ones leave the motion of
        // what is behind them.
        bool writeMotion = true;
        BlendKey blend;

        [[nodiscard]] std::uint64_t packed() const;
    };

    // Shadow casters: depth only, plus a fragment stage for alphaTest cut-outs.
    struct ShadowPipelineKey {
        std::uint8_t attributes = 0;
        wgpu::CullMode cull = wgpu::CullMode::Front;
        wgpu::FrontFace frontFace = wgpu::FrontFace::CCW;
        bool alphaTest = false;

        [[nodiscard]] std::uint64_t packed() const;
    };

    struct SpritePipelineKey {
        wgpu::TextureFormat format = kSceneColorFormat;
        bool depth = true;// the pass has the scene depth attachment
        bool depthWrite = true;
        wgpu::CompareFunction depthCompare = wgpu::CompareFunction::LessEqual;
        BlendKey blend;

        [[nodiscard]] std::uint64_t packed() const;
    };

    class Pipelines {

    public:
        void create(Context& context);
        void reset();

        wgpu::RenderPipeline mesh(const MeshPipelineKey& key);
        wgpu::RenderPipeline water(const MeshPipelineKey& key);
        wgpu::RenderPipeline shadow(const ShadowPipelineKey& key);
        wgpu::RenderPipeline sprite(const SpritePipelineKey& key);
        wgpu::RenderPipeline sky();
        wgpu::RenderPipeline present(wgpu::TextureFormat format);
        wgpu::RenderPipeline temporal();
        wgpu::RenderPipeline rainMedium();
        wgpu::RenderPipeline rainStreaks();
        wgpu::RenderPipeline mipmap(wgpu::TextureFormat format);
        wgpu::RenderPipeline prefilter();
        wgpu::RenderPipeline brdfLut();
        wgpu::ComputePipeline sphericalHarmonics();
        wgpu::ComputePipeline sensor();

        wgpu::BindGroupLayout frameLayout;
        wgpu::BindGroupLayout materialLayout;
        wgpu::BindGroupLayout drawLayout;
        wgpu::BindGroupLayout shadowPassLayout;
        wgpu::BindGroupLayout spriteTextureLayout;
        wgpu::BindGroupLayout spriteDrawLayout;
        wgpu::BindGroupLayout textureSamplerLayout;// sky and mipmap sources
        wgpu::BindGroupLayout presentLayout;
        wgpu::BindGroupLayout temporalLayout;
        wgpu::BindGroupLayout rainLayout;// scene depth + the rain shaders' uniforms
        wgpu::BindGroupLayout waterLayout;// copied opaque colour/depth for physical transmission
        wgpu::BindGroupLayout prefilterLayout;
        wgpu::BindGroupLayout shLayout;

    private:
        Context* context_ = nullptr;

        wgpu::ShaderModule meshModule_, spriteModule_, skyModule_, presentModule_, mipmapModule_;
        wgpu::ShaderModule temporalModule_, rainMediumModule_, rainStreakModule_;
        wgpu::ShaderModule prefilterModule_, brdfModule_, shModule_, sensorModule_;
        wgpu::PipelineLayout meshPipelineLayout_, waterPipelineLayout_, shadowPipelineLayout_, spritePipelineLayout_, skyPipelineLayout_;
        wgpu::PipelineLayout presentPipelineLayout_, temporalPipelineLayout_, rainPipelineLayout_;
        wgpu::PipelineLayout mipmapPipelineLayout_, prefilterPipelineLayout_;
        wgpu::PipelineLayout brdfPipelineLayout_, shPipelineLayout_;

        std::unordered_map<std::uint64_t, wgpu::RenderPipeline> meshPipelines_;
        std::unordered_map<std::uint64_t, wgpu::RenderPipeline> waterPipelines_;
        std::unordered_map<std::uint64_t, wgpu::RenderPipeline> shadowPipelines_;
        std::unordered_map<std::uint64_t, wgpu::RenderPipeline> spritePipelines_;
        std::unordered_map<std::uint32_t, wgpu::RenderPipeline> presentPipelines_;
        std::unordered_map<std::uint32_t, wgpu::RenderPipeline> mipmapPipelines_;
        wgpu::RenderPipeline skyPipeline_, temporalPipeline_, rainMediumPipeline_, rainStreakPipeline_;
        wgpu::RenderPipeline prefilterPipeline_, brdfPipeline_;
        wgpu::ComputePipeline shPipeline_, sensorPipeline_;

        wgpu::RenderPipeline fullscreenPipeline(const char* label, const wgpu::ShaderModule& module,
                                                const wgpu::PipelineLayout& layout, wgpu::TextureFormat format,
                                                const wgpu::BlendState* blend = nullptr);
    };

}// namespace threepp::webgpu

#endif// THREEPP_WEBGPU_PIPELINES_HPP
