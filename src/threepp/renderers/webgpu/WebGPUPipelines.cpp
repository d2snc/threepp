#include "WebGPUPipelines.hpp"

#include "WebGPUUniforms.hpp"

#include "threepp/renderers/webgpu/shaders/brdf_lut.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/common.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/env_prefilter.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/env_sh.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/frame.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/mesh.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/mipmap.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/present.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/sensor_bvh.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/sky.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/sprite.wgsl.hpp"

#include <vector>

namespace threepp::webgpu {

    namespace {

        ShaderPart part(const char* file, const char* code) {
            return {file, code};
        }

        wgpu::BindGroupLayoutEntry uniformEntry(std::uint32_t binding, wgpu::ShaderStage visibility,
                                                std::uint64_t size, bool dynamic = false) {
            wgpu::BindGroupLayoutEntry entry{};
            entry.binding = binding;
            entry.visibility = visibility;
            entry.buffer.type = wgpu::BufferBindingType::Uniform;
            entry.buffer.hasDynamicOffset = dynamic;
            entry.buffer.minBindingSize = size;
            return entry;
        }

        wgpu::BindGroupLayoutEntry storageEntry(std::uint32_t binding, wgpu::ShaderStage visibility,
                                                std::uint64_t size, bool readOnly) {
            wgpu::BindGroupLayoutEntry entry{};
            entry.binding = binding;
            entry.visibility = visibility;
            entry.buffer.type = readOnly ? wgpu::BufferBindingType::ReadOnlyStorage : wgpu::BufferBindingType::Storage;
            entry.buffer.minBindingSize = size;
            return entry;
        }

        wgpu::BindGroupLayoutEntry textureEntry(std::uint32_t binding, wgpu::ShaderStage visibility) {
            wgpu::BindGroupLayoutEntry entry{};
            entry.binding = binding;
            entry.visibility = visibility;
            entry.texture.sampleType = wgpu::TextureSampleType::Float;
            entry.texture.viewDimension = wgpu::TextureViewDimension::e2D;
            return entry;
        }

        wgpu::BindGroupLayoutEntry samplerEntry(std::uint32_t binding, wgpu::ShaderStage visibility) {
            wgpu::BindGroupLayoutEntry entry{};
            entry.binding = binding;
            entry.visibility = visibility;
            entry.sampler.type = wgpu::SamplerBindingType::Filtering;
            return entry;
        }

        wgpu::BindGroupLayout makeLayout(const wgpu::Device& device, const char* label,
                                         const std::vector<wgpu::BindGroupLayoutEntry>& entries) {
            wgpu::BindGroupLayoutDescriptor descriptor{};
            descriptor.label = label;
            descriptor.entryCount = entries.size();
            descriptor.entries = entries.data();
            return device.CreateBindGroupLayout(&descriptor);
        }

        wgpu::PipelineLayout makePipelineLayout(const wgpu::Device& device, const char* label,
                                                const std::vector<wgpu::BindGroupLayout>& layouts) {
            wgpu::PipelineLayoutDescriptor descriptor{};
            descriptor.label = label;
            descriptor.bindGroupLayoutCount = layouts.size();
            descriptor.bindGroupLayouts = layouts.data();
            return device.CreatePipelineLayout(&descriptor);
        }

        wgpu::BlendState blendState(const BlendKey& key) {
            wgpu::BlendState state{};
            state.color.operation = key.colorOperation;
            state.color.srcFactor = key.colorSource;
            state.color.dstFactor = key.colorDestination;
            state.alpha.operation = key.alphaOperation;
            state.alpha.srcFactor = key.alphaSource;
            state.alpha.dstFactor = key.alphaDestination;
            return state;
        }

    }// namespace

    std::uint64_t BlendKey::packed() const {
        if (!enabled) return 0;
        return 1u | static_cast<std::uint64_t>(colorOperation) << 1u | static_cast<std::uint64_t>(colorSource) << 5u |
               static_cast<std::uint64_t>(colorDestination) << 10u | static_cast<std::uint64_t>(alphaOperation) << 15u |
               static_cast<std::uint64_t>(alphaSource) << 19u | static_cast<std::uint64_t>(alphaDestination) << 24u;
    }

    std::uint64_t MeshPipelineKey::packed() const {
        return static_cast<std::uint64_t>(attributes) | static_cast<std::uint64_t>(cull) << 8u |
               static_cast<std::uint64_t>(frontFace) << 11u | static_cast<std::uint64_t>(depthWrite) << 13u |
               static_cast<std::uint64_t>(depthCompare) << 14u | static_cast<std::uint64_t>(colorWrite) << 18u |
               blend.packed() << 19u;
    }

    std::uint64_t SpritePipelineKey::packed() const {
        return static_cast<std::uint64_t>(format) | static_cast<std::uint64_t>(depth) << 8u |
               static_cast<std::uint64_t>(depthWrite) << 9u | static_cast<std::uint64_t>(depthCompare) << 10u |
               blend.packed() << 14u;
    }

    void Pipelines::create(Context& context) {
        reset();
        context_ = &context;
        const auto& device = context.device;
        const auto fragment = wgpu::ShaderStage::Fragment;
        const auto both = wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Fragment;

        frameLayout = makeLayout(device, "threepp frame layout",
                                 {uniformEntry(0, both, sizeof(FrameUniforms)), textureEntry(1, fragment),
                                  samplerEntry(2, fragment), textureEntry(3, fragment),
                                  storageEntry(4, fragment, 9 * 16, true)});
        std::vector<wgpu::BindGroupLayoutEntry> materialEntries;
        for (std::uint32_t i = 0; i < 6; ++i) materialEntries.push_back(textureEntry(i, fragment));
        for (std::uint32_t i = 0; i < 6; ++i) materialEntries.push_back(samplerEntry(6 + i, fragment));
        materialLayout = makeLayout(device, "threepp material textures layout", materialEntries);
        drawLayout = makeLayout(device, "threepp draw layout",
                                {uniformEntry(0, both, sizeof(ObjectUniforms), true),
                                 uniformEntry(1, both, sizeof(MaterialUniforms), true)});
        spriteTextureLayout = makeLayout(device, "threepp sprite texture layout",
                                         {textureEntry(0, fragment), samplerEntry(1, fragment)});
        spriteDrawLayout = makeLayout(device, "threepp sprite draw layout",
                                      {uniformEntry(0, both, sizeof(SpriteUniforms), true)});
        textureSamplerLayout = makeLayout(device, "threepp texture + sampler layout",
                                          {textureEntry(0, fragment), samplerEntry(1, fragment)});
        presentLayout = makeLayout(device, "threepp present layout",
                                   {textureEntry(0, fragment), samplerEntry(1, fragment),
                                    uniformEntry(2, fragment, sizeof(PresentUniforms))});
        prefilterLayout = makeLayout(device, "threepp prefilter layout",
                                     {textureEntry(0, fragment), samplerEntry(1, fragment),
                                      uniformEntry(2, fragment, sizeof(PrefilterUniforms))});
        {
            auto source = textureEntry(0, wgpu::ShaderStage::Compute);
            source.texture.sampleType = wgpu::TextureSampleType::UnfilterableFloat;
            shLayout = makeLayout(device, "threepp SH projection layout",
                                  {source, storageEntry(1, wgpu::ShaderStage::Compute, 9 * 16, false),
                                   uniformEntry(2, wgpu::ShaderStage::Compute, 16)});
        }

        meshPipelineLayout_ = makePipelineLayout(device, "threepp mesh pipeline layout",
                                                 {frameLayout, materialLayout, drawLayout});
        spritePipelineLayout_ = makePipelineLayout(device, "threepp sprite pipeline layout",
                                                   {frameLayout, spriteTextureLayout, spriteDrawLayout});
        skyPipelineLayout_ = makePipelineLayout(device, "threepp sky pipeline layout",
                                                {frameLayout, textureSamplerLayout});
        presentPipelineLayout_ = makePipelineLayout(device, "threepp present pipeline layout", {presentLayout});
        mipmapPipelineLayout_ = makePipelineLayout(device, "threepp mipmap pipeline layout", {textureSamplerLayout});
        prefilterPipelineLayout_ = makePipelineLayout(device, "threepp prefilter pipeline layout", {prefilterLayout});
        brdfPipelineLayout_ = makePipelineLayout(device, "threepp BRDF table pipeline layout", {});
        shPipelineLayout_ = makePipelineLayout(device, "threepp SH pipeline layout", {shLayout});

        const auto common = part(wgsl::commonFile, wgsl::common);
        const auto frame = part(wgsl::frameFile, wgsl::frame);
        meshModule_ = context.createShader("mesh.wgsl", {common, frame, part(wgsl::meshFile, wgsl::mesh)});
        spriteModule_ = context.createShader("sprite.wgsl", {common, frame, part(wgsl::spriteFile, wgsl::sprite)});
        skyModule_ = context.createShader("sky.wgsl", {common, frame, part(wgsl::skyFile, wgsl::sky)});
        presentModule_ = context.createShader("present.wgsl", {common, part(wgsl::presentFile, wgsl::present)});
        mipmapModule_ = context.createShader("mipmap.wgsl", {common, part(wgsl::mipmapFile, wgsl::mipmap)});
        prefilterModule_ = context.createShader("env_prefilter.wgsl",
                                                {common, part(wgsl::env_prefilterFile, wgsl::env_prefilter)});
        brdfModule_ = context.createShader("brdf_lut.wgsl", {common, part(wgsl::brdf_lutFile, wgsl::brdf_lut)});
        shModule_ = context.createShader("env_sh.wgsl", {common, part(wgsl::env_shFile, wgsl::env_sh)});
        sensorModule_ = context.createShader("sensor_bvh.wgsl", {part(wgsl::sensor_bvhFile, wgsl::sensor_bvh)});
    }

    void Pipelines::reset() {
        meshPipelines_.clear();
        spritePipelines_.clear();
        presentPipelines_.clear();
        mipmapPipelines_.clear();
        skyPipeline_ = nullptr;
        prefilterPipeline_ = nullptr;
        brdfPipeline_ = nullptr;
        shPipeline_ = nullptr;
        sensorPipeline_ = nullptr;
        context_ = nullptr;
    }

    wgpu::RenderPipeline Pipelines::mesh(const MeshPipelineKey& key) {
        const auto packed = key.packed();
        if (auto it = meshPipelines_.find(packed); it != meshPipelines_.end()) return it->second;

        // Missing attributes keep their slot with a zero stride (see AttributeBit).
        struct SlotFormat {
            wgpu::VertexFormat format;
            std::uint64_t stride;
            std::uint8_t bit;
        };
        const std::array<SlotFormat, 6> vertexSlots{{
                {wgpu::VertexFormat::Float32x3, 12, 0},
                {wgpu::VertexFormat::Float32x3, 12, HasNormal},
                {wgpu::VertexFormat::Float32x2, 8, HasUv},
                {wgpu::VertexFormat::Float32x2, 8, HasUv2},
                {wgpu::VertexFormat::Float32x4, 16, HasColor},
                {wgpu::VertexFormat::Float32x4, 16, HasTangent},
        }};
        std::array<wgpu::VertexAttribute, 11> attributes{};
        std::array<wgpu::VertexBufferLayout, SlotCount> buffers{};
        for (std::uint32_t slot = 0; slot < vertexSlots.size(); ++slot) {
            attributes[slot] = {nullptr, vertexSlots[slot].format, 0, slot};
            const bool present = slot == 0 || (key.attributes & vertexSlots[slot].bit);
            buffers[slot].arrayStride = present ? vertexSlots[slot].stride : 0;
            buffers[slot].stepMode = wgpu::VertexStepMode::Vertex;
            buffers[slot].attributeCount = 1;
            buffers[slot].attributes = &attributes[slot];
        }
        for (std::uint32_t column = 0; column < 4; ++column) {
            attributes[6 + column] = {nullptr, wgpu::VertexFormat::Float32x4, column * 16u, 6 + column};
        }
        buffers[SlotInstance].arrayStride = (key.attributes & HasInstances) ? 64 : 0;
        buffers[SlotInstance].stepMode = wgpu::VertexStepMode::Instance;
        buffers[SlotInstance].attributeCount = 4;
        buffers[SlotInstance].attributes = &attributes[6];
        attributes[10] = {nullptr, wgpu::VertexFormat::Float32x3, 0, 10};
        buffers[SlotInstanceColor].arrayStride = (key.attributes & HasInstanceColor) ? 12 : 0;
        buffers[SlotInstanceColor].stepMode = wgpu::VertexStepMode::Instance;
        buffers[SlotInstanceColor].attributeCount = 1;
        buffers[SlotInstanceColor].attributes = &attributes[10];

        wgpu::BlendState blend = blendState(key.blend);
        wgpu::ColorTargetState target{};
        target.format = kSceneColorFormat;
        target.blend = key.blend.enabled ? &blend : nullptr;
        target.writeMask = key.colorWrite ? wgpu::ColorWriteMask::All : wgpu::ColorWriteMask::None;

        wgpu::FragmentState fragment{};
        fragment.module = meshModule_;
        fragment.entryPoint = "fsMain";
        fragment.targetCount = 1;
        fragment.targets = &target;

        wgpu::DepthStencilState depth{};
        depth.format = kSceneDepthFormat;
        depth.depthWriteEnabled = key.depthWrite ? wgpu::OptionalBool::True : wgpu::OptionalBool::False;
        depth.depthCompare = key.depthCompare;

        wgpu::RenderPipelineDescriptor descriptor{};
        descriptor.label = "threepp mesh pipeline";
        descriptor.layout = meshPipelineLayout_;
        descriptor.vertex.module = meshModule_;
        descriptor.vertex.entryPoint = "vsMain";
        descriptor.vertex.bufferCount = buffers.size();
        descriptor.vertex.buffers = buffers.data();
        descriptor.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        descriptor.primitive.frontFace = key.frontFace;
        descriptor.primitive.cullMode = key.cull;
        descriptor.depthStencil = &depth;
        descriptor.fragment = &fragment;

        context_->pushScope();
        auto pipeline = context_->device.CreateRenderPipeline(&descriptor);
        context_->popScope("mesh pipeline " + std::to_string(packed));
        meshPipelines_.emplace(packed, pipeline);
        return pipeline;
    }

    wgpu::RenderPipeline Pipelines::sprite(const SpritePipelineKey& key) {
        const auto packed = key.packed();
        if (auto it = spritePipelines_.find(packed); it != spritePipelines_.end()) return it->second;

        wgpu::BlendState blend = blendState(key.blend);
        wgpu::ColorTargetState target{};
        target.format = key.format;
        target.blend = key.blend.enabled ? &blend : nullptr;

        wgpu::FragmentState fragment{};
        fragment.module = spriteModule_;
        fragment.entryPoint = "fsMain";
        fragment.targetCount = 1;
        fragment.targets = &target;

        wgpu::DepthStencilState depth{};
        depth.format = kSceneDepthFormat;
        depth.depthWriteEnabled = key.depthWrite ? wgpu::OptionalBool::True : wgpu::OptionalBool::False;
        depth.depthCompare = key.depthCompare;

        wgpu::RenderPipelineDescriptor descriptor{};
        descriptor.label = key.depth ? "threepp sprite pipeline" : "threepp screen-space sprite pipeline";
        descriptor.layout = spritePipelineLayout_;
        descriptor.vertex.module = spriteModule_;
        descriptor.vertex.entryPoint = "vsMain";
        descriptor.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        descriptor.primitive.cullMode = wgpu::CullMode::None;
        descriptor.depthStencil = key.depth ? &depth : nullptr;
        descriptor.fragment = &fragment;

        context_->pushScope();
        auto pipeline = context_->device.CreateRenderPipeline(&descriptor);
        context_->popScope("sprite pipeline");
        spritePipelines_.emplace(packed, pipeline);
        return pipeline;
    }

    wgpu::RenderPipeline Pipelines::sky() {
        if (skyPipeline_) return skyPipeline_;
        wgpu::ColorTargetState target{};
        target.format = kSceneColorFormat;
        wgpu::FragmentState fragment{};
        fragment.module = skyModule_;
        fragment.entryPoint = "fsMain";
        fragment.targetCount = 1;
        fragment.targets = &target;
        wgpu::DepthStencilState depth{};
        depth.format = kSceneDepthFormat;
        depth.depthWriteEnabled = wgpu::OptionalBool::False;
        depth.depthCompare = wgpu::CompareFunction::LessEqual;
        wgpu::RenderPipelineDescriptor descriptor{};
        descriptor.label = "threepp sky pipeline";
        descriptor.layout = skyPipelineLayout_;
        descriptor.vertex.module = skyModule_;
        descriptor.vertex.entryPoint = "vsMain";
        descriptor.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        descriptor.depthStencil = &depth;
        descriptor.fragment = &fragment;
        context_->pushScope();
        skyPipeline_ = context_->device.CreateRenderPipeline(&descriptor);
        context_->popScope("sky pipeline");
        return skyPipeline_;
    }

    wgpu::RenderPipeline Pipelines::fullscreenPipeline(const char* label, const wgpu::ShaderModule& module,
                                                       const wgpu::PipelineLayout& layout,
                                                       wgpu::TextureFormat format) {
        wgpu::ColorTargetState target{};
        target.format = format;
        wgpu::FragmentState fragment{};
        fragment.module = module;
        fragment.entryPoint = "fsMain";
        fragment.targetCount = 1;
        fragment.targets = &target;
        wgpu::RenderPipelineDescriptor descriptor{};
        descriptor.label = label;
        descriptor.layout = layout;
        descriptor.vertex.module = module;
        descriptor.vertex.entryPoint = "vsMain";
        descriptor.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        descriptor.fragment = &fragment;
        context_->pushScope();
        auto pipeline = context_->device.CreateRenderPipeline(&descriptor);
        context_->popScope(label);
        return pipeline;
    }

    wgpu::RenderPipeline Pipelines::present(wgpu::TextureFormat format) {
        const auto key = static_cast<std::uint32_t>(format);
        if (auto it = presentPipelines_.find(key); it != presentPipelines_.end()) return it->second;
        auto pipeline = fullscreenPipeline("threepp present pipeline", presentModule_, presentPipelineLayout_, format);
        presentPipelines_.emplace(key, pipeline);
        return pipeline;
    }

    wgpu::RenderPipeline Pipelines::mipmap(wgpu::TextureFormat format) {
        const auto key = static_cast<std::uint32_t>(format);
        if (auto it = mipmapPipelines_.find(key); it != mipmapPipelines_.end()) return it->second;
        auto pipeline = fullscreenPipeline("threepp mipmap pipeline", mipmapModule_, mipmapPipelineLayout_, format);
        mipmapPipelines_.emplace(key, pipeline);
        return pipeline;
    }

    wgpu::RenderPipeline Pipelines::prefilter() {
        if (!prefilterPipeline_) {
            prefilterPipeline_ = fullscreenPipeline("threepp environment prefilter pipeline", prefilterModule_,
                                                    prefilterPipelineLayout_, kEnvironmentFormat);
        }
        return prefilterPipeline_;
    }

    wgpu::RenderPipeline Pipelines::brdfLut() {
        if (!brdfPipeline_) {
            brdfPipeline_ = fullscreenPipeline("threepp BRDF table pipeline", brdfModule_, brdfPipelineLayout_,
                                               kBrdfLutFormat);
        }
        return brdfPipeline_;
    }

    wgpu::ComputePipeline Pipelines::sphericalHarmonics() {
        if (shPipeline_) return shPipeline_;
        wgpu::ComputePipelineDescriptor descriptor{};
        descriptor.label = "threepp SH projection";
        descriptor.layout = shPipelineLayout_;
        descriptor.compute.module = shModule_;
        descriptor.compute.entryPoint = "main";
        context_->pushScope();
        shPipeline_ = context_->device.CreateComputePipeline(&descriptor);
        context_->popScope("SH projection pipeline");
        return shPipeline_;
    }

    wgpu::ComputePipeline Pipelines::sensor() {
        if (sensorPipeline_) return sensorPipeline_;
        // An automatic layout, as the prototype had: WebGPUSensors builds its
        // bind groups from GetBindGroupLayout(0).
        wgpu::ComputePipelineDescriptor descriptor{};
        descriptor.label = "threepp stackless sensor BVH";
        descriptor.compute.module = sensorModule_;
        descriptor.compute.entryPoint = "main";
        context_->pushScope();
        sensorPipeline_ = context_->device.CreateComputePipeline(&descriptor);
        context_->popScope("sensor BVH pipeline");
        return sensorPipeline_;
    }

}// namespace threepp::webgpu
