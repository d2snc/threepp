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
#include "threepp/renderers/webgpu/shaders/rain_medium.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/rain_streaks.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/sensor_bvh.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/ocean_climate.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/sky.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/sprite.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/taa_resolve.wgsl.hpp"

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

        // Premultiplied "over": what the rain passes blend with. Colour and
        // coverage both become src + dst * (1 - src alpha).
        wgpu::BlendState premultipliedOver() {
            wgpu::BlendState state{};
            state.color.operation = wgpu::BlendOperation::Add;
            state.color.srcFactor = wgpu::BlendFactor::One;
            state.color.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;
            state.alpha = state.color;
            return state;
        }

        wgpu::BindGroupLayoutEntry depthTextureEntry(std::uint32_t binding, wgpu::ShaderStage visibility,
                                                     wgpu::TextureViewDimension dimension) {
            wgpu::BindGroupLayoutEntry entry{};
            entry.binding = binding;
            entry.visibility = visibility;
            entry.texture.sampleType = wgpu::TextureSampleType::Depth;
            entry.texture.viewDimension = dimension;
            return entry;
        }

        // The vertex buffers of mesh.wgsl (slots in VertexSlot order). Missing
        // attributes keep their slot with a zero stride (see AttributeBit). The
        // instance slot interleaves the current and the previous instance
        // matrix (128 bytes per instance), so the motion vectors of instances
        // cost no extra vertex buffer: WebGPU guarantees only eight.
        struct MeshVertexLayout {
            std::array<wgpu::VertexAttribute, 15> attributes{};
            std::array<wgpu::VertexBufferLayout, SlotCount> buffers{};

            explicit MeshVertexLayout(std::uint8_t present) {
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
                for (std::uint32_t slot = 0; slot < vertexSlots.size(); ++slot) {
                    attributes[slot] = {nullptr, vertexSlots[slot].format, 0, slot};
                    const bool has = slot == 0 || (present & vertexSlots[slot].bit);
                    buffers[slot].arrayStride = has ? vertexSlots[slot].stride : 0;
                    buffers[slot].stepMode = wgpu::VertexStepMode::Vertex;
                    buffers[slot].attributeCount = 1;
                    buffers[slot].attributes = &attributes[slot];
                }
                // Locations 6..9: this render()'s instance matrix; 11..14 the
                // previous one, 64 bytes further.
                for (std::uint32_t column = 0; column < 4; ++column) {
                    attributes[6 + column] = {nullptr, wgpu::VertexFormat::Float32x4, column * 16u, 6 + column};
                    attributes[10 + column] = {nullptr, wgpu::VertexFormat::Float32x4, 64u + column * 16u,
                                               11 + column};
                }
                buffers[SlotInstance].arrayStride = (present & HasInstances) ? 128 : 0;
                buffers[SlotInstance].stepMode = wgpu::VertexStepMode::Instance;
                buffers[SlotInstance].attributeCount = 8;
                buffers[SlotInstance].attributes = &attributes[6];
                attributes[14] = {nullptr, wgpu::VertexFormat::Float32x3, 0, 10};
                buffers[SlotInstanceColor].arrayStride = (present & HasInstanceColor) ? 12 : 0;
                buffers[SlotInstanceColor].stepMode = wgpu::VertexStepMode::Instance;
                buffers[SlotInstanceColor].attributeCount = 1;
                buffers[SlotInstanceColor].attributes = &attributes[14];
            }

            MeshVertexLayout(const MeshVertexLayout&) = delete;
            MeshVertexLayout& operator=(const MeshVertexLayout&) = delete;
        };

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
               blend.packed() << 19u | static_cast<std::uint64_t>(writeMotion) << 56u;
    }

    std::uint64_t ShadowPipelineKey::packed() const {
        return static_cast<std::uint64_t>(attributes) | static_cast<std::uint64_t>(cull) << 8u |
               static_cast<std::uint64_t>(frontFace) << 11u | static_cast<std::uint64_t>(alphaTest) << 13u;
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
                                  // Rain streak lighting is evaluated in the
                                  // vertex stage and reads the environment SH.
                                  storageEntry(4, both, 9 * 16, true),
                                  depthTextureEntry(5, fragment, wgpu::TextureViewDimension::e2DArray),
                                  [&] {
                                      auto entry = samplerEntry(6, fragment);
                                      entry.sampler.type = wgpu::SamplerBindingType::Comparison;
                                      return entry;
                                  }()});
        std::vector<wgpu::BindGroupLayoutEntry> materialEntries;
        for (std::uint32_t i = 0; i < 6; ++i) materialEntries.push_back(textureEntry(i, fragment));
        for (std::uint32_t i = 0; i < 6; ++i) materialEntries.push_back(samplerEntry(6 + i, fragment));
        materialLayout = makeLayout(device, "threepp material textures layout", materialEntries);
        drawLayout = makeLayout(device, "threepp draw layout",
                                {uniformEntry(0, both, sizeof(ObjectUniforms), true),
                                 uniformEntry(1, both, sizeof(MaterialUniforms), true)});
        shadowPassLayout = makeLayout(device, "threepp shadow pass layout",
                                      {uniformEntry(7, wgpu::ShaderStage::Vertex, sizeof(ShadowPassUniforms), true)});
        spriteTextureLayout = makeLayout(device, "threepp sprite texture layout",
                                         {textureEntry(0, fragment), samplerEntry(1, fragment)});
        spriteDrawLayout = makeLayout(device, "threepp sprite draw layout",
                                      {uniformEntry(0, both, sizeof(SpriteUniforms), true)});
        textureSamplerLayout = makeLayout(device, "threepp texture + sampler layout",
                                          {textureEntry(0, fragment), samplerEntry(1, fragment)});
        presentLayout = makeLayout(device, "threepp present layout",
                                   {textureEntry(0, fragment), samplerEntry(1, fragment),
                                    uniformEntry(2, fragment, sizeof(PresentUniforms))});
        {
            auto motion = textureEntry(2, fragment);
            motion.texture.sampleType = wgpu::TextureSampleType::UnfilterableFloat;
            temporalLayout = makeLayout(device, "threepp temporal resolve layout",
                                        {textureEntry(0, fragment),
                                         depthTextureEntry(1, fragment, wgpu::TextureViewDimension::e2D), motion,
                                         textureEntry(3, fragment),
                                         depthTextureEntry(4, fragment, wgpu::TextureViewDimension::e2D),
                                         samplerEntry(5, fragment),
                                         uniformEntry(6, fragment, sizeof(TemporalUniforms))});
        }
        // Shared by the rain medium and the streaks: the scene depth and the
        // pass's uniforms (sizes differ, so no minimum binding size here).
        rainLayout = makeLayout(device, "threepp rain layout",
                                {depthTextureEntry(0, fragment, wgpu::TextureViewDimension::e2D),
                                 uniformEntry(1, both, 0)});
        waterLayout = makeLayout(device, "threepp physical transmission layout",
                                 {textureEntry(0, fragment),
                                  depthTextureEntry(1, fragment, wgpu::TextureViewDimension::e2D),
                                  samplerEntry(2, fragment)});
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
        waterPipelineLayout_ = makePipelineLayout(device, "threepp physical transmission pipeline layout",
                                                  {frameLayout, materialLayout, drawLayout, waterLayout});
        shadowPipelineLayout_ = makePipelineLayout(device, "threepp shadow caster pipeline layout",
                                                   {shadowPassLayout, materialLayout, drawLayout});
        spritePipelineLayout_ = makePipelineLayout(device, "threepp sprite pipeline layout",
                                                   {frameLayout, spriteTextureLayout, spriteDrawLayout});
        skyPipelineLayout_ = makePipelineLayout(device, "threepp sky pipeline layout",
                                                {frameLayout, textureSamplerLayout});
        presentPipelineLayout_ = makePipelineLayout(device, "threepp present pipeline layout", {presentLayout});
        temporalPipelineLayout_ = makePipelineLayout(device, "threepp temporal resolve pipeline layout",
                                                     {temporalLayout});
        rainPipelineLayout_ = makePipelineLayout(device, "threepp rain pipeline layout", {frameLayout, rainLayout});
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
        temporalModule_ = context.createShader("taa_resolve.wgsl",
                                               {common, part(wgsl::taa_resolveFile, wgsl::taa_resolve)});
        rainMediumModule_ = context.createShader("rain_medium.wgsl",
                                                 {common, frame, part(wgsl::rain_mediumFile, wgsl::rain_medium)});
        rainStreakModule_ = context.createShader("rain_streaks.wgsl",
                                                 {common, frame, part(wgsl::rain_streaksFile, wgsl::rain_streaks)});
        mipmapModule_ = context.createShader("mipmap.wgsl", {common, part(wgsl::mipmapFile, wgsl::mipmap)});
        prefilterModule_ = context.createShader("env_prefilter.wgsl",
                                                {common, part(wgsl::env_prefilterFile, wgsl::env_prefilter)});
        brdfModule_ = context.createShader("brdf_lut.wgsl", {common, part(wgsl::brdf_lutFile, wgsl::brdf_lut)});
        shModule_ = context.createShader("env_sh.wgsl", {common, part(wgsl::env_shFile, wgsl::env_sh)});
        sensorModule_ = context.createShader("sensor_bvh.wgsl", {part(wgsl::ocean_climateFile, wgsl::ocean_climate),
                                                               part(wgsl::sensor_bvhFile, wgsl::sensor_bvh)});
    }

    void Pipelines::reset() {
        meshPipelines_.clear();
        waterPipelines_.clear();
        shadowPipelines_.clear();
        spritePipelines_.clear();
        presentPipelines_.clear();
        mipmapPipelines_.clear();
        skyPipeline_ = nullptr;
        temporalPipeline_ = nullptr;
        rainMediumPipeline_ = nullptr;
        rainStreakPipeline_ = nullptr;
        prefilterPipeline_ = nullptr;
        brdfPipeline_ = nullptr;
        shPipeline_ = nullptr;
        sensorPipeline_ = nullptr;
        context_ = nullptr;
    }

    wgpu::RenderPipeline Pipelines::mesh(const MeshPipelineKey& key) {
        const auto packed = key.packed();
        if (auto it = meshPipelines_.find(packed); it != meshPipelines_.end()) return it->second;

        MeshVertexLayout vertex(key.attributes);

        wgpu::BlendState blend = blendState(key.blend);
        std::array<wgpu::ColorTargetState, 2> targets{};
        targets[0].format = kSceneColorFormat;
        targets[0].blend = key.blend.enabled ? &blend : nullptr;
        targets[0].writeMask = key.colorWrite ? wgpu::ColorWriteMask::All : wgpu::ColorWriteMask::None;
        targets[1].format = kMotionFormat;
        targets[1].writeMask = key.writeMotion ? wgpu::ColorWriteMask::All : wgpu::ColorWriteMask::None;

        wgpu::FragmentState fragment{};
        fragment.module = meshModule_;
        fragment.entryPoint = "fsMain";
        fragment.targetCount = targets.size();
        fragment.targets = targets.data();

        wgpu::DepthStencilState depth{};
        depth.format = kSceneDepthFormat;
        depth.depthWriteEnabled = key.depthWrite ? wgpu::OptionalBool::True : wgpu::OptionalBool::False;
        depth.depthCompare = key.depthCompare;

        wgpu::RenderPipelineDescriptor descriptor{};
        descriptor.label = "threepp mesh pipeline";
        descriptor.layout = meshPipelineLayout_;
        descriptor.vertex.module = meshModule_;
        descriptor.vertex.entryPoint = "vsMain";
        descriptor.vertex.bufferCount = vertex.buffers.size();
        descriptor.vertex.buffers = vertex.buffers.data();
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

    wgpu::RenderPipeline Pipelines::water(const MeshPipelineKey& key) {
        const auto packed = key.packed();
        if (auto it = waterPipelines_.find(packed); it != waterPipelines_.end()) return it->second;

        MeshVertexLayout vertex(key.attributes);
        std::array<wgpu::ColorTargetState, 2> targets{};
        targets[0].format = kSceneColorFormat;
        targets[0].writeMask = key.colorWrite ? wgpu::ColorWriteMask::All : wgpu::ColorWriteMask::None;
        targets[1].format = kMotionFormat;
        targets[1].writeMask = key.writeMotion ? wgpu::ColorWriteMask::All : wgpu::ColorWriteMask::None;

        wgpu::FragmentState fragment{};
        fragment.module = meshModule_;
        fragment.entryPoint = "fsWater";
        fragment.targetCount = targets.size();
        fragment.targets = targets.data();

        wgpu::DepthStencilState depth{};
        depth.format = kSceneDepthFormat;
        depth.depthWriteEnabled = key.depthWrite ? wgpu::OptionalBool::True : wgpu::OptionalBool::False;
        depth.depthCompare = key.depthCompare;

        wgpu::RenderPipelineDescriptor descriptor{};
        descriptor.label = "threepp physical transmission pipeline";
        descriptor.layout = waterPipelineLayout_;
        descriptor.vertex.module = meshModule_;
        descriptor.vertex.entryPoint = "vsMain";
        descriptor.vertex.bufferCount = vertex.buffers.size();
        descriptor.vertex.buffers = vertex.buffers.data();
        descriptor.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        descriptor.primitive.frontFace = key.frontFace;
        descriptor.primitive.cullMode = key.cull;
        descriptor.depthStencil = &depth;
        descriptor.fragment = &fragment;

        context_->pushScope();
        auto pipeline = context_->device.CreateRenderPipeline(&descriptor);
        context_->popScope("physical transmission pipeline " + std::to_string(packed));
        waterPipelines_.emplace(packed, pipeline);
        return pipeline;
    }

    wgpu::RenderPipeline Pipelines::shadow(const ShadowPipelineKey& key) {
        const auto packed = key.packed();
        if (auto it = shadowPipelines_.find(packed); it != shadowPipelines_.end()) return it->second;

        MeshVertexLayout vertex(key.attributes);
        wgpu::FragmentState fragment{};
        fragment.module = meshModule_;
        fragment.entryPoint = "fsShadow";
        fragment.targetCount = 0;

        // Slope-scaled bias on the casters' side keeps a lit surface from
        // shadowing itself where it turns away from the light; the receiver
        // adds its normal offset (mesh.wgsl cascadeShadow).
        wgpu::DepthStencilState depth{};
        depth.format = kShadowFormat;
        depth.depthWriteEnabled = wgpu::OptionalBool::True;
        depth.depthCompare = wgpu::CompareFunction::LessEqual;
        depth.depthBias = 0;
        depth.depthBiasSlopeScale = 1.5f;
        depth.depthBiasClamp = 0.f;

        wgpu::RenderPipelineDescriptor descriptor{};
        descriptor.label = "threepp shadow caster pipeline";
        descriptor.layout = shadowPipelineLayout_;
        descriptor.vertex.module = meshModule_;
        descriptor.vertex.entryPoint = "vsShadow";
        descriptor.vertex.bufferCount = vertex.buffers.size();
        descriptor.vertex.buffers = vertex.buffers.data();
        descriptor.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        descriptor.primitive.frontFace = key.frontFace;
        descriptor.primitive.cullMode = key.cull;
        descriptor.depthStencil = &depth;
        descriptor.fragment = key.alphaTest ? &fragment : nullptr;

        context_->pushScope();
        auto pipeline = context_->device.CreateRenderPipeline(&descriptor);
        context_->popScope("shadow caster pipeline " + std::to_string(packed));
        shadowPipelines_.emplace(packed, pipeline);
        return pipeline;
    }

    wgpu::RenderPipeline Pipelines::sprite(const SpritePipelineKey& key) {
        const auto packed = key.packed();
        if (auto it = spritePipelines_.find(packed); it != spritePipelines_.end()) return it->second;

        // World sprites draw in the scene passes (colour and motion targets);
        // screen-space sprites into the output image alone.
        wgpu::BlendState blend = blendState(key.blend);
        std::array<wgpu::ColorTargetState, 2> targets{};
        targets[0].format = key.format;
        targets[0].blend = key.blend.enabled ? &blend : nullptr;
        targets[1].format = kMotionFormat;
        targets[1].writeMask = key.blend.enabled ? wgpu::ColorWriteMask::None : wgpu::ColorWriteMask::All;

        wgpu::FragmentState fragment{};
        fragment.module = spriteModule_;
        fragment.entryPoint = key.depth ? "fsMain" : "fsScreen";
        fragment.targetCount = key.depth ? 2 : 1;
        fragment.targets = targets.data();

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
        std::array<wgpu::ColorTargetState, 2> targets{};
        targets[0].format = kSceneColorFormat;
        targets[1].format = kMotionFormat;
        wgpu::FragmentState fragment{};
        fragment.module = skyModule_;
        fragment.entryPoint = "fsMain";
        fragment.targetCount = targets.size();
        fragment.targets = targets.data();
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
                                                       wgpu::TextureFormat format, const wgpu::BlendState* blend) {
        wgpu::ColorTargetState target{};
        target.format = format;
        target.blend = blend;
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

    wgpu::RenderPipeline Pipelines::temporal() {
        if (!temporalPipeline_) {
            temporalPipeline_ = fullscreenPipeline("threepp temporal resolve pipeline", temporalModule_,
                                                   temporalPipelineLayout_, kSceneColorFormat);
        }
        return temporalPipeline_;
    }

    wgpu::RenderPipeline Pipelines::rainMedium() {
        if (!rainMediumPipeline_) {
            const auto blend = premultipliedOver();
            rainMediumPipeline_ = fullscreenPipeline("threepp rain medium pipeline", rainMediumModule_,
                                                     rainPipelineLayout_, kSceneColorFormat, &blend);
        }
        return rainMediumPipeline_;
    }

    wgpu::RenderPipeline Pipelines::rainStreaks() {
        if (rainStreakPipeline_) return rainStreakPipeline_;
        const auto blend = premultipliedOver();
        wgpu::ColorTargetState target{};
        target.format = kSceneColorFormat;
        target.blend = &blend;
        wgpu::FragmentState fragment{};
        fragment.module = rainStreakModule_;
        fragment.entryPoint = "fsMain";
        fragment.targetCount = 1;
        fragment.targets = &target;
        // Tested against the scene, never written: the pass binds the depth
        // read-only so the shader can also sample it for the soft fade.
        wgpu::DepthStencilState depth{};
        depth.format = kSceneDepthFormat;
        depth.depthWriteEnabled = wgpu::OptionalBool::False;
        depth.depthCompare = wgpu::CompareFunction::LessEqual;
        wgpu::RenderPipelineDescriptor descriptor{};
        descriptor.label = "threepp rain streak pipeline";
        descriptor.layout = rainPipelineLayout_;
        descriptor.vertex.module = rainStreakModule_;
        descriptor.vertex.entryPoint = "vsMain";
        descriptor.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        descriptor.primitive.cullMode = wgpu::CullMode::None;
        descriptor.depthStencil = &depth;
        descriptor.fragment = &fragment;
        context_->pushScope();
        rainStreakPipeline_ = context_->device.CreateRenderPipeline(&descriptor);
        context_->popScope("rain streak pipeline");
        return rainStreakPipeline_;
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
