#include "WebGPUEnvironment.hpp"

#include "WebGPUUniforms.hpp"

#include "threepp/scenes/Scene.hpp"
#include "threepp/textures/CubeTexture.hpp"

#include <algorithm>
#include <cmath>

namespace threepp::webgpu {

    namespace {

        constexpr std::uint32_t kBrdfSize = 64;
        constexpr std::uint32_t kRadianceLevels = 6;
        constexpr std::uint32_t kPrefilterSamples = 64;
        constexpr float kPi = 3.14159265358979f;

    }// namespace

    void Environment::create(Context& context, Pipelines& pipelines, Resources& resources) {
        reset();
        context_ = &context;
        pipelines_ = &pipelines;
        resources_ = &resources;

        // Equirectangular lookups wrap around in longitude and clamp at the poles.
        wgpu::SamplerDescriptor sampler{};
        sampler.label = "threepp environment sampler";
        sampler.addressModeU = wgpu::AddressMode::Repeat;
        sampler.addressModeV = wgpu::AddressMode::ClampToEdge;
        sampler.magFilter = wgpu::FilterMode::Linear;
        sampler.minFilter = wgpu::FilterMode::Linear;
        sampler.mipmapFilter = wgpu::MipmapFilterMode::Linear;
        sampler_ = context.device.CreateSampler(&sampler);

        wgpu::BufferDescriptor sh{};
        sh.label = "threepp environment SH";
        sh.size = 9 * 16;
        sh.usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
        shBuffer_ = context.device.CreateBuffer(&sh);
        const std::array<float, 36> zeros{};
        context.queue.WriteBuffer(shBuffer_, 0, zeros.data(), sizeof(zeros));

        createBrdfTable();
        ++bindingVersion_;
    }

    void Environment::reset() {
        brdfTexture_ = nullptr;
        brdfView_ = nullptr;
        sampler_ = nullptr;
        shBuffer_ = nullptr;
        radiance_ = nullptr;
        radianceView_ = nullptr;
        radianceLevels_ = 1;
        sourceId_ = ~0u;
        sourceVersion_ = ~0u;
        hasEnvironment_ = false;
        hasSky_ = false;
        skyBindGroup_ = nullptr;
        skyViewHandle_ = nullptr;
        context_ = nullptr;
        pipelines_ = nullptr;
        resources_ = nullptr;
        ++bindingVersion_;
    }

    const wgpu::TextureView& Environment::radianceView() const {
        return radianceView_ ? radianceView_ : resources_->whiteView;
    }

    void Environment::createBrdfTable() {
        wgpu::TextureDescriptor descriptor{};
        descriptor.label = "threepp BRDF table";
        descriptor.size = {kBrdfSize, kBrdfSize, 1};
        descriptor.format = kBrdfLutFormat;
        descriptor.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::TextureBinding;
        brdfTexture_ = context_->device.CreateTexture(&descriptor);
        brdfView_ = brdfTexture_.CreateView();

        auto encoder = context_->device.CreateCommandEncoder();
        wgpu::RenderPassColorAttachment color{};
        color.view = brdfView_;
        color.loadOp = wgpu::LoadOp::Clear;
        color.storeOp = wgpu::StoreOp::Store;
        wgpu::RenderPassDescriptor pass{};
        pass.label = "threepp BRDF table";
        pass.colorAttachmentCount = 1;
        pass.colorAttachments = &color;
        auto encoderPass = encoder.BeginRenderPass(&pass);
        encoderPass.SetPipeline(pipelines_->brdfLut());
        encoderPass.Draw(3);
        encoderPass.End();
        auto commands = encoder.Finish();
        context_->queue.Submit(1, &commands);
    }

    void Environment::update(const Scene* scene, std::uint64_t frame) {
        Texture* environment = scene ? scene->environment.get() : nullptr;
        bool has = false;
        if (environment && dynamic_cast<CubeTexture*>(environment)) {
            warnOnce("cube-map environments are not supported; use an equirectangular texture");
        } else if (environment) {
            if (auto* entry = resources_->texture(*environment, frame, true)) {
                if (environment->id != sourceId_ || environment->version() != sourceVersion_ || !radiance_) {
                    prefilter(*environment, *entry);
                    sourceId_ = environment->id;
                    sourceVersion_ = environment->version();
                    ++bindingVersion_;
                }
                has = true;
            }
        }
        if (has != hasEnvironment_) ++bindingVersion_;
        hasEnvironment_ = has;

        hasSky_ = false;
        if (!scene || !scene->background.isTexture()) return;
        const auto background = scene->background.texture();
        if (!background) return;
        if (dynamic_cast<CubeTexture*>(background.get())) {
            warnOnce("cube-map backgrounds are not supported; use an equirectangular texture");
            return;
        }
        wgpu::TextureView view;
        float maxLod = 0.f;
        if (background.get() == environment && hasEnvironment_ && scene->backgroundBlurriness > 0.f) {
            // A blurred sky that is the environment reads the GGX chain, which
            // is a proper blur rather than a box-filtered mip.
            view = radianceView_;
            maxLod = radianceMaxLod();
        } else if (auto* entry = resources_->texture(*background, frame, scene->backgroundBlurriness > 0.f)) {
            view = entry->view;
            maxLod = static_cast<float>(entry->mipLevels - 1u);
        }
        if (!view) return;
        hasSky_ = true;
        skyMaxLod_ = maxLod;
        if (view.Get() != skyViewHandle_) {
            std::array<wgpu::BindGroupEntry, 2> entries{};
            entries[0].binding = 0;
            entries[0].textureView = view;
            entries[1].binding = 1;
            entries[1].sampler = sampler_;
            wgpu::BindGroupDescriptor group{};
            group.label = "threepp sky bind group";
            group.layout = pipelines_->textureSamplerLayout;
            group.entryCount = entries.size();
            group.entries = entries.data();
            skyBindGroup_ = context_->device.CreateBindGroup(&group);
            skyViewHandle_ = view.Get();
        }
    }

    void Environment::prefilter(Texture& source, TextureEntry& entry) {
        const auto& device = context_->device;
        std::uint32_t width = 512;
        while (width > 64 && width > entry.width) width /= 2u;
        const std::uint32_t height = std::max(1u, width / 2u);

        wgpu::TextureDescriptor descriptor{};
        const std::string label = "threepp environment radiance " + source.name;
        descriptor.label = label.c_str();
        descriptor.size = {width, height, 1};
        descriptor.format = kEnvironmentFormat;
        descriptor.mipLevelCount = kRadianceLevels;
        descriptor.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::TextureBinding;
        radiance_ = device.CreateTexture(&descriptor);
        radianceLevels_ = kRadianceLevels;

        auto encoder = device.CreateCommandEncoder();
        const float sourceLod = std::max(0.f, std::log2(static_cast<float>(entry.width) / static_cast<float>(width)));
        for (std::uint32_t level = 0; level < kRadianceLevels; ++level) {
            PrefilterUniforms uniforms{};
            uniforms.params = {static_cast<float>(level) / static_cast<float>(kRadianceLevels - 1u), sourceLod,
                               static_cast<float>(entry.mipLevels - 1u),
                               4.f * kPi / static_cast<float>(entry.width * entry.height)};
            uniforms.counts = {level == 0 ? 1u : kPrefilterSamples, 0, 0, 0};
            wgpu::BufferDescriptor bufferDescriptor{};
            bufferDescriptor.label = "threepp prefilter parameters";
            bufferDescriptor.size = sizeof(uniforms);
            bufferDescriptor.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
            auto buffer = device.CreateBuffer(&bufferDescriptor);
            context_->queue.WriteBuffer(buffer, 0, &uniforms, sizeof(uniforms));

            std::array<wgpu::BindGroupEntry, 3> entries{};
            entries[0].binding = 0;
            entries[0].textureView = entry.view;
            entries[1].binding = 1;
            entries[1].sampler = sampler_;
            entries[2].binding = 2;
            entries[2].buffer = buffer;
            entries[2].size = sizeof(uniforms);
            wgpu::BindGroupDescriptor group{};
            group.layout = pipelines_->prefilterLayout;
            group.entryCount = entries.size();
            group.entries = entries.data();
            auto bindGroup = device.CreateBindGroup(&group);

            wgpu::TextureViewDescriptor targetView{};
            targetView.baseMipLevel = level;
            targetView.mipLevelCount = 1;
            targetView.dimension = wgpu::TextureViewDimension::e2D;
            wgpu::RenderPassColorAttachment color{};
            color.view = radiance_.CreateView(&targetView);
            color.loadOp = wgpu::LoadOp::Clear;
            color.storeOp = wgpu::StoreOp::Store;
            wgpu::RenderPassDescriptor pass{};
            pass.label = "threepp environment prefilter";
            pass.colorAttachmentCount = 1;
            pass.colorAttachments = &color;
            auto encoderPass = encoder.BeginRenderPass(&pass);
            encoderPass.SetPipeline(pipelines_->prefilter());
            encoderPass.SetBindGroup(0, bindGroup);
            encoderPass.Draw(3);
            encoderPass.End();
        }

        // SH projection over a mip at most 128 texels wide: enough for an
        // order-2 projection, and one workgroup walks it quickly.
        std::uint32_t level = 0;
        while ((entry.width >> level) > 128u && level + 1u < entry.mipLevels) ++level;
        const std::array<std::uint32_t, 4> info{level, std::max(1u, entry.width >> level),
                                                std::max(1u, entry.height >> level), 0};
        wgpu::BufferDescriptor infoDescriptor{};
        infoDescriptor.label = "threepp SH parameters";
        infoDescriptor.size = sizeof(info);
        infoDescriptor.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
        auto infoBuffer = device.CreateBuffer(&infoDescriptor);
        context_->queue.WriteBuffer(infoBuffer, 0, info.data(), sizeof(info));
        std::array<wgpu::BindGroupEntry, 3> entries{};
        entries[0].binding = 0;
        entries[0].textureView = entry.view;
        entries[1].binding = 1;
        entries[1].buffer = shBuffer_;
        entries[1].size = 9 * 16;
        entries[2].binding = 2;
        entries[2].buffer = infoBuffer;
        entries[2].size = sizeof(info);
        wgpu::BindGroupDescriptor group{};
        group.layout = pipelines_->shLayout;
        group.entryCount = entries.size();
        group.entries = entries.data();
        auto bindGroup = device.CreateBindGroup(&group);
        auto compute = encoder.BeginComputePass();
        compute.SetPipeline(pipelines_->sphericalHarmonics());
        compute.SetBindGroup(0, bindGroup);
        compute.DispatchWorkgroups(1);
        compute.End();

        auto commands = encoder.Finish();
        context_->queue.Submit(1, &commands);
        radianceView_ = radiance_.CreateView();
    }

}// namespace threepp::webgpu
