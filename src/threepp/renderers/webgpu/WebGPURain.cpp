#include "WebGPURain.hpp"

#include "threepp/scenes/Weather.hpp"

#include <algorithm>
#include <cmath>

namespace threepp {

    void WebGPURain::update(const Weather& weather, double t, const Vector3& camera, float fullRate) {
        cells.clear();
        for (const auto& cell: weather.rain) {
            const auto centre = cell.centreAt(t);
            cells.push_back({centre.x, centre.z, cell.radius, cell.top, cell.rainRate});
        }
        wind.set(weather.windSpeed * std::cos(weather.windTheta), 0.f, weather.windSpeed * std::sin(weather.windTheta));
        followCentre.copy(camera);
        time = t;
        const double rate = weather.rainRateAt(camera.x, camera.z, t);
        const double fraction = std::clamp(rate / std::max(1e-6, static_cast<double>(fullRate)), 0.0, 1.0);
        liveCount = rate >= cutRate ? static_cast<std::uint32_t>(static_cast<double>(capacity) * fraction) : 0u;
    }

}// namespace threepp

namespace threepp::webgpu {

    void RainRenderer::create(Context& context, Pipelines& pipelines) {
        reset();
        context_ = &context;
        pipelines_ = &pipelines;
        wgpu::BufferDescriptor descriptor{};
        descriptor.label = "threepp rain medium uniforms";
        descriptor.size = sizeof(RainMediumUniforms);
        descriptor.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
        mediumBuffer_ = context.device.CreateBuffer(&descriptor);
        descriptor.label = "threepp rain streak uniforms";
        descriptor.size = sizeof(RainStreakUniforms);
        streakBuffer_ = context.device.CreateBuffer(&descriptor);
    }

    void RainRenderer::reset() {
        mediumBuffer_ = nullptr;
        streakBuffer_ = nullptr;
        mediumGroups_.clear();
        streakGroups_.clear();
        cells_ = streaks_ = 0;
        context_ = nullptr;
        pipelines_ = nullptr;
    }

    void RainRenderer::prepare(const WebGPURain& rain, const Vector3& cameraPosition, std::uint64_t frame) {
        cells_ = 0;
        RainMediumUniforms medium{};
        float marchLength = 0.f;
        const float cut = std::max(rain.cutRate, 1e-6f);
        for (const auto& cell: rain.cells) {
            if (cells_ >= RainMediumUniforms::kMaxCells) break;
            if (!(cell.rainRate >= cut) || !(cell.radius > 0.f) || !(cell.top > 0.f)) continue;
            // Out to where the Gaussian falls below the cut, and no further
            // than three sigma, as the Python demo's density boxes.
            const float reach = cell.radius * std::min(3.f, std::sqrt(2.f * std::log(cell.rainRate / cut)));
            auto& slot = medium.cells[cells_++];
            slot.shape = {cell.x, cell.z, cell.radius, cell.top};
            slot.rate = {cell.rainRate, std::max(reach, 1e-3f), 0.f, 0.f};
            const float dx = cell.x - cameraPosition.x;
            const float dz = cell.z - cameraPosition.z;
            const float horizontal = std::sqrt(dx * dx + dz * dz) + reach;
            const float vertical = std::max(cell.top, std::abs(cameraPosition.y)) + std::abs(cameraPosition.y);
            marchLength = std::max(marchLength, std::sqrt(horizontal * horizontal + vertical * vertical));
        }
        if (cells_ > 0) {
            medium.params = {rain.sigmaA, rain.sigmaB, cut, std::clamp(rain.topFade, 0.f, 1.f)};
            medium.albedo = {rain.albedo.r, rain.albedo.g, rain.albedo.b, std::clamp(rain.anisotropy, -0.95f, 0.95f)};
            medium.counts = {static_cast<float>(cells_), static_cast<float>(std::clamp(rain.mediumSteps, 1, 128)),
                             static_cast<float>(frame % 1024u), marchLength};
            context_->queue.WriteBuffer(mediumBuffer_, 0, &medium, sizeof(medium));
        }

        streaks_ = std::min(rain.liveCount, rain.capacity);
        if (streaks_ > 0) {
            RainStreakUniforms streak{};
            const Vector3 half(std::max(rain.slabHalfExtent.x, 0.01f), std::max(rain.slabHalfExtent.y, 0.01f),
                               std::max(rain.slabHalfExtent.z, 0.01f));
            const Vector3 centre = Vector3(rain.followCentre).add(rain.slabOffset);
            streak.slabMin = {centre.x - half.x, centre.y - half.y, centre.z - half.z, static_cast<float>(rain.time)};
            // The seed travels as a float: 24 bits keep it exact.
            streak.slabSize = {2.f * half.x, 2.f * half.y, 2.f * half.z,
                               static_cast<float>(rain.seed & 0xFFFFFFu)};
            streak.velocity = {rain.wind.x, -std::max(rain.fallSpeed, 0.f), rain.wind.z,
                               std::clamp(rain.speedSpread, 0.f, 0.95f)};
            streak.colorA = {rain.colorA.r, rain.colorA.g, rain.colorA.b, std::clamp(rain.opacity, 0.f, 1.f)};
            streak.colorB = {rain.colorB.r, rain.colorB.g, rain.colorB.b, std::max(rain.brightness, 0.f)};
            streak.params = {std::max(rain.size, 1e-4f), std::max(rain.stretchSeconds, 0.f),
                             std::max(rain.stretchMaxScreen, 0.f), std::max(rain.nearFade, 0.f)};
            streak.params2 = {std::max(rain.depthFade, 1e-3f), std::max(rain.edgeFade, 1e-3f), 0.f, 0.f};
            context_->queue.WriteBuffer(streakBuffer_, 0, &streak, sizeof(streak));
        }
    }

    wgpu::BindGroup RainRenderer::group(std::map<const void*, wgpu::BindGroup>& cache, const wgpu::Buffer& buffer,
                                        std::uint64_t size, const wgpu::TextureView& depth) {
        if (auto it = cache.find(depth.Get()); it != cache.end()) return it->second;
        // Two views alive at a time; older ones belong to targets a resize
        // replaced.
        if (cache.size() >= 4) cache.clear();
        std::array<wgpu::BindGroupEntry, 2> entries{};
        entries[0].binding = 0;
        entries[0].textureView = depth;
        entries[1].binding = 1;
        entries[1].buffer = buffer;
        entries[1].size = size;
        wgpu::BindGroupDescriptor descriptor{};
        descriptor.label = "threepp rain bind group";
        descriptor.layout = pipelines_->rainLayout;
        descriptor.entryCount = entries.size();
        descriptor.entries = entries.data();
        auto bindGroup = context_->device.CreateBindGroup(&descriptor);
        cache.emplace(depth.Get(), bindGroup);
        return bindGroup;
    }

    void RainRenderer::encodeMedium(wgpu::RenderPassEncoder& pass, const wgpu::BindGroup& frameGroup,
                                    const wgpu::TextureView& depth) {
        if (cells_ == 0) return;
        pass.SetPipeline(pipelines_->rainMedium());
        pass.SetBindGroup(0, frameGroup);
        pass.SetBindGroup(1, group(mediumGroups_, mediumBuffer_, sizeof(RainMediumUniforms), depth));
        pass.Draw(3);
    }

    void RainRenderer::encodeStreaks(wgpu::RenderPassEncoder& pass, const wgpu::BindGroup& frameGroup,
                                     const wgpu::TextureView& depth) {
        if (streaks_ == 0) return;
        pass.SetPipeline(pipelines_->rainStreaks());
        pass.SetBindGroup(0, frameGroup);
        pass.SetBindGroup(1, group(streakGroups_, streakBuffer_, sizeof(RainStreakUniforms), depth));
        pass.Draw(6, streaks_);
    }

}// namespace threepp::webgpu
