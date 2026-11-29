// FFT ocean compute and the bridge from its spatial fields to DisplacedMesh's
// vertex buffers and asynchronous CPU height mirror.

#ifndef THREEPP_WEBGPU_OCEAN_HPP
#define THREEPP_WEBGPU_OCEAN_HPP

#include "WebGPUContext.hpp"
#include "WebGPUResources.hpp"

#include <array>
#include <memory>
#include <unordered_map>
#include <vector>

namespace threepp {
    class DisplacedMesh;
}

namespace threepp::webgpu {

    class Oceans {
    public:
        struct SensorData {
            wgpu::Buffer heights;
            std::array<std::uint32_t, 4> counts{};// cascade dimensions, active mask
            std::array<std::uint32_t, 4> offsets{};// vec2 offsets in the packed height buffer
            std::array<float, 4> tiles{};         // tile sizes, wave scale
            std::array<float, 4> extent{};        // half x/z, centre x/z
            std::array<float, 4> shape{};         // base y, normal step, active, reserved
            std::array<std::uint32_t, 4> wake{};  // resolution, layers, live mask, vec2 offset
            std::array<std::array<float, 4>, 8> wakePatches{};// origin x/z, size, texel
            std::array<float, 4> climate{};// origin x/z, size x/z (0 = inactive)
            std::array<std::uint32_t, 4> boundsOffsets{};// first pyramid level of each cascade and the wake
            std::array<float, 4> minGain{1.f, 1.f, 1.f, 0.f};
            std::array<float, 4> maxGain{1.f, 1.f, 1.f, 0.f};
            wgpu::TextureView climateView;
        };

        void create(Context& context);
        void reset();
        void beginFrame(std::uint64_t frame);
        // Adds the GPU-written foam colour channel before Resources uploads
        // the geometry. Safe to call every frame.
        void ensureGeometry(DisplacedMesh& mesh);
        void prepare(DisplacedMesh& mesh, GeometryBuffers& geometry);
        void encode(wgpu::CommandEncoder& encoder, float elapsedSeconds);
        void afterSubmit();
        void sweep(std::uint64_t frame);

        [[nodiscard]] std::size_t oceanCount() const { return states_.size(); }
        [[nodiscard]] std::size_t cascadeCount() const;
        [[nodiscard]] std::size_t wakePatchCount() const;
        [[nodiscard]] std::uint64_t wakeSteps() const;
        [[nodiscard]] std::size_t readbacksCompleted() const { return readbacksCompleted_; }
        [[nodiscard]] bool sensorData(unsigned objectId, SensorData& target) const;
        [[nodiscard]] const wgpu::TextureView& defaultClimate() const { return defaultClimate_; }

    private:
        struct State;
        struct FftPipelines {
            wgpu::ShaderModule module;
            wgpu::ComputePipeline horizontal;
            wgpu::ComputePipeline vertical;
        };

        Context* context_ = nullptr;
        std::shared_ptr<int> alive_ = std::make_shared<int>(0);
        std::unordered_map<unsigned, std::shared_ptr<State>> states_;
        std::unordered_map<std::uint32_t, FftPipelines> fftPipelines_;
        std::vector<std::shared_ptr<State>> jobs_;
        std::uint64_t frame_ = 0;
        std::size_t readbacksCompleted_ = 0;
        wgpu::TextureView defaultClimate_;

        wgpu::ShaderModule spectrumModule_;
        wgpu::ShaderModule packModule_;
        wgpu::ShaderModule wakeModule_;
        wgpu::ShaderModule sensorWakeModule_;
        wgpu::ShaderModule displaceModule_;
        wgpu::BindGroupLayout spectrumLayout_;
        wgpu::BindGroupLayout fftLayout_;
        wgpu::BindGroupLayout packLayout_;
        wgpu::BindGroupLayout wakeLayout_;
        wgpu::BindGroupLayout sensorWakeLayout_;
        wgpu::BindGroupLayout displaceLayout_;
        wgpu::PipelineLayout spectrumPipelineLayout_;
        wgpu::PipelineLayout fftPipelineLayout_;
        wgpu::PipelineLayout packPipelineLayout_;
        wgpu::PipelineLayout wakePipelineLayout_;
        wgpu::PipelineLayout sensorWakePipelineLayout_;
        wgpu::PipelineLayout displacePipelineLayout_;
        wgpu::ComputePipeline buildSpectrumPipeline_;
        wgpu::ComputePipeline evolvePipeline_;
        wgpu::ComputePipeline packPipeline_;
        wgpu::ComputePipeline wakePipeline_;
        wgpu::ComputePipeline sensorWakePipeline_;
        wgpu::ComputePipeline sensorBoundsPipeline_;
        wgpu::ComputePipeline displacePipeline_;

        void createPipelines();
        FftPipelines& fft(std::uint32_t size);
        std::shared_ptr<State> makeState(DisplacedMesh& mesh);
        bool updateClimate(State& state);
        void rebuildGroups(State& state, GeometryBuffers& geometry);
        void scheduleReadback(wgpu::CommandEncoder& encoder, State& state);
    };

}// namespace threepp::webgpu

#endif// THREEPP_WEBGPU_OCEAN_HPP
