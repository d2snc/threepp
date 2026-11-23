// FFT ocean compute and the bridge from its spatial fields to DisplacedMesh's
// vertex buffers and asynchronous CPU height mirror.

#ifndef THREEPP_WEBGPU_OCEAN_HPP
#define THREEPP_WEBGPU_OCEAN_HPP

#include "WebGPUContext.hpp"
#include "WebGPUResources.hpp"

#include <memory>
#include <unordered_map>
#include <vector>

namespace threepp {
    class DisplacedMesh;
}

namespace threepp::webgpu {

    class Oceans {
    public:
        void create(Context& context);
        void reset();
        void beginFrame(std::uint64_t frame);
        void prepare(DisplacedMesh& mesh, GeometryBuffers& geometry);
        void encode(wgpu::CommandEncoder& encoder, float elapsedSeconds);
        void afterSubmit();
        void sweep(std::uint64_t frame);

        [[nodiscard]] std::size_t oceanCount() const { return states_.size(); }
        [[nodiscard]] std::size_t cascadeCount() const;
        [[nodiscard]] std::size_t readbacksCompleted() const { return readbacksCompleted_; }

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

        wgpu::ShaderModule spectrumModule_;
        wgpu::ShaderModule displaceModule_;
        wgpu::BindGroupLayout spectrumLayout_;
        wgpu::BindGroupLayout fftLayout_;
        wgpu::BindGroupLayout displaceLayout_;
        wgpu::PipelineLayout spectrumPipelineLayout_;
        wgpu::PipelineLayout fftPipelineLayout_;
        wgpu::PipelineLayout displacePipelineLayout_;
        wgpu::ComputePipeline buildSpectrumPipeline_;
        wgpu::ComputePipeline evolvePipeline_;
        wgpu::ComputePipeline displacePipeline_;

        void createPipelines();
        FftPipelines& fft(std::uint32_t size);
        std::shared_ptr<State> makeState(DisplacedMesh& mesh);
        void rebuildGroups(State& state, GeometryBuffers& geometry);
        void scheduleReadback(wgpu::CommandEncoder& encoder, State& state);
    };

}// namespace threepp::webgpu

#endif// THREEPP_WEBGPU_OCEAN_HPP
