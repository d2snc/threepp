// The renderer side of WebGPURain: the rain cells' medium, ray-marched over
// the opaque image (rain_medium.wgsl), and the streaks around the camera
// (rain_streaks.wgsl). Neither has per-drop or per-voxel CPU work: a frame
// uploads two small uniform blocks.

#ifndef THREEPP_WEBGPU_RAIN_HPP
#define THREEPP_WEBGPU_RAIN_HPP

#include "WebGPUPipelines.hpp"
#include "WebGPUUniforms.hpp"

#include "threepp/renderers/WebGPURenderer.hpp"

#include <cstdint>
#include <map>

namespace threepp::webgpu {

    class RainRenderer {

    public:
        void create(Context& context, Pipelines& pipelines);
        void reset();

        // Packs this render()'s uniforms: the cells with rain above the cut,
        // and the live streaks.
        void prepare(const WebGPURain& rain, const Vector3& cameraPosition, std::uint64_t frame);

        [[nodiscard]] std::uint32_t cells() const { return cells_; }
        [[nodiscard]] std::uint32_t streaks() const { return streaks_; }

        // Fullscreen, over the scene colour; the depth is sampled, not attached.
        void encodeMedium(wgpu::RenderPassEncoder& pass, const wgpu::BindGroup& frameGroup,
                          const wgpu::TextureView& depth);
        // In a pass with the same depth attached read-only.
        void encodeStreaks(wgpu::RenderPassEncoder& pass, const wgpu::BindGroup& frameGroup,
                           const wgpu::TextureView& depth);

    private:
        Context* context_ = nullptr;
        Pipelines* pipelines_ = nullptr;
        wgpu::Buffer mediumBuffer_;
        wgpu::Buffer streakBuffer_;
        // Keyed by the depth view: the scene depth alternates between two.
        std::map<const void*, wgpu::BindGroup> mediumGroups_;
        std::map<const void*, wgpu::BindGroup> streakGroups_;
        std::uint32_t cells_ = 0;
        std::uint32_t streaks_ = 0;

        wgpu::BindGroup group(std::map<const void*, wgpu::BindGroup>& cache, const wgpu::Buffer& buffer,
                              std::uint64_t size, const wgpu::TextureView& depth);
    };

}// namespace threepp::webgpu

#endif// THREEPP_WEBGPU_RAIN_HPP
