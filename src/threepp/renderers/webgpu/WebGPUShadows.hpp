// Cascaded shadow maps for the sun (the first DirectionalLight that casts
// shadows): cascade planning and the depth array the casters render into.
//
// The view range from the camera's near plane to the shadow distance is split
// between uniform and logarithmic spacing (the "practical" split scheme). Each
// slice of the view frustum is enclosed in a sphere whose radius depends only
// on the slice's depths and the field of view, so it does not change as the
// camera turns, and its centre is snapped to the cascade's texel grid in a
// light space that only follows the light. Together that keeps shadow edges
// from shimmering while the camera moves.

#ifndef THREEPP_WEBGPU_SHADOWS_HPP
#define THREEPP_WEBGPU_SHADOWS_HPP

#include "WebGPUPipelines.hpp"
#include "WebGPUUniforms.hpp"

#include "threepp/math/Matrix4.hpp"
#include "threepp/math/Vector3.hpp"

#include <array>
#include <cstdint>

namespace threepp {
    class Camera;
    class DirectionalLight;
}// namespace threepp

namespace threepp::webgpu {

    // WebGPURenderer::ShadowSettings, as the backend reads it.
    struct ShadowConfig {
        std::uint32_t cascades = 4;
        std::uint32_t mapSize = 2048;
        float distance = 600.f;
        float splitLambda = 0.8f;
        float blend = 0.1f;
    };

    struct ShadowPlan {
        std::uint32_t cascades = 0;// 0: no shadows this frame
        std::array<Matrix4, 4> viewProjection;// world to clip, depth 0 toward the light
        std::array<Mat4, 4> receiver{};       // world to (u, v, depth) of the map
        Vec4 splits{};
        Vec4 texels{};
        Vec4 biases{};
        float pcfRadius = 1.f;
        float inverseMapSize = 1.f / 2048.f;
        float blend = 0.1f;
        float intensity = 1.f;
        float normalOffset = 0.f;

        // Light-space boxes of the cascades, for culling casters.
        Vector3 axisX, axisY, axisZ;
        std::array<std::array<float, 5>, 4> boxes{};// centre x, centre y, half size, z min, z max

        [[nodiscard]] bool overlaps(std::uint32_t cascade, const Vector3& center, float radius) const;
    };

    class Shadows {

    public:
        void create(Context& context);
        void reset();

        [[nodiscard]] ShadowPlan plan(const Camera& camera, const DirectionalLight& light, const ShadowConfig& config);

        // The depth array the cascades render into, created for this many
        // layers of this size (and kept while those stay the same).
        void ensureMap(std::uint32_t cascades, std::uint32_t size);

        // What the frame bind group samples: the cascade array, or a 1 x 1
        // stand-in until a map exists.
        [[nodiscard]] const wgpu::TextureView& sampledView() const;
        [[nodiscard]] const wgpu::TextureView& layerView(std::uint32_t cascade) const { return layers_[cascade]; }
        [[nodiscard]] const wgpu::Sampler& sampler() const { return sampler_; }
        // Changes whenever sampledView() does.
        [[nodiscard]] unsigned bindingVersion() const { return bindingVersion_; }

    private:
        Context* context_ = nullptr;
        wgpu::Texture map_;
        wgpu::TextureView arrayView_;
        std::array<wgpu::TextureView, 4> layers_;
        std::uint32_t mapCascades_ = 0;
        std::uint32_t mapSize_ = 0;
        wgpu::Texture dummy_;
        wgpu::TextureView dummyView_;
        wgpu::Sampler sampler_;
        unsigned bindingVersion_ = 0;
    };

}// namespace threepp::webgpu

#endif// THREEPP_WEBGPU_SHADOWS_HPP
