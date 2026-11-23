// C++ mirrors of the WGSL uniform structs. Each one matches its shader struct
// member for member (vec4 and mat4 members only, so std140-style padding never
// differs between the two); the static_asserts pin the sizes the bind group
// layouts declare as minimum binding sizes.

#ifndef THREEPP_WEBGPU_UNIFORMS_HPP
#define THREEPP_WEBGPU_UNIFORMS_HPP

#include <array>
#include <cstdint>

namespace threepp::webgpu {

    using Vec4 = std::array<float, 4>;
    using Mat4 = std::array<float, 16>;

    constexpr Mat4 kIdentity{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

    // frame.wgsl: Frame.
    struct FrameUniforms {
        Mat4 viewProjection{};
        Mat4 view{};
        Mat4 projection{};
        Mat4 inverseViewProjection{};
        Mat4 envRotation = kIdentity;
        Mat4 backgroundRotation = kIdentity;
        Vec4 cameraPosition{};
        Vec4 viewport{};
        Vec4 ambient{};
        Vec4 hemiSky{};
        Vec4 hemiGround{};
        Vec4 hemiDirection{0, 1, 0, 0};
        struct Directional {
            Vec4 direction{};
            Vec4 color{};
        };
        std::array<Directional, 4> directional{};
        Vec4 fogColor{};
        Vec4 fogParams{};
        Vec4 env{};
        Vec4 background{};
    };
    static_assert(sizeof(FrameUniforms) == 672);

    // mesh.wgsl: Object.
    struct ObjectUniforms {
        Mat4 model{};
        Mat4 normalMatrix{};
    };
    static_assert(sizeof(ObjectUniforms) == 128);

    // mesh.wgsl: Material.
    struct MaterialUniforms {
        Vec4 color{1, 1, 1, 1};
        Vec4 emissive{};
        Vec4 pbr{1, 0, 0, 1};
        Vec4 extra{1, 1, 1, 0.04f};
        std::array<std::uint32_t, 4> flags{};
        std::array<Vec4, 12> transforms{};
    };
    static_assert(sizeof(MaterialUniforms) == 272);

    // sprite.wgsl: Sprite.
    struct SpriteUniforms {
        Vec4 center{};
        Vec4 scaleRotation{};
        Vec4 pivot{};
        Vec4 color{};
        Vec4 params{};
        Vec4 output{};
        std::array<Vec4, 2> transform{};
    };
    static_assert(sizeof(SpriteUniforms) == 128);

    // present.wgsl: Present.
    struct PresentUniforms {
        Vec4 clearColor{};
        std::array<std::uint32_t, 4> mode{};
        Vec4 params{};
    };
    static_assert(sizeof(PresentUniforms) == 48);

    // env_prefilter.wgsl: Prefilter.
    struct PrefilterUniforms {
        Vec4 params{};
        std::array<std::uint32_t, 4> counts{};
    };
    static_assert(sizeof(PrefilterUniforms) == 32);

    // mesh.wgsl Material.flags bits.
    namespace material_bits {
        constexpr std::uint32_t kStandard = 0u;
        constexpr std::uint32_t kBasic = 1u;

        constexpr std::uint32_t kMapColor = 1u;
        constexpr std::uint32_t kMapNormal = 2u;
        constexpr std::uint32_t kMapRoughness = 4u;
        constexpr std::uint32_t kMapMetalness = 8u;
        constexpr std::uint32_t kMapEmissive = 16u;
        constexpr std::uint32_t kMapAo = 32u;

        constexpr std::uint32_t kVertexColors = 1u;
        constexpr std::uint32_t kFog = 2u;
        constexpr std::uint32_t kTransparent = 4u;
        constexpr std::uint32_t kFlat = 8u;
        constexpr std::uint32_t kTangents = 16u;
        constexpr std::uint32_t kLegacyLights = 32u;
    }// namespace material_bits

}// namespace threepp::webgpu

#endif// THREEPP_WEBGPU_UNIFORMS_HPP
