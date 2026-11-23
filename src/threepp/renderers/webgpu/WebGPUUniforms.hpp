// C++ mirrors of the WGSL uniform structs. Each one matches its shader struct
// member for member (vec4 and mat4 members only, so std140-style padding never
// differs between the two); the static_asserts pin the sizes the bind group
// layouts declare as minimum binding sizes.

#ifndef THREEPP_WEBGPU_UNIFORMS_HPP
#define THREEPP_WEBGPU_UNIFORMS_HPP

#include <array>
#include <cstddef>
#include <cstdint>

namespace threepp::webgpu {

    using Vec4 = std::array<float, 4>;
    using Mat4 = std::array<float, 16>;

    constexpr Mat4 kIdentity{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

    // frame.wgsl: Frame.
    struct FrameUniforms {
        Mat4 viewProjection{};       // jittered while the temporal resolve runs: what rasterises
        Mat4 view{};
        Mat4 projection{};           // jittered as viewProjection
        Mat4 inverseViewProjection{};// of the jittered viewProjection
        Mat4 envRotation = kIdentity;
        Mat4 backgroundRotation = kIdentity;
        Mat4 motionViewProjection{};  // unjittered, this render()
        Mat4 previousViewProjection{};// unjittered, the previous render()
        Mat4 cameraMatrix = kIdentity;// camera.matrixWorld: view space to world
        std::array<Mat4, 4> shadowMatrices{};// world to (u, v, depth) of each cascade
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
        Vec4 shadowSplits{};// view depth at which each cascade ends
        Vec4 shadowTexels{};// world size of one texel of each cascade
        Vec4 shadowBiases{};// depth added to a receiver before the compare, per cascade
        Vec4 shadow{};      // x: 1 + index of the shadowed directional light (0: none), y: cascades, z: PCF radius in texels, w: 1 / map size
        Vec4 shadowExtra{}; // x: blended fraction of a cascade, y: shadow intensity, z: normal offset in metres (0: 1.5 texels)
    };
    static_assert(sizeof(FrameUniforms) == 1200);

    // mesh.wgsl: Object.
    struct ObjectUniforms {
        Mat4 model{};
        Mat4 normalMatrix{};
        Mat4 previousModel{};// the model matrix of the previous render(), for motion vectors
        Vec4 params{};       // x: 1 when the object receives shadows
    };
    static_assert(sizeof(ObjectUniforms) == 208);

    // mesh.wgsl: ShadowPass, one block per cascade.
    struct ShadowPassUniforms {
        Mat4 viewProjection{};
        Vec4 params{};
    };
    static_assert(sizeof(ShadowPassUniforms) == 80);

    // mesh.wgsl: Material.
    struct MaterialUniforms {
        Vec4 color{1, 1, 1, 1};
        Vec4 emissive{};
        Vec4 pbr{1, 0, 0, 1};
        Vec4 extra{1, 1, 1, 0.04f};
        std::array<std::uint32_t, 4> flags{};
        Vec4 physical{1.5f, 0.f, 0.f, 0.f};// ior, transmission, thickness, attenuation distance
        Vec4 attenuation{1, 1, 1, 0};      // attenuation colour, scatter distance
        Vec4 scatter{};                     // scatter colour
        std::array<Vec4, 12> transforms{};
    };
    static_assert(sizeof(MaterialUniforms) == 320);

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
        Vec4 params{};// x: exposure, y: sharpness (0 = off)
    };
    static_assert(sizeof(PresentUniforms) == 48);

    // taa_resolve.wgsl: Temporal.
    struct TemporalUniforms {
        Mat4 inverseViewProjection{}; // jittered, this frame: depth to world
        Mat4 previousViewProjection{};// unjittered, the previous frame
        Vec4 jitter{};                // xy: how far this frame's image is shifted, internal pixels (x right, y down)
        Vec4 sizes{};                 // xy: internal size, zw: output size
        Vec4 params{};                // x: weight of the current frame, y: 1 when the history restarts, z: relative depth tolerance
        Vec4 depth{};                 // previous projection: x = P[10], y = P[14], z = 1 for a perspective camera
    };
    static_assert(sizeof(TemporalUniforms) == 192);

    // rain_medium.wgsl: Medium.
    struct RainMediumUniforms {
        static constexpr std::size_t kMaxCells = 8;
        struct Cell {
            Vec4 shape{};// x, z of the centre, Gaussian radius, top (world y)
            Vec4 rate{}; // x: rain rate at the centre (mm/h), y: radius out to which it is marched
        };
        Vec4 params{}; // x: sigma A (1/m), y: sigma exponent B, z: rate cut (mm/h), w: faded fraction of the top
        Vec4 albedo{}; // rgb, w: Henyey-Greenstein anisotropy
        Vec4 counts{}; // x: cells, y: steps per cell, z: frame index (dither), w: march length for the sky
        std::array<Cell, kMaxCells> cells{};
    };
    static_assert(sizeof(RainMediumUniforms) == 304);

    // rain_streaks.wgsl: Streaks.
    struct RainStreakUniforms {
        Vec4 slabMin{};  // xyz: corner of the slab that follows the camera, w: time (s)
        Vec4 slabSize{}; // xyz, w: seed
        Vec4 velocity{}; // xyz: wind x, -fall speed, wind z; w: speed spread
        Vec4 colorA{};   // rgb, a: opacity
        Vec4 colorB{};   // rgb, a: brightness
        Vec4 params{};   // x: half width (m), y: stretch (s), z: stretch cap (fraction of the screen height), w: near fade (m)
        Vec4 params2{};  // x: depth fade (m), y: slab edge fade (m)
    };
    static_assert(sizeof(RainStreakUniforms) == 112);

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
        constexpr std::uint32_t kPhysical = 2u;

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
