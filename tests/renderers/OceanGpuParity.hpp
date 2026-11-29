#ifndef THREEPP_TEST_OCEAN_GPU_PARITY_HPP
#define THREEPP_TEST_OCEAN_GPU_PARITY_HPP

#include "threepp/objects/DisplacedMesh.hpp"

#include <array>

namespace oceanparity {

    constexpr unsigned dimension = 64;
    constexpr std::array<float, 3> tile{64.f, 16.f, 4.f};
    constexpr float simulationTime = 3.25f;
    constexpr std::array<std::array<float, 2>, 12> points{{
            {0.f, 0.f}, {1.3f, -0.7f}, {4.6f, 2.35f}, {-1.25f, 6.25f},
            {-4.f, -6.8f}, {4.5f, -3.5f}, {-9.5f, -5.5f}, {-8.1f, 0.7f},
            {0.f, 3.2f}, {6.f, 1.f}, {1.f, -7.f}, {5.15f, -0.37f}}};

    // height, normal x/y/z. From OceanFftShared_test --export-webgpu-fixture.
    constexpr std::array<std::array<float, 4>, points.size()> vulkan{{
            {+0.214438766f, +0.039096970f, +0.997584581f, +0.057414483f},
            {+0.189603537f, +0.088042483f, +0.995970905f, +0.017041676f},
            {-0.232184589f, +0.051154375f, +0.997833669f, +0.041366518f},
            {+0.121577248f, -0.014526659f, +0.999306083f, +0.034299213f},
            {-0.210544288f, +0.099031232f, +0.994323730f, +0.038900200f},
            {+0.057677988f, -0.011011965f, +0.999254167f, -0.037009701f},
            {+0.014891535f, +0.012441838f, +0.999919891f, +0.002307890f},
            {+0.002514423f, +0.179462478f, +0.975895584f, +0.124181911f},
            {+0.143483266f, +0.001652765f, +0.999452174f, -0.033055812f},
            {-0.156152874f, +0.005871247f, +0.999190271f, -0.039802589f},
            {+0.028422337f, -0.045349650f, +0.994925857f, -0.089810602f},
            {-0.100278847f, +0.037602566f, +0.999273598f, -0.006200046f}}};

    inline void configure(threepp::DisplacedMesh& mesh) {
        auto& p = mesh.params;
        p.tileSize0 = tile[0];
        p.tileSize1 = tile[1];
        p.tileSize2 = tile[2];
        p.textureSize0 = p.textureSize1 = p.textureSize2 = dimension;
        p.windSpeed = 9.6f;
        p.windTheta = 0.5f;
        p.fetch = 8000.f;
        p.choppiness = 0.f;
    }

}// namespace oceanparity

#endif
