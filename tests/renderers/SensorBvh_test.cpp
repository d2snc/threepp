#include "threepp/renderers/common/SensorBvh.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include <cmath>
#include <limits>
#include <random>

using namespace threepp;
using namespace threepp::sensor;

namespace {

    std::optional<float> brute(const std::vector<SourceTriangle>& triangles,
                               const Vector3& origin, const Vector3& direction) {
        Vector3 d(direction);
        d.normalize();
        float best = std::numeric_limits<float>::infinity();
        for (const auto& t: triangles) {
            const Vector3 e1 = Vector3(t.b).sub(t.a);
            const Vector3 e2 = Vector3(t.c).sub(t.a);
            Vector3 p;
            p.crossVectors(d, e2);
            const float det = e1.dot(p);
            if (std::abs(det) < 1e-9f) continue;
            const float inv = 1.f / det;
            const Vector3 s = Vector3(origin).sub(t.a);
            const float u = s.dot(p) * inv;
            if (u < 0.f || u > 1.f) continue;
            Vector3 q;
            q.crossVectors(s, e1);
            const float v = d.dot(q) * inv;
            if (v < 0.f || u + v > 1.f) continue;
            const float hit = e2.dot(q) * inv;
            if (hit >= 0.f) best = std::min(best, hit);
        }
        return std::isfinite(best) ? std::optional<float>(best) : std::nullopt;
    }

}// namespace

TEST_CASE("SensorBvh is a stackless depth-first tree with GPU-stable layouts") {
    std::vector<SourceTriangle> triangles;
    for (int z = 0; z < 8; ++z) {
        for (int x = 0; x < 8; ++x) {
            const float fx = static_cast<float>(x), fz = static_cast<float>(z);
            triangles.push_back({{fx, 0, fz}, {fx + 1, 0, fz}, {fx, 0, fz + 1}, x + z * 8, 3, 0});
            triangles.push_back({{fx + 1, 0, fz}, {fx + 1, 0, fz + 1}, {fx, 0, fz + 1}, x + z * 8, 3, 1});
        }
    }
    SensorBvh bvh(triangles);
    REQUIRE(sizeof(BvhNode) == 48);
    REQUIRE(sizeof(BvhTriangle) == 48);
    REQUIRE_FALSE(bvh.nodes().empty());
    REQUIRE(bvh.nodes().front().escape == bvh.nodes().size());
    for (std::size_t i = 0; i < bvh.nodes().size(); ++i) {
        const auto& n = bvh.nodes()[i];
        REQUIRE(n.escape > i);
        REQUIRE(n.escape <= bvh.nodes().size());
        if (n.count) REQUIRE(n.first + n.count <= bvh.triangles().size());
    }

    const auto hit = bvh.trace({2.25f, 3.f, 4.75f}, {0, -1, 0});
    REQUIRE(hit);
    CHECK(hit->distance == Catch::Approx(3.f).margin(1e-6f));
    CHECK(hit->instanceId == 34);
    CHECK(hit->materialIndex == 3);
}

TEST_CASE("SensorBvh agrees with brute force for random rays") {
    std::mt19937 rng(7319);
    std::uniform_real_distribution<float> p(-10.f, 10.f);
    std::uniform_real_distribution<float> s(0.05f, 1.5f);
    std::vector<SourceTriangle> triangles;
    triangles.reserve(400);
    for (std::uint32_t i = 0; i < 400; ++i) {
        const Vector3 a(p(rng), p(rng), p(rng));
        const Vector3 b = Vector3(a).add(Vector3(s(rng), 0.2f * s(rng), 0));
        const Vector3 c = Vector3(a).add(Vector3(0, 0.2f * s(rng), s(rng)));
        triangles.push_back({a, b, c, static_cast<std::int32_t>(i), i % 7, i});
    }
    SensorBvh bvh(triangles);
    for (int i = 0; i < 10000; ++i) {
        const Vector3 origin(p(rng), p(rng), p(rng));
        Vector3 direction(p(rng), p(rng), p(rng));
        if (direction.lengthSq() < 1e-8f) direction.set(0, 1, 0);
        const auto expected = brute(triangles, origin, direction);
        const auto actual = bvh.trace(origin, direction);
        REQUIRE(static_cast<bool>(actual) == static_cast<bool>(expected));
        if (actual) CHECK(actual->distance == Catch::Approx(*expected).margin(1e-4f));
    }
}
