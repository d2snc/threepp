#include "SensorBvh.hpp"

#include <algorithm>
#include <array>
#include <cmath>

using namespace threepp;
using namespace threepp::sensor;

namespace {

    struct Bounds {
        Vector3 lo{std::numeric_limits<float>::infinity(),
                   std::numeric_limits<float>::infinity(),
                   std::numeric_limits<float>::infinity()};
        Vector3 hi{-std::numeric_limits<float>::infinity(),
                   -std::numeric_limits<float>::infinity(),
                   -std::numeric_limits<float>::infinity()};

        void point(const Vector3& p) {
            lo.x = std::min(lo.x, p.x); lo.y = std::min(lo.y, p.y); lo.z = std::min(lo.z, p.z);
            hi.x = std::max(hi.x, p.x); hi.y = std::max(hi.y, p.y); hi.z = std::max(hi.z, p.z);
        }
        void triangle(const SourceTriangle& t) { point(t.a); point(t.b); point(t.c); }
        void merge(const Bounds& b) { point(b.lo); point(b.hi); }
        [[nodiscard]] float area() const {
            const float x = std::max(0.f, hi.x - lo.x);
            const float y = std::max(0.f, hi.y - lo.y);
            const float z = std::max(0.f, hi.z - lo.z);
            return 2.f * (x * y + x * z + y * z);
        }
    };

    Vector3 centroid(const SourceTriangle& t) {
        return Vector3(t.a).add(t.b).add(t.c).multiplyScalar(1.f / 3.f);
    }

    float axis(const Vector3& p, int a) {
        return a == 0 ? p.x : (a == 1 ? p.y : p.z);
    }

    bool boxHit(const BvhNode& n, const Vector3& o, const Vector3& d, float t0, float t1) {
        const float mn[3]{n.minX, n.minY, n.minZ};
        const float mx[3]{n.maxX, n.maxY, n.maxZ};
        const float oo[3]{o.x, o.y, o.z};
        const float dd[3]{d.x, d.y, d.z};
        for (int i = 0; i < 3; ++i) {
            if (std::abs(dd[i]) < 1e-20f) {
                if (oo[i] < mn[i] || oo[i] > mx[i]) return false;
                continue;
            }
            const float inv = 1.f / dd[i];
            float a = (mn[i] - oo[i]) * inv;
            float b = (mx[i] - oo[i]) * inv;
            if (a > b) std::swap(a, b);
            t0 = std::max(t0, a);
            t1 = std::min(t1, b);
            if (t0 > t1) return false;
        }
        return true;
    }

    bool triangleHit(const BvhTriangle& t, const Vector3& o, const Vector3& d,
                     float t0, float t1, float& distance) {
        const Vector3 e1(t.e1x, t.e1y, t.e1z);
        const Vector3 e2(t.e2x, t.e2y, t.e2z);
        Vector3 p;
        p.crossVectors(d, e2);
        const float det = e1.dot(p);
        if (std::abs(det) < 1e-9f) return false;
        const float inv = 1.f / det;
        Vector3 s(o.x - t.ax, o.y - t.ay, o.z - t.az);
        const float u = s.dot(p) * inv;
        if (u < 0.f || u > 1.f) return false;
        Vector3 q;
        q.crossVectors(s, e1);
        const float v = d.dot(q) * inv;
        if (v < 0.f || u + v > 1.f) return false;
        const float hit = e2.dot(q) * inv;
        if (hit < t0 || hit > t1) return false;
        distance = hit;
        return true;
    }

}// namespace

SensorBvh::SensorBvh(std::vector<SourceTriangle> triangles, std::uint32_t leafSize)
    : source_(std::move(triangles)), leafSize_(std::clamp(leafSize, 1u, 32u)) {
    if (!source_.empty()) {
        nodes_.reserve(source_.size() * 2);
        build(0, static_cast<std::uint32_t>(source_.size()));
        triangles_.reserve(source_.size());
        for (const auto& t: source_) {
            const Vector3 e1 = Vector3(t.b).sub(t.a);
            const Vector3 e2 = Vector3(t.c).sub(t.a);
            BvhTriangle out;
            out.ax = t.a.x; out.ay = t.a.y; out.az = t.a.z;
            out.instanceId = static_cast<std::uint32_t>(t.instanceId);
            out.e1x = e1.x; out.e1y = e1.y; out.e1z = e1.z;
            out.materialIndex = t.materialIndex;
            out.e2x = e2.x; out.e2y = e2.y; out.e2z = e2.z;
            out.primitiveIndex = t.primitiveIndex;
            triangles_.push_back(out);
        }
        source_.clear();
        source_.shrink_to_fit();
    }
}

std::uint32_t SensorBvh::build(std::uint32_t begin, std::uint32_t end) {
    const std::uint32_t index = static_cast<std::uint32_t>(nodes_.size());
    nodes_.emplace_back();

    Bounds bounds, centres;
    for (std::uint32_t i = begin; i < end; ++i) {
        bounds.triangle(source_[i]);
        centres.point(centroid(source_[i]));
    }
    BvhNode& initial = nodes_[index];
    initial.minX = bounds.lo.x; initial.minY = bounds.lo.y; initial.minZ = bounds.lo.z;
    initial.maxX = bounds.hi.x; initial.maxY = bounds.hi.y; initial.maxZ = bounds.hi.z;

    const std::uint32_t count = end - begin;
    if (count <= leafSize_) {
        initial.first = begin;
        initial.count = count;
        initial.escape = index + 1;
        return index;
    }

    const Vector3 extent = Vector3(centres.hi).sub(centres.lo);
    int splitAxis = extent.x >= extent.y && extent.x >= extent.z ? 0 : (extent.y >= extent.z ? 1 : 2);
    const float cmin = axis(centres.lo, splitAxis);
    const float cmax = axis(centres.hi, splitAxis);
    std::uint32_t middle = begin;

    if (cmax - cmin > 1e-8f) {
        constexpr int kBins = 16;
        struct Bin { Bounds bounds; std::uint32_t count = 0; };
        std::array<Bin, kBins> bins;
        const float scale = static_cast<float>(kBins) / (cmax - cmin);
        for (std::uint32_t i = begin; i < end; ++i) {
            const int b = std::clamp(static_cast<int>((axis(centroid(source_[i]), splitAxis) - cmin) * scale), 0, kBins - 1);
            bins[b].bounds.triangle(source_[i]);
            ++bins[b].count;
        }
        std::array<float, kBins - 1> leftArea{}, rightArea{};
        std::array<std::uint32_t, kBins - 1> leftCount{}, rightCount{};
        Bounds lb, rb;
        std::uint32_t lc = 0, rc = 0;
        for (int i = 0; i < kBins - 1; ++i) {
            if (bins[i].count) lb.merge(bins[i].bounds);
            lc += bins[i].count;
            leftArea[i] = lb.area(); leftCount[i] = lc;
            const int j = kBins - 1 - i;
            if (bins[j].count) rb.merge(bins[j].bounds);
            rc += bins[j].count;
            rightArea[j - 1] = rb.area(); rightCount[j - 1] = rc;
        }
        float best = std::numeric_limits<float>::infinity();
        int bestBin = -1;
        for (int i = 0; i < kBins - 1; ++i) {
            if (!leftCount[i] || !rightCount[i]) continue;
            const float cost = leftArea[i] * leftCount[i] + rightArea[i] * rightCount[i];
            if (cost < best) { best = cost; bestBin = i; }
        }
        if (bestBin >= 0) {
            const float plane = cmin + (cmax - cmin) * static_cast<float>(bestBin + 1) / kBins;
            auto it = std::partition(source_.begin() + begin, source_.begin() + end,
                                     [&](const SourceTriangle& t) { return axis(centroid(t), splitAxis) < plane; });
            middle = static_cast<std::uint32_t>(std::distance(source_.begin(), it));
        }
    }

    if (middle == begin || middle == end) {
        middle = begin + count / 2;
        std::nth_element(source_.begin() + begin, source_.begin() + middle, source_.begin() + end,
                         [&](const SourceTriangle& a, const SourceTriangle& b) {
                             return axis(centroid(a), splitAxis) < axis(centroid(b), splitAxis);
                         });
    }

    nodes_[index].first = index + 1;
    build(begin, middle);
    build(middle, end);
    nodes_[index].escape = static_cast<std::uint32_t>(nodes_.size());
    return index;
}

std::optional<BvhHit> SensorBvh::trace(const Vector3& origin, const Vector3& direction,
                                       float minDistance, float maxDistance) const {
    if (nodes_.empty() || direction.lengthSq() < 1e-20f) return std::nullopt;
    Vector3 dir(direction);
    dir.normalize();
    BvhHit best;
    best.distance = maxDistance;
    std::uint32_t nodeIndex = 0;
    while (nodeIndex < nodes_.size()) {
        const auto& node = nodes_[nodeIndex];
        if (!boxHit(node, origin, dir, minDistance, best.distance)) {
            nodeIndex = node.escape;
            continue;
        }
        if (!node.count) {
            ++nodeIndex;
            continue;
        }
        for (std::uint32_t i = 0; i < node.count; ++i) {
            const auto& tri = triangles_[node.first + i];
            float d = 0.f;
            if (!triangleHit(tri, origin, dir, minDistance, best.distance, d)) continue;
            best.distance = d;
            best.position.copy(dir).multiplyScalar(d).add(origin);
            Vector3 e1(tri.e1x, tri.e1y, tri.e1z), e2(tri.e2x, tri.e2y, tri.e2z);
            best.normal.crossVectors(e1, e2).normalize();
            if (best.normal.dot(dir) > 0.f) best.normal.multiplyScalar(-1.f);
            best.instanceId = static_cast<std::int32_t>(tri.instanceId);
            best.materialIndex = tri.materialIndex;
            best.primitiveIndex = tri.primitiveIndex;
        }
        ++nodeIndex;
    }
    return std::isfinite(best.distance) && best.distance < maxDistance ? std::optional<BvhHit>(best) : std::nullopt;
}

SensorTlas::SensorTlas(std::vector<TlasSource> instances, std::uint32_t leafSize)
    : source_(std::move(instances)), leafSize_(std::clamp(leafSize, 1u, 32u)) {
    if (source_.empty()) return;
    nodes_.reserve(source_.size() * 2u);
    build(0, static_cast<std::uint32_t>(source_.size()));
    instanceIndices_.reserve(source_.size());
    for (const auto& source: source_) instanceIndices_.push_back(source.instanceIndex);
    source_.clear();
    source_.shrink_to_fit();
}

void SensorTlas::refit(std::span<const TlasSource> bounds) {
    auto mergeNode = [](Bounds& extent, const BvhNode& node) {
        extent.point({node.minX, node.minY, node.minZ});
        extent.point({node.maxX, node.maxY, node.maxZ});
    };
    // Preorder layout: both children have already been refitted when walking backwards.
    for (auto it = nodes_.rbegin(); it != nodes_.rend(); ++it) {
        auto& node = *it;
        Bounds extent;
        if (node.count == 0) {
            mergeNode(extent, nodes_[node.first]);
            mergeNode(extent, nodes_[nodes_[node.first].escape]);
        } else {
            for (std::uint32_t i = node.first; i < node.first + node.count; ++i) {
                const auto& instance = bounds[instanceIndices_[i]];
                extent.point(instance.min);
                extent.point(instance.max);
            }
        }
        node.minX = extent.lo.x;
        node.minY = extent.lo.y;
        node.minZ = extent.lo.z;
        node.maxX = extent.hi.x;
        node.maxY = extent.hi.y;
        node.maxZ = extent.hi.z;
    }
}

std::uint32_t SensorTlas::build(std::uint32_t begin, std::uint32_t end) {
    const auto index = static_cast<std::uint32_t>(nodes_.size());
    nodes_.emplace_back();
    Bounds bounds, centres;
    for (std::uint32_t i = begin; i < end; ++i) {
        bounds.point(source_[i].min);
        bounds.point(source_[i].max);
        centres.point(Vector3(source_[i].min).add(source_[i].max).multiplyScalar(0.5f));
    }
    nodes_[index].minX = bounds.lo.x;
    nodes_[index].minY = bounds.lo.y;
    nodes_[index].minZ = bounds.lo.z;
    nodes_[index].maxX = bounds.hi.x;
    nodes_[index].maxY = bounds.hi.y;
    nodes_[index].maxZ = bounds.hi.z;

    const auto count = end - begin;
    if (count <= leafSize_) {
        nodes_[index].first = begin;
        nodes_[index].count = count;
        nodes_[index].escape = index + 1;
        return index;
    }

    const Vector3 extent = Vector3(centres.hi).sub(centres.lo);
    const int splitAxis = extent.x >= extent.y && extent.x >= extent.z ? 0 :
                          (extent.y >= extent.z ? 1 : 2);
    const float cmin = axis(centres.lo, splitAxis);
    const float cmax = axis(centres.hi, splitAxis);
    auto centre = [](const TlasSource& source) {
        return Vector3(source.min).add(source.max).multiplyScalar(0.5f);
    };
    std::uint32_t middle = begin;

    if (cmax - cmin > 1e-8f) {
        constexpr int kBins = 16;
        struct Bin { Bounds bounds; std::uint32_t count = 0; };
        std::array<Bin, kBins> bins;
        const float scale = static_cast<float>(kBins) / (cmax - cmin);
        for (std::uint32_t i = begin; i < end; ++i) {
            const int bin = std::clamp(static_cast<int>((axis(centre(source_[i]), splitAxis) - cmin) * scale),
                                       0, kBins - 1);
            bins[bin].bounds.point(source_[i].min);
            bins[bin].bounds.point(source_[i].max);
            ++bins[bin].count;
        }
        std::array<float, kBins - 1> leftArea{}, rightArea{};
        std::array<std::uint32_t, kBins - 1> leftCount{}, rightCount{};
        Bounds left, right;
        std::uint32_t lc = 0, rc = 0;
        for (int i = 0; i < kBins - 1; ++i) {
            if (bins[i].count) left.merge(bins[i].bounds);
            lc += bins[i].count;
            leftArea[i] = left.area();
            leftCount[i] = lc;
            const int j = kBins - 1 - i;
            if (bins[j].count) right.merge(bins[j].bounds);
            rc += bins[j].count;
            rightArea[j - 1] = right.area();
            rightCount[j - 1] = rc;
        }
        float best = std::numeric_limits<float>::infinity();
        int bestBin = -1;
        for (int i = 0; i < kBins - 1; ++i) {
            if (!leftCount[i] || !rightCount[i]) continue;
            const float cost = leftArea[i] * leftCount[i] + rightArea[i] * rightCount[i];
            if (cost < best) {
                best = cost;
                bestBin = i;
            }
        }
        if (bestBin >= 0) {
            const float plane = cmin + (cmax - cmin) * static_cast<float>(bestBin + 1) / kBins;
            auto it = std::partition(source_.begin() + begin, source_.begin() + end,
                                     [&](const TlasSource& source) {
                                         return axis(centre(source), splitAxis) < plane;
                                     });
            middle = static_cast<std::uint32_t>(std::distance(source_.begin(), it));
        }
    }
    if (middle == begin || middle == end) {
        middle = begin + count / 2u;
        std::nth_element(source_.begin() + begin, source_.begin() + middle, source_.begin() + end,
                         [&](const TlasSource& a, const TlasSource& b) {
                             return axis(centre(a), splitAxis) < axis(centre(b), splitAxis);
                         });
    }
    nodes_[index].first = index + 1;
    build(begin, middle);
    build(middle, end);
    nodes_[index].escape = static_cast<std::uint32_t>(nodes_.size());
    return index;
}
