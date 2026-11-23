#include "WebGPUShadows.hpp"

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/cameras/PerspectiveCamera.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/math/MathUtils.hpp"

#include <algorithm>
#include <cmath>

namespace threepp::webgpu {

    bool ShadowPlan::overlaps(std::uint32_t cascade, const Vector3& center, float radius) const {
        if (radius < 0.f) return true;
        const auto& box = boxes[cascade];
        const float x = axisX.dot(center) - box[0];
        const float y = axisY.dot(center) - box[1];
        const float z = axisZ.dot(center);
        return std::abs(x) <= box[2] + radius && std::abs(y) <= box[2] + radius && z >= box[3] - radius &&
               z <= box[4] + radius;
    }

    void Shadows::create(Context& context) {
        reset();
        context_ = &context;
        wgpu::SamplerDescriptor sampler{};
        sampler.label = "threepp shadow comparison sampler";
        sampler.magFilter = wgpu::FilterMode::Linear;
        sampler.minFilter = wgpu::FilterMode::Linear;
        sampler.compare = wgpu::CompareFunction::LessEqual;
        sampler_ = context.device.CreateSampler(&sampler);

        wgpu::TextureDescriptor dummy{};
        dummy.label = "threepp shadow map stand-in";
        dummy.size = {1, 1, 1};
        dummy.format = kShadowFormat;
        dummy.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::RenderAttachment;
        dummy_ = context.device.CreateTexture(&dummy);
        wgpu::TextureViewDescriptor view{};
        view.dimension = wgpu::TextureViewDimension::e2DArray;
        view.arrayLayerCount = 1;
        dummyView_ = dummy_.CreateView(&view);
        ++bindingVersion_;
    }

    void Shadows::reset() {
        map_ = nullptr;
        arrayView_ = nullptr;
        layers_ = {};
        mapCascades_ = mapSize_ = 0;
        dummy_ = nullptr;
        dummyView_ = nullptr;
        sampler_ = nullptr;
        context_ = nullptr;
        ++bindingVersion_;
    }

    const wgpu::TextureView& Shadows::sampledView() const {
        return arrayView_ ? arrayView_ : dummyView_;
    }

    void Shadows::ensureMap(std::uint32_t cascades, std::uint32_t size) {
        if (map_ && cascades == mapCascades_ && size == mapSize_) return;
        wgpu::TextureDescriptor descriptor{};
        descriptor.label = "threepp sun shadow cascades";
        descriptor.size = {size, size, cascades};
        descriptor.format = kShadowFormat;
        descriptor.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::TextureBinding;
        map_ = context_->device.CreateTexture(&descriptor);
        wgpu::TextureViewDescriptor array{};
        array.dimension = wgpu::TextureViewDimension::e2DArray;
        array.baseArrayLayer = 0;
        array.arrayLayerCount = cascades;
        arrayView_ = map_.CreateView(&array);
        layers_ = {};
        for (std::uint32_t layer = 0; layer < cascades; ++layer) {
            wgpu::TextureViewDescriptor single{};
            single.dimension = wgpu::TextureViewDimension::e2D;
            single.baseArrayLayer = layer;
            single.arrayLayerCount = 1;
            layers_[layer] = map_.CreateView(&single);
        }
        mapCascades_ = cascades;
        mapSize_ = size;
        ++bindingVersion_;
    }

    ShadowPlan Shadows::plan(const Camera& camera, const DirectionalLight& light, const ShadowConfig& config) {
        ShadowPlan plan;
        const auto cascades = std::clamp(config.cascades, 1u, 4u);
        const auto mapSize = std::clamp(config.mapSize, 64u, std::max(64u, context_->limits.maxTextureDimension2D));

        const float nearPlane = std::max(camera.nearPlane, 1e-3f);
        const float farPlane = std::min(camera.farPlane, config.distance);
        if (!(farPlane > nearPlane * 1.01f)) return plan;

        bool perspective = true;
        float tanX = 1.f, tanY = 1.f, halfWidth = 1.f, halfHeight = 1.f;
        if (const auto* p = dynamic_cast<const PerspectiveCamera*>(&camera)) {
            tanY = std::tan(math::degToRad(p->fov) * 0.5f) / std::max(p->zoom, 1e-6f);
            tanX = tanY * p->aspect;
        } else if (const auto* o = dynamic_cast<const OrthographicCamera*>(&camera)) {
            perspective = false;
            halfWidth = std::abs(o->right - o->left) * 0.5f / std::max(o->zoom, 1e-6f);
            halfHeight = std::abs(o->top - o->bottom) * 0.5f / std::max(o->zoom, 1e-6f);
        } else {
            return plan;
        }

        const auto& m = camera.matrixWorld->elements;
        const Vector3 position(m[12], m[13], m[14]);
        Vector3 forward(-m[8], -m[9], -m[10]);
        if (forward.lengthSq() < 1e-12f) forward.set(0, 0, -1);
        forward.normalize();

        Vector3 lightPosition, targetPosition;
        lightPosition.setFromMatrixPosition(*light.matrixWorld);
        targetPosition.setFromMatrixPosition(*light.target().matrixWorld);
        Vector3 toLight = lightPosition.sub(targetPosition);
        if (toLight.lengthSq() < 1e-12f) toLight.set(0, 1, 0);
        toLight.normalize();
        const Vector3 up = std::abs(toLight.y) < 0.99f ? Vector3(0, 1, 0) : Vector3(1, 0, 0);
        plan.axisX.crossVectors(up, toLight).normalize();
        plan.axisY.crossVectors(toLight, plan.axisX);
        plan.axisZ = toLight;

        std::array<float, 5> bounds{};
        bounds[0] = nearPlane;
        for (std::uint32_t i = 1; i <= cascades; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(cascades);
            const float logarithmic = nearPlane * std::pow(farPlane / nearPlane, t);
            const float uniform = nearPlane + (farPlane - nearPlane) * t;
            bounds[i] = config.splitLambda * logarithmic + (1.f - config.splitLambda) * uniform;
        }
        bounds[cascades] = farPlane;

        const auto* shadow = light.shadow.get();
        Matrix4 toUv;
        toUv.set(0.5f, 0, 0, 0.5f, 0, -0.5f, 0, 0.5f, 0, 0, 1, 0, 0, 0, 0, 1);
        const float k2 = tanX * tanX + tanY * tanY;
        for (std::uint32_t c = 0; c < cascades; ++c) {
            const float a = bounds[c];
            const float b = bounds[c + 1];
            float centreDepth, radius;
            if (perspective) {
                // The smallest sphere through the slice's near and far corners,
                // centred on the view axis.
                centreDepth = std::min(b, 0.5f * (a + b) * (1.f + k2));
                const float nearCorner = (centreDepth - a) * (centreDepth - a) + a * a * k2;
                const float farCorner = (b - centreDepth) * (b - centreDepth) + b * b * k2;
                radius = std::sqrt(std::max(nearCorner, farCorner));
            } else {
                centreDepth = 0.5f * (a + b);
                radius = std::sqrt(halfWidth * halfWidth + halfHeight * halfHeight + 0.25f * (b - a) * (b - a));
            }
            // A radius that only steps in sixteenths of a metre: rounding error
            // must not change the texel size from one frame to the next.
            radius = std::ceil(radius * 16.f) / 16.f;
            const Vector3 centre = Vector3(position).addScaledVector(forward, centreDepth);
            const float texel = 2.f * radius / static_cast<float>(mapSize);
            const float cx = std::floor(plan.axisX.dot(centre) / texel) * texel;
            const float cy = std::floor(plan.axisY.dot(centre) / texel) * texel;
            const float cz = plan.axisZ.dot(centre);
            // Toward the light the box reaches well past the sphere: casters
            // outside the view (a hill, a tall building) still shadow it.
            const float zMin = cz - radius;
            const float zMax = cz + radius + std::max(4.f * radius, 500.f);
            const float zRange = zMax - zMin;
            const auto& x = plan.axisX;
            const auto& y = plan.axisY;
            const auto& z = plan.axisZ;
            auto& viewProjection = plan.viewProjection[c];
            viewProjection.set(x.x / radius, x.y / radius, x.z / radius, -cx / radius,
                               y.x / radius, y.y / radius, y.z / radius, -cy / radius,
                               -z.x / zRange, -z.y / zRange, -z.z / zRange, zMax / zRange,
                               0, 0, 0, 1);
            Matrix4 receiver;
            receiver.multiplyMatrices(toUv, viewProjection);
            plan.receiver[c] = receiver.elements;
            plan.splits[c] = b;
            plan.texels[c] = texel;
            // Half a texel of depth toward the light by default, plus the
            // light's own bias (three.js: negative = toward the light).
            plan.biases[c] = (shadow ? shadow->bias : 0.f) - 0.5f * texel / zRange;
            plan.boxes[c] = {cx, cy, radius, zMin, zMax};
        }
        plan.cascades = cascades;
        plan.pcfRadius = shadow ? std::max(shadow->radius, 0.f) : 1.f;
        plan.inverseMapSize = 1.f / static_cast<float>(mapSize);
        plan.blend = std::clamp(config.blend, 0.f, 0.5f);
        plan.intensity = shadow ? std::clamp(shadow->intensity, 0.f, 1.f) : 1.f;
        plan.normalOffset = shadow ? std::max(shadow->normalBias, 0.f) : 0.f;
        ensureMap(cascades, mapSize);
        return plan;
    }

}// namespace threepp::webgpu
