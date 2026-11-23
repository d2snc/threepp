#include "WebGPUFrame.hpp"

#include "threepp/cameras/Camera.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/lights/AmbientLight.hpp"
#include "threepp/lights/DirectionalLight.hpp"
#include "threepp/lights/HemisphereLight.hpp"
#include "threepp/materials/MeshBasicMaterial.hpp"
#include "threepp/materials/MeshPhysicalMaterial.hpp"
#include "threepp/materials/MeshStandardMaterial.hpp"
#include "threepp/materials/SpriteMaterial.hpp"
#include "threepp/math/Matrix3.hpp"
#include "threepp/math/Sphere.hpp"
#include "threepp/objects/Group.hpp"
#include "threepp/objects/DisplacedMesh.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/objects/LOD.hpp"
#include "threepp/objects/Line.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/Points.hpp"
#include "threepp/objects/SkinnedMesh.hpp"
#include "threepp/objects/Sprite.hpp"
#include "threepp/scenes/Scene.hpp"

#include <algorithm>
#include <cmath>
#include <variant>

namespace threepp::webgpu {

    namespace {

        constexpr float kPi = 3.14159265358979f;

        Vec4 vec4(const Color& c, float w = 0.f) {
            return {c.r, c.g, c.b, w};
        }

        wgpu::CompareFunction compareFunction(DepthFunc func) {
            switch (func) {
                case DepthFunc::Never: return wgpu::CompareFunction::Never;
                case DepthFunc::Always: return wgpu::CompareFunction::Always;
                case DepthFunc::Less: return wgpu::CompareFunction::Less;
                case DepthFunc::Equal: return wgpu::CompareFunction::Equal;
                case DepthFunc::GreaterEqual: return wgpu::CompareFunction::GreaterEqual;
                case DepthFunc::Greater: return wgpu::CompareFunction::Greater;
                case DepthFunc::NotEqual: return wgpu::CompareFunction::NotEqual;
                default: return wgpu::CompareFunction::LessEqual;
            }
        }

        wgpu::BlendFactor blendFactor(BlendFactor factor) {
            switch (factor) {
                case BlendFactor::Zero: return wgpu::BlendFactor::Zero;
                case BlendFactor::One: return wgpu::BlendFactor::One;
                case BlendFactor::SrcColor: return wgpu::BlendFactor::Src;
                case BlendFactor::OneMinusSrcColor: return wgpu::BlendFactor::OneMinusSrc;
                case BlendFactor::SrcAlpha: return wgpu::BlendFactor::SrcAlpha;
                case BlendFactor::OneMinusSrcAlpha: return wgpu::BlendFactor::OneMinusSrcAlpha;
                case BlendFactor::DstAlpha: return wgpu::BlendFactor::DstAlpha;
                case BlendFactor::OneMinusDstAlpha: return wgpu::BlendFactor::OneMinusDstAlpha;
                case BlendFactor::DstColor: return wgpu::BlendFactor::Dst;
                case BlendFactor::OneMinusDstColor: return wgpu::BlendFactor::OneMinusDst;
                case BlendFactor::SrcAlphaSaturate: return wgpu::BlendFactor::SrcAlphaSaturated;
            }
            return wgpu::BlendFactor::One;
        }

        wgpu::BlendOperation blendOperation(BlendEquation equation) {
            switch (equation) {
                case BlendEquation::Subtract: return wgpu::BlendOperation::Subtract;
                case BlendEquation::ReverseSubtract: return wgpu::BlendOperation::ReverseSubtract;
                case BlendEquation::Min: return wgpu::BlendOperation::Min;
                case BlendEquation::Max: return wgpu::BlendOperation::Max;
                default: return wgpu::BlendOperation::Add;
            }
        }

        // three.js WebGLState.setBlending with premultipliedAlpha off. As there,
        // Normal blending on an opaque material means no blending at all.
        BlendKey blendKey(const Material& material) {
            BlendKey key;
            if (material.blending == Blending::None) return key;
            if (material.blending == Blending::Normal && !material.transparent) return key;
            key.enabled = true;
            auto both = [&](wgpu::BlendFactor source, wgpu::BlendFactor destination) {
                key.colorSource = key.alphaSource = source;
                key.colorDestination = key.alphaDestination = destination;
            };
            switch (material.blending) {
                case Blending::Additive:
                    both(wgpu::BlendFactor::SrcAlpha, wgpu::BlendFactor::One);
                    break;
                case Blending::Subtractive:
                    both(wgpu::BlendFactor::Zero, wgpu::BlendFactor::OneMinusSrc);
                    break;
                case Blending::Multiply:
                    both(wgpu::BlendFactor::Zero, wgpu::BlendFactor::Src);
                    break;
                case Blending::Custom:
                    key.colorOperation = blendOperation(material.blendEquation);
                    key.colorSource = blendFactor(material.blendSrc);
                    key.colorDestination = blendFactor(material.blendDst);
                    key.alphaOperation = blendOperation(material.blendEquationAlpha.value_or(material.blendEquation));
                    key.alphaSource = blendFactor(material.blendSrcAlpha.value_or(material.blendSrc));
                    key.alphaDestination = blendFactor(material.blendDstAlpha.value_or(material.blendDst));
                    break;
                default:
                    key.colorSource = wgpu::BlendFactor::SrcAlpha;
                    key.colorDestination = wgpu::BlendFactor::OneMinusSrcAlpha;
                    key.alphaSource = wgpu::BlendFactor::One;
                    key.alphaDestination = wgpu::BlendFactor::OneMinusSrcAlpha;
                    break;
            }
            // WebGPU requires One factors with min and max.
            for (auto* op: {&key.colorOperation, &key.alphaOperation}) {
                if (*op == wgpu::BlendOperation::Min || *op == wgpu::BlendOperation::Max) {
                    if (op == &key.colorOperation) key.colorSource = key.colorDestination = wgpu::BlendFactor::One;
                    else key.alphaSource = key.alphaDestination = wgpu::BlendFactor::One;
                }
            }
            return key;
        }

        Mat4 rotationFrom(const Euler& rotation) {
            // three.js uploads envMapRotation / backgroundRotation as the
            // inverse rotation, which is the rotation by the negated angles.
            Euler inverse(-static_cast<float>(rotation.x), -static_cast<float>(rotation.y),
                          -static_cast<float>(rotation.z), rotation.getOrder());
            Matrix4 m;
            m.makeRotationFromEuler(inverse);
            return m.elements;
        }

        // Rows of three.js's uv transform (Texture.matrix), plus the uv set.
        void textureTransform(Texture& texture, Vec4& row0, Vec4& row1) {
            if (texture.matrixAutoUpdate) texture.updateMatrix();
            const auto& e = texture.matrix.elements;
            row0 = {e[0], e[3], e[6], 0.f};
            row1 = {e[1], e[4], e[7], 0.f};
        }

    }// namespace

    void FrameRenderer::create(Context& context, Pipelines& pipelines, Resources& resources, Environment& environment,
                               Shadows& shadows, Oceans& oceans) {
        reset();
        context_ = &context;
        pipelines_ = &pipelines;
        resources_ = &resources;
        environment_ = &environment;
        shadows_ = &shadows;
        oceans_ = &oceans;
        wgpu::BufferDescriptor descriptor{};
        descriptor.label = "threepp frame uniforms";
        descriptor.size = sizeof(FrameUniforms);
        descriptor.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
        frameBuffer_ = context.device.CreateBuffer(&descriptor);
    }

    void FrameRenderer::reset() {
        opaque_.clear();
        water_.clear();
        transparent_.clear();
        screen_.clear();
        casters_.clear();
        for (auto& list: cascadeCasters_) list.clear();
        shadowPlan_ = ShadowPlan{};
        shadowDraws_ = 0;
        shadowLight_ = nullptr;
        materialGroups_.clear();
        spriteGroups_.clear();
        materialOffsets_.clear();
        transforms_.clear();
        cameraId_ = ~0u;
        havePrevious_ = false;
        frameBuffer_ = nullptr;
        frameBindGroup_ = nullptr;
        frameBindingVersion_ = ~0u;
        shadowBindingVersion_ = ~0u;
        drawBindGroup_ = nullptr;
        spriteDrawBindGroup_ = nullptr;
        shadowPassBindGroup_ = nullptr;
        ringGeneration_ = ~0u;
        context_ = nullptr;
        pipelines_ = nullptr;
        resources_ = nullptr;
        environment_ = nullptr;
        shadows_ = nullptr;
        oceans_ = nullptr;
        scene_ = nullptr;
    }

    bool FrameRenderer::backgroundColor(Color& color) const {
        if (!scene_ || !scene_->background.isColor()) return false;
        color.copy(scene_->background.color());
        return true;
    }

    void FrameRenderer::collect(Object3D& scene, Camera& camera, const FrameSettings& settings, std::uint64_t frame) {
        settings_ = settings;
        frame_ = frame;
        opaque_.clear();
        water_.clear();
        transparent_.clear();
        screen_.clear();
        casters_.clear();
        for (auto& list: cascadeCasters_) list.clear();
        shadowPlan_ = ShadowPlan{};
        shadowDraws_ = 0;
        shadowLight_ = nullptr;
        shadowLightSlot_ = 0;
        materialOffsets_.clear();
        uniforms_ = FrameUniforms{};
        directionalCount_ = 0;
        hemisphere_ = false;
        fog_ = false;
        scene_ = dynamic_cast<Scene*>(&scene);

        environment_->update(scene_, frame);

        // three.js projection matrices map depth to [-1, 1]; WebGPU clips to
        // [0, 1]. Folding the remap into the matrices keeps every shader GL-like.
        Matrix4 remap;
        remap.set(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0.5f, 0.5f, 0, 0, 0, 1);
        Matrix4 projection;
        projection.multiplyMatrices(remap, camera.projectionMatrix);
        // The temporal resolve's sub-pixel jitter: a clip-space translation,
        // so it shifts perspective and orthographic images alike.
        Matrix4 jitter;
        jitter.set(1, 0, 0, settings.jitter[0], 0, 1, 0, settings.jitter[1], 0, 0, 1, 0, 0, 0, 0, 1);
        Matrix4 jitteredProjection;
        jitteredProjection.multiplyMatrices(jitter, projection);
        Matrix4 viewProjection;
        viewProjection.multiplyMatrices(jitteredProjection, camera.matrixWorldInverse);
        Matrix4 motionViewProjection;
        motionViewProjection.multiplyMatrices(projection, camera.matrixWorldInverse);
        inverseViewProjection_.copy(viewProjection).invert();
        viewMatrix_ = camera.matrixWorldInverse;
        uniforms_.viewProjection = viewProjection.elements;
        uniforms_.view = viewMatrix_.elements;
        uniforms_.projection = jitteredProjection.elements;
        uniforms_.inverseViewProjection = inverseViewProjection_.elements;
        uniforms_.motionViewProjection = motionViewProjection.elements;
        uniforms_.cameraMatrix = camera.matrixWorld->elements;
        Vector3 cameraPosition;
        cameraPosition.setFromMatrixPosition(*camera.matrixWorld);
        const bool perspective = camera.projectionMatrix.elements[11] == -1.f;
        uniforms_.cameraPosition = {cameraPosition.x, cameraPosition.y, cameraPosition.z, perspective ? 0.f : 1.f};
        uniforms_.viewport = {static_cast<float>(settings.internalWidth), static_cast<float>(settings.internalHeight),
                              1.f / static_cast<float>(settings.internalWidth),
                              1.f / static_cast<float>(settings.internalHeight)};
        Matrix4 glViewProjection;
        glViewProjection.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
        frustum_.setFromProjectionMatrix(glViewProjection);

        // The previous render()'s camera, for motion vectors; a different
        // camera object starts over with no motion.
        const auto& e = camera.matrixWorld->elements;
        Vector3 forward(-e[8], -e[9], -e[10]);
        forward.normalize();
        cameraChanged_ = !havePrevious_ || camera.id != cameraId_;
        if (cameraChanged_) {
            previousViewProjection_ = motionViewProjection;
            previousProjection_ = projection;
            previousPerspective_ = perspective;
            cameraMoved_ = cameraTurned_ = 0.f;
        } else {
            previousViewProjection_ = lastViewProjection_;
            previousProjection_ = lastProjection_;
            previousPerspective_ = lastPerspective_;
            cameraMoved_ = cameraPosition.distanceTo(lastCameraPosition_);
            cameraTurned_ = std::acos(std::clamp(forward.dot(lastCameraForward_), -1.f, 1.f));
        }
        uniforms_.previousViewProjection = previousViewProjection_.elements;
        cameraId_ = camera.id;
        havePrevious_ = true;
        lastViewProjection_ = motionViewProjection;
        lastProjection_ = projection;
        lastPerspective_ = perspective;
        lastCameraPosition_ = cameraPosition;
        lastCameraForward_ = forward;

        if (scene_ && scene_->fog) {
            fog_ = true;
            std::visit([&](const auto& fog) {
                using T = std::decay_t<decltype(fog)>;
                if constexpr (std::is_same_v<T, Fog>) {
                    uniforms_.fogColor = vec4(fog.color, 1.f);
                    uniforms_.fogParams = {fog.nearPlane, fog.farPlane, 0.f, 0.f};
                } else {
                    uniforms_.fogColor = vec4(fog.color, 2.f);
                    uniforms_.fogParams = {0.f, 0.f, fog.density, 0.f};
                }
            }, *scene_->fog);
        }

        project(scene, camera, 0);

        uniforms_.ambient[3] = static_cast<float>(directionalCount_);
        uniforms_.hemiSky[3] = hemisphere_ ? 1.f : 0.f;
        uniforms_.env = {environment_->hasEnvironment() ? 1.f : 0.f, environment_->radianceMaxLod(),
                         scene_ ? scene_->environmentIntensity : 1.f, 0.f};
        uniforms_.background = {environment_->hasSky() ? 1.f : 0.f, scene_ ? scene_->backgroundBlurriness : 0.f,
                                scene_ ? scene_->backgroundIntensity : 1.f, environment_->skyMaxLod()};
        if (scene_) {
            uniforms_.envRotation = rotationFrom(scene_->environmentRotation);
            uniforms_.backgroundRotation = rotationFrom(scene_->backgroundRotation);
        }
    }

    void FrameRenderer::project(Object3D& object, Camera& camera, int groupOrder) {
        if (!object.visible) return;
        if (object.layers.test(camera.layers)) {
            if (object.is<Group>()) {
                groupOrder = object.renderOrder;
            } else if (auto* lod = object.as<LOD>()) {
                if (lod->autoUpdate) lod->update(camera);
            } else if (auto* light = object.as<Light>()) {
                collectLight(*light);
            } else if (auto* sprite = object.as<Sprite>()) {
                collectSprite(*sprite, groupOrder);
            } else if (auto* mesh = object.as<Mesh>()) {
                collectMesh(*mesh, groupOrder);
            } else if (object.is<Line>() || object.is<Points>()) {
                warnOnce(object.type() + " objects are not drawn by the WebGPU backend yet");
            }
        }
        for (auto* child: object.children) project(*child, camera, groupOrder);
    }

    void FrameRenderer::collectLight(Light& light) {
        const float scale = settings_.legacyLights ? kPi : 1.f;
        if (auto* directional = light.as<DirectionalLight>()) {
            if (directionalCount_ >= uniforms_.directional.size()) {
                warnOnce("more than 4 directional lights; the WebGPU backend uses the first 4");
                return;
            }
            Vector3 position, target;
            position.setFromMatrixPosition(*light.matrixWorld);
            target.setFromMatrixPosition(*directional->target().matrixWorld);
            Vector3 direction = position.sub(target);
            if (direction.lengthSq() < 1e-12f) direction.set(0, 1, 0);
            direction.normalize();
            auto& slot = uniforms_.directional[directionalCount_++];
            slot.direction = {direction.x, direction.y, direction.z, 0.f};
            slot.color = {light.color.r * light.intensity * scale, light.color.g * light.intensity * scale,
                          light.color.b * light.intensity * scale, 0.f};
            if (settings_.shadows && !shadowLight_ && light.castShadow && directional->shadow) {
                shadowLight_ = directional;
                shadowLightSlot_ = directionalCount_ - 1u;
            }
        } else if (light.is<AmbientLight>()) {
            uniforms_.ambient[0] += light.color.r * light.intensity;
            uniforms_.ambient[1] += light.color.g * light.intensity;
            uniforms_.ambient[2] += light.color.b * light.intensity;
        } else if (auto* hemisphere = light.as<HemisphereLight>()) {
            if (hemisphere_) {
                warnOnce("more than one hemisphere light; the WebGPU backend uses the first");
                return;
            }
            hemisphere_ = true;
            Vector3 direction;
            direction.setFromMatrixPosition(*light.matrixWorld);
            if (direction.lengthSq() < 1e-12f) direction.set(0, 1, 0);
            direction.normalize();
            uniforms_.hemiSky = vec4(Color(light.color).multiplyScalar(light.intensity));
            uniforms_.hemiGround = vec4(Color(hemisphere->groundColor).multiplyScalar(light.intensity));
            uniforms_.hemiDirection = {direction.x, direction.y, direction.z, 0.f};
        } else {
            warnOnce(light.type() + " is not supported by the WebGPU backend yet and does not light the scene");
        }
    }

    void FrameRenderer::touchMaterial(const Material* material) {
        if (!material) return;
        if (auto* m = dynamic_cast<const MaterialWithMap*>(material)) resources_->touchTexture(m->map.get(), frame_);
        if (auto* m = dynamic_cast<const MaterialWithNormalMap*>(material)) resources_->touchTexture(m->normalMap.get(), frame_);
        if (auto* m = dynamic_cast<const MaterialWithRoughness*>(material)) resources_->touchTexture(m->roughnessMap.get(), frame_);
        if (auto* m = dynamic_cast<const MaterialWithMetalness*>(material)) resources_->touchTexture(m->metalnessMap.get(), frame_);
        if (auto* m = dynamic_cast<const MaterialWithEmissive*>(material)) resources_->touchTexture(m->emissiveMap.get(), frame_);
        if (auto* m = dynamic_cast<const MaterialWithAoMap*>(material)) resources_->touchTexture(m->aoMap.get(), frame_);
    }

    void FrameRenderer::collectMesh(Mesh& mesh, int groupOrder) {
        if (mesh.is<SkinnedMesh>()) {
            warnOnce("skinned meshes are not drawn by the WebGPU backend yet");
            return;
        }
        auto geometry = mesh.geometry();
        if (!geometry) return;
        const auto& materials = mesh.materials();
        resources_->touchGeometry(geometry->id, frame_);
        auto* instanced = mesh.as<InstancedMesh>();
        if (instanced && instanced->count() == 0) return;
        const auto* position = geometry->getAttribute("position");
        if (!position) return;
        if (!geometry->boundingSphere) geometry->computeBoundingSphere();

        const auto* index = geometry->getIndex();
        const int total = index ? index->count() : position->count();
        auto makeItem = [&](Material* material, int start, int count, DrawItem& item) {
            if (!material || !material->visible) return false;
            const int drawStart = std::max(start, geometry->drawRange.start);
            const int drawEnd = std::min({total, start + count, geometry->drawRange.start + geometry->drawRange.count});
            if (drawEnd <= drawStart) return false;
            item.object = &mesh;
            item.mesh = &mesh;
            item.geometry = geometry.get();
            item.material = material;
            item.groupOrder = groupOrder;
            item.renderOrder = mesh.renderOrder;
            item.start = static_cast<std::uint32_t>(drawStart);
            item.count = static_cast<std::uint32_t>(drawEnd - drawStart);
            item.instances = instanced ? static_cast<std::uint32_t>(instanced->count()) : 1u;
            return true;
        };
        auto forEachGroup = [&](auto&& visit) {
            if (materials.size() > 1 && !geometry->groups.empty()) {
                for (const auto& group: geometry->groups) {
                    if (group.materialIndex < materials.size()) {
                        visit(materials[group.materialIndex].get(), group.start, group.count);
                    }
                }
            } else if (!materials.empty()) {
                visit(materials.front().get(), 0, total);
            }
        };

        // Shadow casters whether or not the camera sees them: a mesh behind
        // the camera can still shadow what it sees. Each cascade culls them
        // against its own box later.
        if (settings_.shadows && mesh.castShadow) {
            Vector3 center;
            float radius = -1.f;
            if (!instanced && mesh.frustumCulled && geometry->boundingSphere) {
                Sphere sphere = *geometry->boundingSphere;
                sphere.applyMatrix4(*mesh.matrixWorld);
                center = sphere.center;
                radius = sphere.radius;
            }
            forEachGroup([&](Material* material, int start, int count) {
                DrawItem item;
                if (!makeItem(material, start, count, item)) return;
                item.center = center;
                item.radius = radius;
                casters_.push_back(item);
            });
        }

        if (mesh.frustumCulled && !frustum_.intersectsObject(mesh)) {
            for (const auto& material: materials) touchMaterial(material.get());
            return;
        }
        Vector3 center = geometry->boundingSphere ? geometry->boundingSphere->center : Vector3();
        center.applyMatrix4(*mesh.matrixWorld).applyMatrix4(viewMatrix_);
        const float z = -center.z;
        forEachGroup([&](Material* material, int start, int count) {
            DrawItem item;
            if (!makeItem(material, start, count, item)) return;
            item.z = z;
            if (auto* physical = dynamic_cast<MeshPhysicalMaterial*>(material); physical && physical->transmission > 0.f) {
                item.physicalTransmission = true;
                water_.push_back(item);
            } else {
                (material->transparent ? transparent_ : opaque_).push_back(item);
            }
        });
    }

    void FrameRenderer::collectSprite(Sprite& sprite, int groupOrder) {
        auto material = sprite.material();
        if (!material || !material->visible) return;
        DrawItem item;
        item.object = &sprite;
        item.sprite = &sprite;
        item.material = material.get();
        item.groupOrder = groupOrder;
        item.renderOrder = sprite.renderOrder;
        if (sprite.screenSpace) {
            screen_.push_back(item);
            return;
        }
        if (sprite.frustumCulled && !frustum_.intersectsSprite(sprite)) {
            touchMaterial(material.get());
            return;
        }
        Vector3 position;
        position.setFromMatrixPosition(*sprite.matrixWorld).applyMatrix4(viewMatrix_);
        item.z = -position.z;
        (material->transparent ? transparent_ : opaque_).push_back(item);
    }

    wgpu::BindGroup FrameRenderer::materialTextures(Material& material, MaterialUniforms& uniforms,
                                                    const BufferGeometry& geometry) {
        using namespace material_bits;
        std::array<Texture*, 6> maps{};
        if (auto* m = dynamic_cast<MaterialWithMap*>(&material)) maps[0] = m->map.get();
        if (uniforms.flags[0] != kBasic) {
            if (auto* m = dynamic_cast<MaterialWithNormalMap*>(&material)) maps[1] = m->normalMap.get();
            if (auto* m = dynamic_cast<MaterialWithRoughness*>(&material)) maps[2] = m->roughnessMap.get();
            if (auto* m = dynamic_cast<MaterialWithMetalness*>(&material)) maps[3] = m->metalnessMap.get();
            if (auto* m = dynamic_cast<MaterialWithEmissive*>(&material)) maps[4] = m->emissiveMap.get();
        }
        if (auto* m = dynamic_cast<MaterialWithAoMap*>(&material)) maps[5] = m->aoMap.get();
        constexpr std::array<std::uint32_t, 6> bits{kMapColor, kMapNormal, kMapRoughness, kMapMetalness, kMapEmissive, kMapAo};

        const bool hasUv2 = geometry.hasAttribute("uv2");
        std::array<const void*, 12> key{};
        std::array<wgpu::TextureView, 6> views;
        std::array<wgpu::Sampler, 6> samplers;
        for (std::size_t i = 0; i < maps.size(); ++i) {
            views[i] = resources_->whiteView;
            samplers[i] = resources_->defaultSampler;
            uniforms.transforms[i * 2] = {1, 0, 0, 0};
            uniforms.transforms[i * 2 + 1] = {0, 1, 0, 0};
            if (!maps[i]) continue;
            auto* entry = resources_->texture(*maps[i], frame_);
            if (!entry) continue;
            views[i] = entry->view;
            samplers[i] = entry->sampler;
            uniforms.flags[1] |= bits[i];
            textureTransform(*maps[i], uniforms.transforms[i * 2], uniforms.transforms[i * 2 + 1]);
            // Texture::channel picks the uv set; an aoMap on channel 0 of a
            // geometry with uv2 reads uv2, as the GL backend has always done.
            const bool second = (maps[i]->channel == 1 || (i == 5 && maps[i]->channel == 0)) && hasUv2;
            if (second) uniforms.flags[3] |= 1u << i;
        }
        for (std::size_t i = 0; i < 6; ++i) {
            key[i] = views[i].Get();
            key[6 + i] = samplers[i].Get();
        }
        auto& cached = materialGroups_[key];
        cached.lastUsed = frame_;
        if (!cached.group) {
            std::array<wgpu::BindGroupEntry, 12> entries{};
            for (std::uint32_t i = 0; i < 6; ++i) {
                entries[i].binding = i;
                entries[i].textureView = views[i];
                entries[6 + i].binding = 6 + i;
                entries[6 + i].sampler = samplers[i];
            }
            wgpu::BindGroupDescriptor descriptor{};
            descriptor.label = "threepp material textures";
            descriptor.layout = pipelines_->materialLayout;
            descriptor.entryCount = entries.size();
            descriptor.entries = entries.data();
            cached.group = context_->device.CreateBindGroup(&descriptor);
        }
        return cached.group;
    }

    bool FrameRenderer::prepareGeometry(DrawItem& item) {
        item.buffers = resources_->geometry(*item.geometry, frame_);
        if (!item.buffers) return false;
        const auto available = item.buffers->indexCount ? item.buffers->indexCount : item.buffers->vertexCount;
        if (item.start >= available) return false;
        item.count = std::min(item.count, available - item.start);
        if (auto* instanced = item.mesh->as<InstancedMesh>()) {
            item.instanceBuffers = resources_->instances(*instanced, frame_);
            if (!item.instanceBuffers) return false;
            item.instances = std::min(item.instances, item.instanceBuffers->capacity);
        }
        return true;
    }

    void FrameRenderer::prepareMaterial(DrawItem& item) {
        using namespace material_bits;
        auto& material = *item.material;
        // One material block per material and attribute set per render() call;
        // the attribute set matters because vertex colours, tangents and uv2
        // switch shading paths.
        const auto attributeKey = std::make_pair(static_cast<const Material*>(&material), item.buffers->attributes);
        if (auto it = materialOffsets_.find(attributeKey); it != materialOffsets_.end()) {
            item.materialOffset = it->second;
            MaterialUniforms unused{};
            unused.flags[0] = dynamic_cast<MeshBasicMaterial*>(&material) ? kBasic :
                                      dynamic_cast<MeshPhysicalMaterial*>(&material) ? kPhysical : kStandard;
            item.textures = materialTextures(material, unused, *item.geometry);
            return;
        }
        MaterialUniforms uniforms{};
        const bool basic = dynamic_cast<MeshBasicMaterial*>(&material) != nullptr;
        const auto* physical = dynamic_cast<MeshPhysicalMaterial*>(&material);
        const bool standard = dynamic_cast<MeshStandardMaterial*>(&material) != nullptr;
        if (!basic && !standard) {
            warnOnce(material.type() + " is drawn as MeshStandardMaterial by the WebGPU backend");
        }
        uniforms.flags[0] = basic ? kBasic : physical ? kPhysical : kStandard;
        if (auto* colored = dynamic_cast<MaterialWithColor*>(&material)) {
            uniforms.color = vec4(colored->color, material.opacity);
        } else {
            uniforms.color = {1, 1, 1, material.opacity};
        }
        if (auto* emissive = dynamic_cast<MaterialWithEmissive*>(&material); emissive && !basic) {
            uniforms.emissive = vec4(Color(emissive->emissive).multiplyScalar(emissive->emissiveIntensity));
        }
        const auto* rough = dynamic_cast<MaterialWithRoughness*>(&material);
        const auto* metal = dynamic_cast<MaterialWithMetalness*>(&material);
        const auto* ao = dynamic_cast<MaterialWithAoMap*>(&material);
        uniforms.pbr = {rough ? rough->roughness : 1.f, metal ? metal->metalness : 0.f, material.alphaTest,
                        ao ? ao->aoMapIntensity : 1.f};
        Vector2 normalScale(1, 1);
        if (auto* normal = dynamic_cast<MaterialWithNormalMap*>(&material)) {
            normalScale = normal->normalScale;
            if (normal->normalMapType != NormalMapType::TangentSpace && normal->normalMap) {
                warnOnce("object-space normal maps are not supported by the WebGPU backend");
            }
        }
        float envIntensity = 1.f;
        if (auto* env = dynamic_cast<MaterialWithEnvMap*>(&material)) {
            envIntensity = env->envMapIntensity;
            if (env->envMap && (!scene_ || env->envMap != scene_->environment)) {
                warnOnce("material.envMap is not supported by the WebGPU backend; scene.environment is used");
            }
        }
        uniforms.extra = {normalScale.x, normalScale.y, envIntensity, 0.04f};
        if (physical) {
            const float r0 = (physical->ior - 1.f) / (physical->ior + 1.f);
            uniforms.extra[3] = r0 * r0;
            uniforms.physical = {physical->ior, physical->transmission, physical->thickness,
                                 physical->attenuationDistance};
            uniforms.attenuation = {physical->attenuationColor.r, physical->attenuationColor.g,
                                    physical->attenuationColor.b, physical->scatterDistance};
            uniforms.scatter = vec4(physical->scatterColor);
        }
        std::uint32_t switches = 0;
        if (material.vertexColors && (item.buffers->attributes & HasColor)) switches |= kVertexColors;
        if (material.fog && fog_) switches |= kFog;
        if (material.transparent) switches |= kTransparent;
        if (auto* flat = dynamic_cast<MaterialWithFlatShading*>(&material); flat && flat->flatShading) switches |= kFlat;
        if (item.buffers->attributes & HasTangent) switches |= kTangents;
        if (settings_.legacyLights) switches |= kLegacyLights;
        uniforms.flags[2] = switches;
        item.textures = materialTextures(material, uniforms, *item.geometry);
        item.materialOffset = resources_->pushUniform(&uniforms, sizeof(uniforms));
        materialOffsets_.emplace(attributeKey, item.materialOffset);
    }

    const Matrix4& FrameRenderer::previousWorld(const Object3D& object) {
        // Rolled once per render(): an object drawn twice (geometry groups, a
        // shadow caster) sees the same previous matrix both times. One that
        // was not drawn in the render() before has no motion.
        auto [it, inserted] = transforms_.try_emplace(object.id);
        auto& transform = it->second;
        if (inserted || transform.frame != frame_) {
            if (!inserted && transform.frame + 1u == frame_) {
                transform.previous = transform.current;
            } else {
                transform.previous = *object.matrixWorld;
            }
            transform.current = *object.matrixWorld;
            transform.frame = frame_;
        }
        return transform.previous;
    }

    void FrameRenderer::prepareObject(DrawItem& item) {
        auto& mesh = *item.mesh;
        ObjectUniforms object{};
        object.model = mesh.matrixWorld->elements;
        Matrix3 normal;
        normal.getNormalMatrix(*mesh.matrixWorld);
        const auto& n = normal.elements;
        object.normalMatrix = {n[0], n[1], n[2], 0, n[3], n[4], n[5], 0, n[6], n[7], n[8], 0, 0, 0, 0, 1};
        object.previousModel = previousWorld(mesh).elements;
        object.params = {mesh.receiveShadow ? 1.f : 0.f, 0.f, 0.f, 0.f};
        item.objectOffset = resources_->pushUniform(&object, sizeof(object));
    }

    void FrameRenderer::prepareMesh(DrawItem& item) {
        if (auto* ocean = dynamic_cast<DisplacedMesh*>(item.mesh)) oceans_->ensureGeometry(*ocean);
        if (!prepareGeometry(item)) return;
        if (auto* ocean = dynamic_cast<DisplacedMesh*>(item.mesh)) oceans_->prepare(*ocean, *item.buffers);
        auto& mesh = *item.mesh;
        auto& material = *item.material;

        MeshPipelineKey key;
        key.attributes = item.buffers->attributes;
        if (item.instanceBuffers) {
            key.attributes |= HasInstances;
            if (item.instanceBuffers->colors) key.attributes |= HasInstanceColor;
        }
        key.frontFace = mesh.matrixWorld->determinant() < 0 ? wgpu::FrontFace::CW : wgpu::FrontFace::CCW;
        key.cull = material.side == Side::Front ? wgpu::CullMode::Back :
                   material.side == Side::Back  ? wgpu::CullMode::Front :
                                                  wgpu::CullMode::None;
        key.depthWrite = material.depthWrite;
        key.depthCompare = material.depthTest ? compareFunction(material.depthFunc) : wgpu::CompareFunction::Always;
        key.colorWrite = material.colorWrite;
        key.blend = blendKey(material);
        key.writeMotion = !key.blend.enabled && material.depthWrite;
        item.pipeline = item.physicalTransmission ? pipelines_->water(key) : pipelines_->mesh(key);
        item.pipelineKey = key.packed();

        prepareMaterial(item);
        prepareObject(item);
        item.ready = true;
    }

    void FrameRenderer::prepareCaster(DrawItem& item) {
        if (!prepareGeometry(item)) return;
        auto& mesh = *item.mesh;
        auto& material = *item.material;
        ShadowPipelineKey key;
        key.attributes = item.buffers->attributes;
        if (item.instanceBuffers) {
            key.attributes |= HasInstances;
            if (item.instanceBuffers->colors) key.attributes |= HasInstanceColor;
        }
        key.frontFace = mesh.matrixWorld->determinant() < 0 ? wgpu::FrontFace::CW : wgpu::FrontFace::CCW;
        // three.js WebGLShadowMap: a front-sided material casts from its back
        // faces, which keeps lit faces from shadowing themselves.
        key.cull = material.side == Side::Front ? wgpu::CullMode::Front :
                   material.side == Side::Back  ? wgpu::CullMode::Back :
                                                  wgpu::CullMode::None;
        key.alphaTest = material.alphaTest > 0.f;
        item.pipeline = pipelines_->shadow(key);
        item.pipelineKey = key.packed();
        prepareMaterial(item);
        prepareObject(item);
        item.ready = true;
    }

    wgpu::BindGroup FrameRenderer::spriteTexture(Material& material, bool& hasMap, std::array<Vec4, 2>& transform) {
        wgpu::TextureView view = resources_->whiteView;
        wgpu::Sampler sampler = resources_->defaultSampler;
        transform = {Vec4{1, 0, 0, 0}, Vec4{0, 1, 0, 0}};
        hasMap = false;
        if (auto* mapped = dynamic_cast<MaterialWithMap*>(&material); mapped && mapped->map) {
            if (auto* entry = resources_->texture(*mapped->map, frame_)) {
                view = entry->view;
                sampler = entry->sampler;
                hasMap = true;
                textureTransform(*mapped->map, transform[0], transform[1]);
            }
        }
        const std::array<const void*, 2> key{view.Get(), sampler.Get()};
        auto& cached = spriteGroups_[key];
        cached.lastUsed = frame_;
        if (!cached.group) {
            std::array<wgpu::BindGroupEntry, 2> entries{};
            entries[0].binding = 0;
            entries[0].textureView = view;
            entries[1].binding = 1;
            entries[1].sampler = sampler;
            wgpu::BindGroupDescriptor descriptor{};
            descriptor.label = "threepp sprite texture";
            descriptor.layout = pipelines_->spriteTextureLayout;
            descriptor.entryCount = entries.size();
            descriptor.entries = entries.data();
            cached.group = context_->device.CreateBindGroup(&descriptor);
        }
        return cached.group;
    }

    void FrameRenderer::prepareSprite(DrawItem& item, bool screen) {
        auto& sprite = *item.sprite;
        auto& material = *item.material;
        SpriteUniforms uniforms{};
        if (auto* colored = dynamic_cast<MaterialWithColor*>(&material)) {
            uniforms.color = vec4(colored->color, material.opacity);
        } else {
            uniforms.color = {1, 1, 1, material.opacity};
        }
        float rotation = 0.f;
        if (auto* rotated = dynamic_cast<MaterialWithRotation*>(&material)) rotation = rotated->rotation;
        bool attenuate = true;
        if (auto* sized = dynamic_cast<MaterialWithSize*>(&material)) attenuate = sized->sizeAttenuation;
        bool hasMap = false;
        item.textures = spriteTexture(material, hasMap, uniforms.transform);
        uniforms.params = {material.alphaTest, hasMap ? 1.f : 0.f, (material.fog && fog_ && !screen) ? 1.f : 0.f,
                           screen ? 1.f : 0.f};
        if (screen) {
            // GLRenderer::renderScreenSpaceSprites: pixel = anchor * viewport +
            // position.xy, counted from the bottom-left corner.
            const auto width = static_cast<float>(settings_.outputWidth);
            const auto height = static_cast<float>(settings_.outputHeight);
            uniforms.center = {sprite.screenAnchor.x * width + sprite.position.x,
                               sprite.screenAnchor.y * height + sprite.position.y, 0.f, 0.f};
            uniforms.scaleRotation = {sprite.scale.x, sprite.scale.y, rotation, 1.f};
            uniforms.pivot = {sprite.center.x, sprite.center.y, width, height};
            uniforms.output = {static_cast<float>(settings_.toneMapping), settings_.srgbOutput ? 1.f : 0.f,
                               material.toneMapped ? 1.f : 0.f, settings_.exposure};
        } else {
            Vector3 center;
            center.setFromMatrixPosition(*sprite.matrixWorld).applyMatrix4(viewMatrix_);
            const auto& e = sprite.matrixWorld->elements;
            const float scaleX = std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
            const float scaleY = std::sqrt(e[4] * e[4] + e[5] * e[5] + e[6] * e[6]);
            uniforms.center = {center.x, center.y, center.z, 0.f};
            uniforms.scaleRotation = {scaleX, scaleY, rotation, attenuate ? 1.f : 0.f};
            uniforms.pivot = {sprite.center.x, sprite.center.y, 0.f, 0.f};
        }
        item.objectOffset = resources_->pushUniform(&uniforms, sizeof(uniforms));

        SpritePipelineKey key;
        key.format = screen ? settings_.outputFormat : kSceneColorFormat;
        key.depth = !screen;
        key.depthWrite = !screen && material.depthWrite;
        key.depthCompare = material.depthTest ? compareFunction(material.depthFunc) : wgpu::CompareFunction::Always;
        key.blend = blendKey(material);
        item.pipeline = pipelines_->sprite(key);
        item.pipelineKey = key.packed();
        item.ready = true;
    }

    void FrameRenderer::setShadows(const ShadowPlan& plan) {
        shadowPlan_ = plan;
        if (plan.cascades == 0 || !shadowLight_) {
            shadowPlan_.cascades = 0;
            return;
        }
        for (std::uint32_t c = 0; c < plan.cascades; ++c) uniforms_.shadowMatrices[c] = plan.receiver[c];
        uniforms_.shadowSplits = plan.splits;
        uniforms_.shadowTexels = plan.texels;
        uniforms_.shadowBiases = plan.biases;
        uniforms_.shadow = {static_cast<float>(shadowLightSlot_ + 1u), static_cast<float>(plan.cascades), plan.pcfRadius,
                            plan.inverseMapSize};
        uniforms_.shadowExtra = {plan.blend, plan.intensity, plan.normalOffset, 0.f};
    }

    void FrameRenderer::prepare(std::uint64_t frame) {
        frame_ = frame;
        oceans_->beginFrame(frame);
        resources_->beginUniforms();
        for (auto& item: opaque_) item.sprite ? prepareSprite(item, false) : prepareMesh(item);
        for (auto& item: water_) prepareMesh(item);
        for (auto& item: transparent_) item.sprite ? prepareSprite(item, false) : prepareMesh(item);
        for (auto& item: screen_) prepareSprite(item, true);
        if (shadowPlan_.cascades > 0) {
            for (std::uint32_t index = 0; index < casters_.size(); ++index) {
                auto& item = casters_[index];
                bool any = false;
                for (std::uint32_t c = 0; c < shadowPlan_.cascades; ++c) {
                    if (shadowPlan_.overlaps(c, item.center, item.radius)) {
                        cascadeCasters_[c].push_back(index);
                        any = true;
                    }
                }
                if (any) prepareCaster(item);
            }
            for (std::uint32_t c = 0; c < shadowPlan_.cascades; ++c) {
                ShadowPassUniforms pass{};
                pass.viewProjection = shadowPlan_.viewProjection[c].elements;
                shadowPassOffsets_[c] = resources_->pushUniform(&pass, sizeof(pass));
            }
        }
        resources_->flushUniforms();

        context_->queue.WriteBuffer(frameBuffer_, 0, &uniforms_, sizeof(uniforms_));
        if (!frameBindGroup_ || frameBindingVersion_ != environment_->bindingVersion() ||
            shadowBindingVersion_ != shadows_->bindingVersion()) {
            std::array<wgpu::BindGroupEntry, 7> entries{};
            entries[0].binding = 0;
            entries[0].buffer = frameBuffer_;
            entries[0].size = sizeof(FrameUniforms);
            entries[1].binding = 1;
            entries[1].textureView = environment_->radianceView();
            entries[2].binding = 2;
            entries[2].sampler = environment_->sampler();
            entries[3].binding = 3;
            entries[3].textureView = environment_->brdfView();
            entries[4].binding = 4;
            entries[4].buffer = environment_->shBuffer();
            entries[4].size = 9 * 16;
            entries[5].binding = 5;
            entries[5].textureView = shadows_->sampledView();
            entries[6].binding = 6;
            entries[6].sampler = shadows_->sampler();
            wgpu::BindGroupDescriptor descriptor{};
            descriptor.label = "threepp frame bind group";
            descriptor.layout = pipelines_->frameLayout;
            descriptor.entryCount = entries.size();
            descriptor.entries = entries.data();
            frameBindGroup_ = context_->device.CreateBindGroup(&descriptor);
            frameBindingVersion_ = environment_->bindingVersion();
            shadowBindingVersion_ = shadows_->bindingVersion();
        }
        if (resources_->uniformBuffer() && ringGeneration_ != resources_->uniformGeneration()) {
            std::array<wgpu::BindGroupEntry, 2> entries{};
            entries[0].binding = 0;
            entries[0].buffer = resources_->uniformBuffer();
            entries[0].size = sizeof(ObjectUniforms);
            entries[1].binding = 1;
            entries[1].buffer = resources_->uniformBuffer();
            entries[1].size = sizeof(MaterialUniforms);
            wgpu::BindGroupDescriptor descriptor{};
            descriptor.label = "threepp draw bind group";
            descriptor.layout = pipelines_->drawLayout;
            descriptor.entryCount = entries.size();
            descriptor.entries = entries.data();
            drawBindGroup_ = context_->device.CreateBindGroup(&descriptor);

            wgpu::BindGroupEntry spriteEntry{};
            spriteEntry.binding = 0;
            spriteEntry.buffer = resources_->uniformBuffer();
            spriteEntry.size = sizeof(SpriteUniforms);
            wgpu::BindGroupDescriptor spriteDescriptor{};
            spriteDescriptor.label = "threepp sprite draw bind group";
            spriteDescriptor.layout = pipelines_->spriteDrawLayout;
            spriteDescriptor.entryCount = 1;
            spriteDescriptor.entries = &spriteEntry;
            spriteDrawBindGroup_ = context_->device.CreateBindGroup(&spriteDescriptor);

            wgpu::BindGroupEntry shadowEntry{};
            shadowEntry.binding = 7;
            shadowEntry.buffer = resources_->uniformBuffer();
            shadowEntry.size = sizeof(ShadowPassUniforms);
            wgpu::BindGroupDescriptor shadowDescriptor{};
            shadowDescriptor.label = "threepp shadow pass bind group";
            shadowDescriptor.layout = pipelines_->shadowPassLayout;
            shadowDescriptor.entryCount = 1;
            shadowDescriptor.entries = &shadowEntry;
            shadowPassBindGroup_ = context_->device.CreateBindGroup(&shadowDescriptor);
            ringGeneration_ = resources_->uniformGeneration();
        }

        if (settings_.sortObjects) {
            // three.js painterSortStable / reversePainterSortStable, with the
            // pipeline standing in for the program id.
            std::stable_sort(opaque_.begin(), opaque_.end(), [](const DrawItem& a, const DrawItem& b) {
                if (a.groupOrder != b.groupOrder) return a.groupOrder < b.groupOrder;
                if (a.renderOrder != b.renderOrder) return a.renderOrder < b.renderOrder;
                if (a.pipelineKey != b.pipelineKey) return a.pipelineKey < b.pipelineKey;
                if (a.material != b.material) return a.material->id < b.material->id;
                return a.z < b.z;
            });
            std::stable_sort(water_.begin(), water_.end(), [](const DrawItem& a, const DrawItem& b) {
                if (a.groupOrder != b.groupOrder) return a.groupOrder < b.groupOrder;
                if (a.renderOrder != b.renderOrder) return a.renderOrder < b.renderOrder;
                return a.z > b.z;
            });
            std::stable_sort(transparent_.begin(), transparent_.end(), [](const DrawItem& a, const DrawItem& b) {
                if (a.groupOrder != b.groupOrder) return a.groupOrder < b.groupOrder;
                if (a.renderOrder != b.renderOrder) return a.renderOrder < b.renderOrder;
                return a.z > b.z;
            });
        }
    }

    void FrameRenderer::encodeOceanCompute(wgpu::CommandEncoder& encoder, float elapsedSeconds) {
        oceans_->encode(encoder, elapsedSeconds);
    }

    void FrameRenderer::bindGeometry(wgpu::RenderPassEncoder& pass, const DrawItem& item) {
        const auto& buffers = *item.buffers;
        for (std::uint32_t slot = 0; slot < SlotInstance; ++slot) {
            if (buffers.buffers[slot]) {
                pass.SetVertexBuffer(slot, buffers.buffers[slot]);
            } else {
                pass.SetVertexBuffer(slot, resources_->defaults,
                                     slot == SlotColor ? Resources::kOnesOffset : Resources::kZerosOffset);
            }
        }
        if (item.instanceBuffers) {
            pass.SetVertexBuffer(SlotInstance, item.instanceBuffers->matrices);
        } else {
            pass.SetVertexBuffer(SlotInstance, resources_->defaults, 0);
        }
        if (item.instanceBuffers && item.instanceBuffers->colors) {
            pass.SetVertexBuffer(SlotInstanceColor, item.instanceBuffers->colors);
        } else {
            pass.SetVertexBuffer(SlotInstanceColor, resources_->defaults, Resources::kOnesOffset);
        }
        if (buffers.indexCount) {
            pass.SetIndexBuffer(buffers.buffers[GeometryBuffers::kIndexSlot], wgpu::IndexFormat::Uint32);
            pass.DrawIndexed(item.count, item.instances, item.start, 0, 0);
        } else {
            pass.Draw(item.count, item.instances, item.start, 0);
        }
    }

    void FrameRenderer::drawItem(wgpu::RenderPassEncoder& pass, const DrawItem& item,
                                 const wgpu::RenderPipeline*& boundPipeline) {
        if (!item.ready) return;
        if (!boundPipeline || boundPipeline->Get() != item.pipeline.Get()) {
            pass.SetPipeline(item.pipeline);
            boundPipeline = &item.pipeline;
        }
        pass.SetBindGroup(1, item.textures);
        if (item.sprite) {
            const std::uint32_t offset = item.objectOffset;
            pass.SetBindGroup(2, spriteDrawBindGroup_, 1, &offset);
            pass.Draw(6);
            return;
        }
        const std::array<std::uint32_t, 2> offsets{item.objectOffset, item.materialOffset};
        pass.SetBindGroup(2, drawBindGroup_, offsets.size(), offsets.data());
        bindGeometry(pass, item);
    }

    void FrameRenderer::encodeShadow(wgpu::RenderPassEncoder& pass, std::uint32_t cascade) {
        if (cascade >= shadowPlan_.cascades) return;
        const std::uint32_t offset = shadowPassOffsets_[cascade];
        pass.SetBindGroup(0, shadowPassBindGroup_, 1, &offset);
        const wgpu::RenderPipeline* boundPipeline = nullptr;
        for (const auto index: cascadeCasters_[cascade]) {
            const auto& item = casters_[index];
            if (!item.ready) continue;
            drawItem(pass, item, boundPipeline);
            ++shadowDraws_;
        }
    }

    void FrameRenderer::encodeOpaque(wgpu::RenderPassEncoder& pass) {
        pass.SetBindGroup(0, frameBindGroup_);
        const wgpu::RenderPipeline* boundPipeline = nullptr;
        for (const auto& item: opaque_) drawItem(pass, item, boundPipeline);
        if (environment_->hasSky()) {
            pass.SetPipeline(pipelines_->sky());
            pass.SetBindGroup(1, environment_->skyBindGroup());
            pass.Draw(3);
        }
    }

    void FrameRenderer::encodeTransparent(wgpu::RenderPassEncoder& pass) {
        pass.SetBindGroup(0, frameBindGroup_);
        const wgpu::RenderPipeline* boundPipeline = nullptr;
        for (const auto& item: transparent_) drawItem(pass, item, boundPipeline);
    }

    void FrameRenderer::encodeWater(wgpu::RenderPassEncoder& pass,
                                    const wgpu::BindGroup& transmissionSources) {
        pass.SetBindGroup(0, frameBindGroup_);
        pass.SetBindGroup(3, transmissionSources);
        const wgpu::RenderPipeline* boundPipeline = nullptr;
        for (const auto& item: water_) drawItem(pass, item, boundPipeline);
    }

    void FrameRenderer::encodeScreen(wgpu::RenderPassEncoder& pass) {
        pass.SetBindGroup(0, frameBindGroup_);
        const wgpu::RenderPipeline* boundPipeline = nullptr;
        for (const auto& item: screen_) drawItem(pass, item, boundPipeline);
    }

    void FrameRenderer::sweep(std::uint64_t frame) {
        auto stale = [frame](const auto& item) { return item.second.lastUsed + Resources::kEvictAfterFrames < frame; };
        std::erase_if(materialGroups_, stale);
        std::erase_if(spriteGroups_, stale);
        // An object not drawn for a while has no motion when it comes back,
        // so its entry can go.
        std::erase_if(transforms_, [frame](const auto& item) { return item.second.frame + 4u < frame; });
    }

}// namespace threepp::webgpu
