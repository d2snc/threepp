#include "threepp/renderers/WebGPURenderer.hpp"

#if !defined(__EMSCRIPTEN__)
#error "WebGPURenderer is a browser-only Emscripten backend"
#endif

#include "threepp/cameras/Camera.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/core/Object3D.hpp"
#include "threepp/materials/interfaces.hpp"
#include "threepp/objects/Mesh.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/renderers/common/SensorBvh.hpp"

#include "stb_image_write.h"

#include <webgpu/webgpu_cpp.h>

#include <emscripten.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace threepp {

    namespace {

        constexpr std::uint32_t alignTo(std::uint32_t value, std::uint32_t alignment) {
            return (value + alignment - 1u) & ~(alignment - 1u);
        }

        std::string stringView(wgpu::StringView view) {
            return view.data ? std::string(view.data, view.length) : std::string{};
        }

        bool surfaceOk(wgpu::SurfaceGetCurrentTextureStatus status) {
            return status == wgpu::SurfaceGetCurrentTextureStatus::SuccessOptimal ||
                   status == wgpu::SurfaceGetCurrentTextureStatus::SuccessSuboptimal;
        }

        EM_JS(int, runningUnderWebDriver, (), {
            return navigator.webdriver ? 1 : 0;
        });

        constexpr char kForwardWgsl[] = R"WGSL(
struct DrawUniforms {
    mvp: mat4x4<f32>,
    model: mat4x4<f32>,
    baseColor: vec4<f32>,
    emissiveRoughness: vec4<f32>,
    sunMetalAmbient: vec4<f32>,
    sunColor: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: DrawUniforms;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) worldNormal: vec3<f32>,
    @location(1) uv: vec2<f32>,
};

@vertex fn vsMain(v: VertexIn) -> VertexOut {
    var out: VertexOut;
    var clip = u.mvp * vec4<f32>(v.position, 1.0);
    clip.z = 0.5 * (clip.z + clip.w);
    out.position = clip;
    out.worldNormal = normalize((u.model * vec4<f32>(v.normal, 0.0)).xyz);
    out.uv = v.uv;
    return out;
}

fn aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn linearToSrgb(x: vec3<f32>) -> vec3<f32> {
    let lo = 12.92 * x;
    let hi = 1.055 * pow(max(x, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

@fragment fn fsMain(v: VertexOut) -> @location(0) vec4<f32> {
    let n = normalize(v.worldNormal);
    let l = normalize(-u.sunMetalAmbient.xyz);
    let ndotl = max(dot(n, l), 0.0);
    let roughness = clamp(u.emissiveRoughness.w, 0.04, 1.0);
    let metalness = clamp(u.sunMetalAmbient.w, 0.0, 1.0);
    let diffuse = u.baseColor.rgb * (1.0 - metalness) * (0.12 + ndotl * u.sunColor.rgb);
    let grazing = pow(1.0 - max(n.y, 0.0), 5.0);
    let specular = mix(vec3<f32>(0.04), u.baseColor.rgb, metalness) *
                   (0.04 + grazing * (1.0 - roughness));
    let hdr = diffuse + specular + u.emissiveRoughness.rgb;
    return vec4<f32>(linearToSrgb(aces(hdr)), u.baseColor.a);
}
)WGSL";

        constexpr char kBlitWgsl[] = R"WGSL(
@group(0) @binding(0) var sceneTexture: texture_2d<f32>;
@group(0) @binding(1) var sceneSampler: sampler;

struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex fn vsMain(@builtin(vertex_index) vertexIndex: u32) -> VertexOut {
    let positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0));
    let uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0));
    var out: VertexOut;
    out.position = vec4<f32>(positions[vertexIndex], 0.0, 1.0);
    out.uv = uvs[vertexIndex];
    return out;
}

@fragment fn fsMain(in: VertexOut) -> @location(0) vec4<f32> {
    return textureSample(sceneTexture, sceneSampler, clamp(in.uv, vec2<f32>(0.0), vec2<f32>(1.0)));
}
)WGSL";

        constexpr char kSensorWgsl[] = R"WGSL(
struct Node {
    minBounds: vec3<f32>, first: u32,
    maxBounds: vec3<f32>, count: u32,
    escape: u32, pad0: u32, pad1: u32, pad2: u32,
};
struct Triangle {
    a: vec3<f32>, ignoredInstance: u32,
    e1: vec3<f32>, materialIndex: u32,
    e2: vec3<f32>, primitiveIndex: u32,
};
struct Instance {
    model: mat4x4<f32>,
    inverseModel: mat4x4<f32>,
    nodeOffset: u32, nodeCount: u32, triangleOffset: u32, instanceId: i32,
};
struct Ray {
    origin: vec3<f32>, minDistance: f32,
    direction: vec3<f32>, maxDistance: f32,
};
struct Hit {
    position: vec3<f32>, distance: f32,
    normal: vec3<f32>, instanceId: i32,
    returnNo: i32, returnKind: i32, pad0: u32, pad1: u32,
};
struct ScanInfo { rayCount: u32, pad0: u32, pad1: u32, pad2: u32 };

@group(0) @binding(0) var<storage, read> tlasNodes: array<Node>;
@group(0) @binding(1) var<storage, read> instanceRefs: array<u32>;
@group(0) @binding(2) var<storage, read> instances: array<Instance>;
@group(0) @binding(3) var<storage, read> blasNodes: array<Node>;
@group(0) @binding(4) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(5) var<storage, read> rays: array<Ray>;
@group(0) @binding(6) var<storage, read_write> hits: array<Hit>;
@group(0) @binding(7) var<uniform> scan: ScanInfo;

fn boxHit(node: Node, origin: vec3<f32>, direction: vec3<f32>, minT: f32, maxT: f32) -> bool {
    var lo = minT;
    var hi = maxT;
    for (var axis = 0u; axis < 3u; axis++) {
        let o = origin[axis];
        let d = direction[axis];
        if (abs(d) < 1.0e-20) {
            if (o < node.minBounds[axis] || o > node.maxBounds[axis]) { return false; }
        } else {
            let inv = 1.0 / d;
            let a = (node.minBounds[axis] - o) * inv;
            let b = (node.maxBounds[axis] - o) * inv;
            lo = max(lo, min(a, b));
            hi = min(hi, max(a, b));
            if (lo > hi) { return false; }
        }
    }
    return true;
}

fn triangleHit(tri: Triangle, origin: vec3<f32>, direction: vec3<f32>, minT: f32, maxT: f32) -> f32 {
    let p = cross(direction, tri.e2);
    let det = dot(tri.e1, p);
    if (abs(det) < 1.0e-9) { return -1.0; }
    let inv = 1.0 / det;
    let s = origin - tri.a;
    let u = dot(s, p) * inv;
    if (u < 0.0 || u > 1.0) { return -1.0; }
    let q = cross(s, tri.e1);
    let v = dot(direction, q) * inv;
    if (v < 0.0 || u + v > 1.0) { return -1.0; }
    let t = dot(tri.e2, q) * inv;
    return select(-1.0, t, t >= minT && t <= maxT);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let rayIndex = invocation.x;
    if (rayIndex >= scan.rayCount) { return; }
    let ray = rays[rayIndex];
    var best = ray.maxDistance;
    var bestNormal = vec3<f32>(0.0);
    var bestId = -1;
    var tlasIndex = 0u;
    while (tlasIndex < arrayLength(&tlasNodes)) {
        let top = tlasNodes[tlasIndex];
        if (!boxHit(top, ray.origin, ray.direction, ray.minDistance, best)) {
            tlasIndex = top.escape;
            continue;
        }
        if (top.count == 0u) {
            tlasIndex++;
            continue;
        }
        for (var leafIndex = 0u; leafIndex < top.count; leafIndex++) {
            let instance = instances[instanceRefs[top.first + leafIndex]];
            let localOrigin = (instance.inverseModel * vec4<f32>(ray.origin, 1.0)).xyz;
            let localDirection = (instance.inverseModel * vec4<f32>(ray.direction, 0.0)).xyz;
            var nodeIndex = instance.nodeOffset;
            let nodeEnd = instance.nodeOffset + instance.nodeCount;
            while (nodeIndex < nodeEnd) {
                let node = blasNodes[nodeIndex];
                if (!boxHit(node, localOrigin, localDirection, ray.minDistance, best)) {
                    nodeIndex = node.escape;
                    continue;
                }
                if (node.count == 0u) {
                    nodeIndex++;
                    continue;
                }
                for (var i = 0u; i < node.count; i++) {
                    let tri = triangles[node.first + i];
                    let distance = triangleHit(tri, localOrigin, localDirection, ray.minDistance, best);
                    if (distance >= 0.0 && distance < best) {
                        best = distance;
                        var normal = normalize((instance.model * vec4<f32>(cross(tri.e1, tri.e2), 0.0)).xyz);
                        if (dot(normal, ray.direction) > 0.0) { normal = -normal; }
                        bestNormal = normal;
                        bestId = instance.instanceId;
                    }
                }
                nodeIndex++;
            }
        }
        tlasIndex++;
    }
    var out: Hit;
    if (bestId >= 0) {
        out.position = ray.origin + best * ray.direction;
        out.distance = best;
        out.normal = bestNormal;
        out.instanceId = bestId;
        out.returnNo = 1;
        out.returnKind = 0;
    } else {
        out.position = vec3<f32>(0.0);
        out.distance = 0.0;
        out.normal = vec3<f32>(0.0);
        out.instanceId = -1;
        out.returnNo = 0;
        out.returnKind = 0;
    }
    out.pad0 = 0u;
    out.pad1 = 0u;
    hits[rayIndex] = out;
}
)WGSL";

        float component(const BufferAttribute& attribute, std::size_t scalarIndex) {
            float value = 0.f;
            switch (attribute.type()) {
                case AttributeType::Float:
                    value = static_cast<const float*>(attribute.data())[scalarIndex];
                    break;
                case AttributeType::UInt32:
                    value = static_cast<float>(static_cast<const std::uint32_t*>(attribute.data())[scalarIndex]);
                    break;
                case AttributeType::UInt16:
                    value = static_cast<float>(static_cast<const std::uint16_t*>(attribute.data())[scalarIndex]);
                    break;
                case AttributeType::Int16:
                    value = static_cast<float>(static_cast<const std::int16_t*>(attribute.data())[scalarIndex]);
                    break;
                case AttributeType::UInt8:
                    value = static_cast<float>(static_cast<const std::uint8_t*>(attribute.data())[scalarIndex]);
                    break;
                case AttributeType::Int8:
                    value = static_cast<float>(static_cast<const std::int8_t*>(attribute.data())[scalarIndex]);
                    break;
            }
            return attribute.normalized() ? denormalize(value, attribute.type()) : value;
        }

    }// namespace

    struct WebGPURenderer::Impl {
        explicit Impl(Canvas& canvas): canvas(canvas) {
            canvas.initWindow(GraphicsAPI::WebGPU);
            logicalSize = canvas.size();
            viewport.set(0, 0, static_cast<float>(logicalSize.width()),
                         static_cast<float>(logicalSize.height()));
            scissor = viewport;
            initialize();
        }

        Canvas& canvas;
        WindowSize logicalSize{1, 1};
        float pixelRatio = 1.f;
        float scale = 1.f;
        Vector4 viewport{};
        Vector4 scissor{};
        bool scissorEnabled = false;
        Color clearColor{0x000000};
        float clearAlpha = 1.f;
        bool clearColorPending = true;
        bool clearDepthPending = true;
        std::string status{"initializing WebGPU"};
        bool lost = false;
        bool disposed = false;
        bool offscreenAutomation = false;

        wgpu::Instance instance;
        wgpu::Adapter adapter;
        wgpu::Device device;
        wgpu::Queue queue;
        wgpu::Surface surface;
        wgpu::TextureFormat surfaceFormat = wgpu::TextureFormat::Undefined;
        static constexpr wgpu::TextureFormat sceneFormat = wgpu::TextureFormat::RGBA8Unorm;
        wgpu::Texture sceneColorTexture;
        wgpu::TextureView sceneColorView;
        wgpu::Texture depthTexture;
        wgpu::TextureView depthView;
        wgpu::RenderPipeline opaquePipeline;
        wgpu::RenderPipeline transparentPipeline;
        wgpu::RenderPipeline blitPipeline;
        wgpu::Sampler blitSampler;
        wgpu::BindGroup blitBindGroup;
        wgpu::ComputePipeline sensorPipeline;

        struct GeometryGpu {
            wgpu::Buffer vertices;
            wgpu::Buffer indices;
            std::uint32_t vertexCount = 0;
            std::uint32_t indexCount = 0;
            unsigned positionVersion = 0;
            unsigned normalVersion = 0;
            unsigned uvVersion = 0;
        };
        struct ObjectGpu {
            wgpu::Buffer uniforms;
            wgpu::BindGroup bindGroup;
        };
        std::unordered_map<unsigned, GeometryGpu> geometries;
        std::unordered_map<const Object3D*, ObjectGpu> objects;

        struct SensorGeometry {
            std::unique_ptr<sensor::SensorBvh> bvh;
            unsigned positionVersion = 0;
            unsigned indexVersion = 0;
            std::uint32_t nodeOffset = 0;
            std::uint32_t triangleOffset = 0;
        };
        struct alignas(16) GpuInstance {
            std::array<float, 16> model{};
            std::array<float, 16> inverseModel{};
            std::uint32_t nodeOffset = 0;
            std::uint32_t nodeCount = 0;
            std::uint32_t triangleOffset = 0;
            std::int32_t instanceId = -1;
        };
        struct alignas(16) GpuRay {
            float ox = 0, oy = 0, oz = 0, minDistance = 0;
            float dx = 0, dy = 0, dz = 0, maxDistance = 0;
        };
        struct alignas(16) GpuHit {
            float px = 0, py = 0, pz = 0, distance = 0;
            float nx = 0, ny = 0, nz = 0;
            std::int32_t instanceId = -1;
            std::int32_t returnNo = 0;
            std::int32_t returnKind = 0;
            std::uint32_t pad0 = 0, pad1 = 0;
        };
        static_assert(sizeof(GpuInstance) == 144);
        static_assert(sizeof(GpuRay) == 32);
        static_assert(sizeof(GpuHit) == 48);

        std::unordered_map<unsigned, SensorGeometry> sensorGeometries;
        std::vector<unsigned> sensorArenaOrder;
        wgpu::Buffer blasNodeBuffer;
        wgpu::Buffer triangleBuffer;
        wgpu::Buffer tlasNodeBuffer;
        wgpu::Buffer instanceRefBuffer;
        wgpu::Buffer instanceBuffer;
        bool sensorSceneReady = false;

        wgpu::Buffer readbackBuffer;
        std::uint32_t readbackBytesPerRow = 0;
        std::uint32_t pixelWidth = 1;
        std::uint32_t pixelHeight = 1;
        std::uint32_t surfaceWidth = 1;
        std::uint32_t surfaceHeight = 1;
        bool hasFrame = false;

        std::unordered_map<const Object3D*, std::uint32_t> instanceIds;
        struct ScanSlot {
            std::uint32_t generation = 0;
            bool occupied = false;
            std::atomic_bool ready{false};
            std::uint32_t resultCount = 0;
            bool gpu = false;
            wgpu::Buffer rayBuffer;
            wgpu::Buffer outputBuffer;
            wgpu::Buffer readbackBuffer;
            wgpu::Buffer infoBuffer;
            wgpu::BindGroup bindGroup;

            ScanSlot() = default;
            ScanSlot(const ScanSlot&) = delete;
            ScanSlot& operator=(const ScanSlot&) = delete;
        };
        std::array<ScanSlot, 4> scanSlots{};
        std::uint32_t nextScan = 0;

        void initialize() {
            instance = wgpu::CreateInstance();
            if (!instance) throw std::runtime_error("WebGPU: could not create an instance");

            bool adapterDone = false;
            wgpu::RequestAdapterStatus adapterStatus = wgpu::RequestAdapterStatus::Error;
            std::string adapterMessage;
            wgpu::RequestAdapterOptions options{};
            options.powerPreference = wgpu::PowerPreference::HighPerformance;
            instance.RequestAdapter(&options, wgpu::CallbackMode::AllowSpontaneous,
                                    [&](wgpu::RequestAdapterStatus s, wgpu::Adapter value,
                                        wgpu::StringView message) {
                                        adapterStatus = s;
                                        adapter = std::move(value);
                                        adapterMessage = stringView(message);
                                        adapterDone = true;
                                    });
            while (!adapterDone) emscripten_sleep(1);
            if (adapterStatus != wgpu::RequestAdapterStatus::Success || !adapter) {
                throw std::runtime_error("WebGPU adapter unavailable" +
                                         (adapterMessage.empty() ? std::string{} : ": " + adapterMessage));
            }

            bool deviceDone = false;
            wgpu::RequestDeviceStatus deviceStatus = wgpu::RequestDeviceStatus::Error;
            std::string deviceMessage;
            wgpu::Limits supportedLimits{};
            adapter.GetLimits(&supportedLimits);
            constexpr std::uint64_t sensorBufferTarget = 512ull * 1024ull * 1024ull;
            constexpr std::uint64_t sensorBufferMinimum = 192ull * 1024ull * 1024ull;
            if (supportedLimits.maxStorageBufferBindingSize < sensorBufferMinimum ||
                supportedLimits.maxBufferSize < sensorBufferMinimum) {
                throw std::runtime_error(
                        "WebGPU adapter limits are too small for the Alesund sensor BVH "
                        "(requires at least 192 MiB storage buffers)");
            }
            wgpu::Limits requiredLimits{};
            requiredLimits.maxStorageBufferBindingSize =
                    std::min(supportedLimits.maxStorageBufferBindingSize, sensorBufferTarget);
            requiredLimits.maxBufferSize = std::min(supportedLimits.maxBufferSize, sensorBufferTarget);
            wgpu::DeviceDescriptor descriptor{};
            descriptor.label = "threepp WebGPU device";
            descriptor.requiredLimits = &requiredLimits;
            descriptor.SetUncapturedErrorCallback(
                    [](const wgpu::Device&, wgpu::ErrorType type, wgpu::StringView message, Impl* self) {
                        const std::string diagnostic = "WebGPU validation error (" +
                                                       std::to_string(static_cast<unsigned>(type)) + "): " +
                                                       stringView(message);
                        // Keep the root error visible. A bad bind group makes
                        // the encoder and then Submit invalid too; replacing
                        // the first message by those consequences hides the
                        // only actionable diagnostic from the browser UI.
                        if (self->status.rfind("WebGPU validation error", 0) != 0) self->status = diagnostic;
                        std::cerr << diagnostic << '\n';
                    },
                    this);
            descriptor.SetDeviceLostCallback(
                    wgpu::CallbackMode::AllowSpontaneous,
                    [this](const wgpu::Device&, wgpu::DeviceLostReason reason, wgpu::StringView message) {
                        lost = reason != wgpu::DeviceLostReason::Destroyed;
                        status = "WebGPU device lost: " + stringView(message);
                        if (lost) std::cerr << status << '\n';
                    });
            adapter.RequestDevice(&descriptor, wgpu::CallbackMode::AllowSpontaneous,
                                  [&](wgpu::RequestDeviceStatus s, wgpu::Device value,
                                      wgpu::StringView message) {
                                      deviceStatus = s;
                                      device = std::move(value);
                                      deviceMessage = stringView(message);
                                      deviceDone = true;
                                  });
            while (!deviceDone) emscripten_sleep(1);
            if (deviceStatus != wgpu::RequestDeviceStatus::Success || !device) {
                throw std::runtime_error("WebGPU device unavailable" +
                                         (deviceMessage.empty() ? std::string{} : ": " + deviceMessage));
            }
            queue = device.GetQueue();
            // Chrome's Linux headless Vulkan path currently imports a padded
            // swapchain image with the unpadded allocation size (Dawn reports
            // MemoryServiceImplementationOpaqueFD::ImportMemory). It is a
            // browser/ANGLE bug, independent of the scene. WebDriver tests and
            // shot capture do not need a presentation surface, so keep their
            // renderer genuinely WebGPU but render into our owned texture.
            offscreenAutomation = runningUnderWebDriver() != 0;
            surfaceFormat = wgpu::TextureFormat::RGBA8Unorm;
            if (!offscreenAutomation) {
                wgpu::EmscriptenSurfaceSourceCanvasHTMLSelector canvasSource{};
                canvasSource.selector = "#canvas";
                wgpu::SurfaceDescriptor surfaceDescriptor{};
                surfaceDescriptor.label = "threepp canvas surface";
                surfaceDescriptor.nextInChain = &canvasSource;
                surface = instance.CreateSurface(&surfaceDescriptor);
                if (!surface) throw std::runtime_error("WebGPU: could not bind the #canvas surface");

                wgpu::SurfaceCapabilities capabilities{};
                surface.GetCapabilities(adapter, &capabilities);
                if (capabilities.formatCount == 0) {
                    throw std::runtime_error("WebGPU: canvas surface exposes no texture formats");
                }
                surfaceFormat = capabilities.formats[0];
                for (std::size_t i = 0; i < capabilities.formatCount; ++i) {
                    if (capabilities.formats[i] == wgpu::TextureFormat::RGBA8Unorm) {
                        surfaceFormat = capabilities.formats[i];
                        break;
                    }
                }
            }
            createForwardPipelines();
            if (!offscreenAutomation) createBlitPipeline();
            createSensorPipeline();
            configureSurface();
            status = offscreenAutomation ? "WebGPU ready (offscreen test)" : "WebGPU ready";
        }

        void createForwardPipelines() {
            wgpu::ShaderSourceWGSL wgsl{};
            wgsl.code = kForwardWgsl;
            wgpu::ShaderModuleDescriptor shaderDesc{};
            shaderDesc.label = "threepp forward WGSL";
            shaderDesc.nextInChain = &wgsl;
            const auto shader = device.CreateShaderModule(&shaderDesc);

            std::array<wgpu::VertexAttribute, 3> attributes{};
            attributes[0] = {nullptr, wgpu::VertexFormat::Float32x3, 0, 0};
            attributes[1] = {nullptr, wgpu::VertexFormat::Float32x3, 12, 1};
            attributes[2] = {nullptr, wgpu::VertexFormat::Float32x2, 24, 2};
            wgpu::VertexBufferLayout vertexLayout{};
            vertexLayout.arrayStride = 32;
            vertexLayout.stepMode = wgpu::VertexStepMode::Vertex;
            vertexLayout.attributeCount = attributes.size();
            vertexLayout.attributes = attributes.data();

            wgpu::BlendState alphaBlend{};
            alphaBlend.color.operation = wgpu::BlendOperation::Add;
            alphaBlend.color.srcFactor = wgpu::BlendFactor::SrcAlpha;
            alphaBlend.color.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;
            alphaBlend.alpha.operation = wgpu::BlendOperation::Add;
            alphaBlend.alpha.srcFactor = wgpu::BlendFactor::One;
            alphaBlend.alpha.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;

            auto makePipeline = [&](bool transparent) {
                wgpu::ColorTargetState target{};
                target.format = sceneFormat;
                target.blend = transparent ? &alphaBlend : nullptr;

                wgpu::FragmentState fragment{};
                fragment.module = shader;
                fragment.entryPoint = "fsMain";
                fragment.targetCount = 1;
                fragment.targets = &target;

                wgpu::DepthStencilState depth{};
                depth.format = wgpu::TextureFormat::Depth32Float;
                depth.depthWriteEnabled = transparent ? wgpu::OptionalBool::False : wgpu::OptionalBool::True;
                depth.depthCompare = wgpu::CompareFunction::LessEqual;

                wgpu::RenderPipelineDescriptor pipeline{};
                pipeline.label = transparent ? "threepp transparent forward" : "threepp opaque forward";
                pipeline.vertex.module = shader;
                pipeline.vertex.entryPoint = "vsMain";
                pipeline.vertex.bufferCount = 1;
                pipeline.vertex.buffers = &vertexLayout;
                pipeline.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
                pipeline.primitive.frontFace = wgpu::FrontFace::CCW;
                pipeline.primitive.cullMode = wgpu::CullMode::None;
                pipeline.depthStencil = &depth;
                pipeline.fragment = &fragment;
                return device.CreateRenderPipeline(&pipeline);
            };
            opaquePipeline = makePipeline(false);
            transparentPipeline = makePipeline(true);
        }

        void createBlitPipeline() {
            wgpu::ShaderSourceWGSL wgsl{};
            wgsl.code = kBlitWgsl;
            wgpu::ShaderModuleDescriptor shaderDesc{};
            shaderDesc.label = "threepp presentation WGSL";
            shaderDesc.nextInChain = &wgsl;
            const auto shader = device.CreateShaderModule(&shaderDesc);

            wgpu::ColorTargetState target{};
            target.format = surfaceFormat;
            wgpu::FragmentState fragment{};
            fragment.module = shader;
            fragment.entryPoint = "fsMain";
            fragment.targetCount = 1;
            fragment.targets = &target;
            wgpu::RenderPipelineDescriptor descriptor{};
            descriptor.label = "threepp presentation blit";
            descriptor.vertex.module = shader;
            descriptor.vertex.entryPoint = "vsMain";
            descriptor.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
            descriptor.primitive.frontFace = wgpu::FrontFace::CCW;
            descriptor.primitive.cullMode = wgpu::CullMode::None;
            descriptor.fragment = &fragment;
            blitPipeline = device.CreateRenderPipeline(&descriptor);

            wgpu::SamplerDescriptor sampler{};
            sampler.label = "threepp presentation sampler";
            sampler.addressModeU = wgpu::AddressMode::ClampToEdge;
            sampler.addressModeV = wgpu::AddressMode::ClampToEdge;
            sampler.addressModeW = wgpu::AddressMode::ClampToEdge;
            sampler.magFilter = wgpu::FilterMode::Linear;
            sampler.minFilter = wgpu::FilterMode::Linear;
            sampler.mipmapFilter = wgpu::MipmapFilterMode::Nearest;
            blitSampler = device.CreateSampler(&sampler);
        }

        void createSensorPipeline() {
            wgpu::ShaderSourceWGSL wgsl{};
            wgsl.code = kSensorWgsl;
            wgpu::ShaderModuleDescriptor shaderDesc{};
            shaderDesc.label = "threepp sensor BVH WGSL";
            shaderDesc.nextInChain = &wgsl;
            const auto shader = device.CreateShaderModule(&shaderDesc);
            wgpu::ComputePipelineDescriptor pipeline{};
            pipeline.label = "threepp stackless sensor BVH";
            pipeline.compute.module = shader;
            pipeline.compute.entryPoint = "main";
            sensorPipeline = device.CreateComputePipeline(&pipeline);
        }

        GeometryGpu* uploadGeometry(BufferGeometry& geometry) {
            const auto* position = geometry.getAttribute("position");
            if (!position || position->itemSize() < 3 || position->count() == 0) return nullptr;
            const auto* normal = geometry.getAttribute("normal");
            const auto* uv = geometry.getAttribute("uv");
            auto& cached = geometries[geometry.id];
            const bool stale = !cached.vertices || cached.positionVersion != position->version ||
                               cached.normalVersion != (normal ? normal->version : 0) ||
                               cached.uvVersion != (uv ? uv->version : 0);
            if (!stale) return &cached;

            std::vector<float> interleaved(static_cast<std::size_t>(position->count()) * 8u, 0.f);
            for (int i = 0; i < position->count(); ++i) {
                const auto dst = static_cast<std::size_t>(i) * 8u;
                const auto p = static_cast<std::size_t>(i) * position->itemSize();
                interleaved[dst + 0] = component(*position, p + 0);
                interleaved[dst + 1] = component(*position, p + 1);
                interleaved[dst + 2] = component(*position, p + 2);
                if (normal && i < normal->count() && normal->itemSize() >= 3) {
                    const auto n = static_cast<std::size_t>(i) * normal->itemSize();
                    interleaved[dst + 3] = component(*normal, n + 0);
                    interleaved[dst + 4] = component(*normal, n + 1);
                    interleaved[dst + 5] = component(*normal, n + 2);
                } else {
                    interleaved[dst + 4] = 1.f;
                }
                if (uv && i < uv->count() && uv->itemSize() >= 2) {
                    const auto t = static_cast<std::size_t>(i) * uv->itemSize();
                    interleaved[dst + 6] = component(*uv, t + 0);
                    interleaved[dst + 7] = component(*uv, t + 1);
                }
            }

            wgpu::BufferDescriptor vertexDesc{};
            vertexDesc.label = "threepp geometry vertices";
            vertexDesc.size = interleaved.size() * sizeof(float);
            vertexDesc.usage = wgpu::BufferUsage::Vertex | wgpu::BufferUsage::CopyDst;
            cached.vertices = device.CreateBuffer(&vertexDesc);
            queue.WriteBuffer(cached.vertices, 0, interleaved.data(), vertexDesc.size);
            cached.vertexCount = static_cast<std::uint32_t>(position->count());
            cached.indexCount = 0;

            if (const auto* index = geometry.getIndex(); index && index->count() > 0) {
                std::vector<std::uint32_t> indices(static_cast<std::size_t>(index->count()));
                for (int i = 0; i < index->count(); ++i) {
                    indices[static_cast<std::size_t>(i)] =
                            static_cast<std::uint32_t>(component(*index, static_cast<std::size_t>(i)));
                }
                wgpu::BufferDescriptor indexDesc{};
                indexDesc.label = "threepp geometry indices";
                indexDesc.size = indices.size() * sizeof(std::uint32_t);
                indexDesc.usage = wgpu::BufferUsage::Index | wgpu::BufferUsage::CopyDst;
                cached.indices = device.CreateBuffer(&indexDesc);
                queue.WriteBuffer(cached.indices, 0, indices.data(), indexDesc.size);
                cached.indexCount = static_cast<std::uint32_t>(indices.size());
            } else {
                cached.indices = nullptr;
            }
            cached.positionVersion = position->version;
            cached.normalVersion = normal ? normal->version : 0;
            cached.uvVersion = uv ? uv->version : 0;
            return &cached;
        }

        struct alignas(16) DrawUniforms {
            std::array<float, 16> mvp{};
            std::array<float, 16> model{};
            std::array<float, 4> baseColor{1, 1, 1, 1};
            std::array<float, 4> emissiveRoughness{0, 0, 0, 1};
            std::array<float, 4> sunMetalAmbient{0.35f, -1.f, 0.2f, 0.f};
            std::array<float, 4> sunColor{2.5f, 2.35f, 2.1f, 0.12f};
        };
        static_assert(sizeof(DrawUniforms) == 192);

        ObjectGpu& objectResources(Object3D& object) {
            auto [it, inserted] = objects.try_emplace(&object);
            if (inserted) {
                wgpu::BufferDescriptor desc{};
                desc.label = "threepp draw uniforms";
                desc.size = 256;
                desc.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
                it->second.uniforms = device.CreateBuffer(&desc);

                const auto layout = opaquePipeline.GetBindGroupLayout(0);
                wgpu::BindGroupEntry entry{};
                entry.binding = 0;
                entry.buffer = it->second.uniforms;
                entry.size = sizeof(DrawUniforms);
                wgpu::BindGroupDescriptor group{};
                group.label = "threepp draw bind group";
                group.layout = layout;
                group.entryCount = 1;
                group.entries = &entry;
                it->second.bindGroup = device.CreateBindGroup(&group);
            }
            return it->second;
        }

        wgpu::Buffer uploadBuffer(const void* data, std::size_t bytes, wgpu::BufferUsage usage,
                                  const char* label) {
            wgpu::BufferDescriptor descriptor{};
            descriptor.label = label;
            descriptor.size = std::max<std::size_t>(16u, alignTo(static_cast<std::uint32_t>(bytes), 4u));
            descriptor.usage = usage | wgpu::BufferUsage::CopyDst;
            auto buffer = device.CreateBuffer(&descriptor);
            if (data && bytes) queue.WriteBuffer(buffer, 0, data, bytes);
            return buffer;
        }

        bool refreshSensorGeometry(BufferGeometry& geometry) {
            const auto* position = geometry.getAttribute("position");
            if (!position || position->itemSize() < 3 || position->count() < 3) return false;
            const auto* index = geometry.getIndex();
            auto& cached = sensorGeometries[geometry.id];
            const unsigned indexVersion = index ? index->version : 0;
            if (cached.bvh && cached.positionVersion == position->version &&
                cached.indexVersion == indexVersion) {
                return false;
            }

            const std::size_t elementCount = index ? static_cast<std::size_t>(index->count()) :
                                                     static_cast<std::size_t>(position->count());
            std::vector<sensor::SourceTriangle> triangles;
            triangles.reserve(elementCount / 3u);
            auto vertex = [&](std::uint32_t i) {
                const auto p = static_cast<std::size_t>(i) * position->itemSize();
                return Vector3(component(*position, p), component(*position, p + 1u),
                               component(*position, p + 2u));
            };
            for (std::size_t i = 0; i + 2u < elementCount; i += 3u) {
                const auto ia = index ? static_cast<std::uint32_t>(component(*index, i)) :
                                        static_cast<std::uint32_t>(i);
                const auto ib = index ? static_cast<std::uint32_t>(component(*index, i + 1u)) :
                                        static_cast<std::uint32_t>(i + 1u);
                const auto ic = index ? static_cast<std::uint32_t>(component(*index, i + 2u)) :
                                        static_cast<std::uint32_t>(i + 2u);
                if (ia >= static_cast<std::uint32_t>(position->count()) ||
                    ib >= static_cast<std::uint32_t>(position->count()) ||
                    ic >= static_cast<std::uint32_t>(position->count())) {
                    continue;
                }
                sensor::SourceTriangle triangle;
                triangle.a = vertex(ia);
                triangle.b = vertex(ib);
                triangle.c = vertex(ic);
                triangle.primitiveIndex = static_cast<std::uint32_t>(i / 3u);
                triangles.push_back(triangle);
            }
            cached.bvh = std::make_unique<sensor::SensorBvh>(std::move(triangles));
            cached.positionVersion = position->version;
            cached.indexVersion = indexVersion;
            return true;
        }

        static std::pair<Vector3, Vector3> transformedBounds(const sensor::SensorBvh& bvh,
                                                              const Matrix4& matrix) {
            const auto lo = bvh.boundsMin();
            const auto hi = bvh.boundsMax();
            Vector3 outLo(std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::infinity());
            Vector3 outHi(-std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity());
            for (int x = 0; x < 2; ++x) {
                for (int y = 0; y < 2; ++y) {
                    for (int z = 0; z < 2; ++z) {
                        Vector3 p(x ? hi.x : lo.x, y ? hi.y : lo.y, z ? hi.z : lo.z);
                        p.applyMatrix4(matrix);
                        outLo.x = std::min(outLo.x, p.x);
                        outLo.y = std::min(outLo.y, p.y);
                        outLo.z = std::min(outLo.z, p.z);
                        outHi.x = std::max(outHi.x, p.x);
                        outHi.y = std::max(outHi.y, p.y);
                        outHi.z = std::max(outHi.z, p.z);
                    }
                }
            }
            return {outLo, outHi};
        }

        void updateSensorScene(Object3D& scene) {
            std::vector<Mesh*> meshes;
            std::vector<unsigned> order;
            std::unordered_set<unsigned> seen;
            bool geometryChanged = false;
            scene.traverseVisible([&](Object3D& object) {
                auto* mesh = dynamic_cast<Mesh*>(&object);
                if (!mesh || !mesh->geometry() || !mesh->material() || !mesh->material()->visible) return;
                if (refreshSensorGeometry(*mesh->geometry())) geometryChanged = true;
                const auto id = mesh->geometry()->id;
                const auto it = sensorGeometries.find(id);
                if (it == sensorGeometries.end() || !it->second.bvh || it->second.bvh->empty()) return;
                meshes.push_back(mesh);
                if (seen.insert(id).second) order.push_back(id);
            });
            if (order.empty()) {
                sensorSceneReady = false;
                return;
            }

            if (geometryChanged || order != sensorArenaOrder || !blasNodeBuffer || !triangleBuffer) {
                std::vector<sensor::BvhNode> nodes;
                std::vector<sensor::BvhTriangle> triangles;
                for (const auto id: order) {
                    auto& geometry = sensorGeometries.at(id);
                    geometry.nodeOffset = static_cast<std::uint32_t>(nodes.size());
                    geometry.triangleOffset = static_cast<std::uint32_t>(triangles.size());
                    for (auto node: geometry.bvh->nodes()) {
                        node.escape += geometry.nodeOffset;
                        if (node.count) node.first += geometry.triangleOffset;
                        nodes.push_back(node);
                    }
                    triangles.insert(triangles.end(), geometry.bvh->triangles().begin(),
                                     geometry.bvh->triangles().end());
                }
                blasNodeBuffer = uploadBuffer(nodes.data(), nodes.size() * sizeof(sensor::BvhNode),
                                              wgpu::BufferUsage::Storage, "threepp sensor BLAS nodes");
                triangleBuffer = uploadBuffer(triangles.data(), triangles.size() * sizeof(sensor::BvhTriangle),
                                              wgpu::BufferUsage::Storage, "threepp sensor triangles");
                sensorArenaOrder = order;
            }

            std::vector<GpuInstance> instancesCpu;
            std::vector<sensor::TlasSource> bounds;
            auto addInstance = [&](Mesh& mesh, const Matrix4& model) {
                auto& geometry = sensorGeometries.at(mesh.geometry()->id);
                GpuInstance instance{};
                instance.model = model.elements;
                Matrix4 inverse(model);
                inverse.invert();
                instance.inverseModel = inverse.elements;
                instance.nodeOffset = geometry.nodeOffset;
                instance.nodeCount = static_cast<std::uint32_t>(geometry.bvh->nodes().size());
                instance.triangleOffset = geometry.triangleOffset;
                const auto id = instanceIds.find(&mesh);
                instance.instanceId = static_cast<std::int32_t>(id == instanceIds.end() ? 0u : id->second);
                const auto instanceIndex = static_cast<std::uint32_t>(instancesCpu.size());
                instancesCpu.push_back(instance);
                const auto box = transformedBounds(*geometry.bvh, model);
                bounds.push_back({box.first, box.second, instanceIndex});
            };
            for (auto* mesh: meshes) {
                if (auto* instanced = dynamic_cast<InstancedMesh*>(mesh)) {
                    Matrix4 local, model;
                    for (std::size_t i = 0; i < instanced->count(); ++i) {
                        instanced->getMatrixAt(i, local);
                        model.multiplyMatrices(*instanced->matrixWorld, local);
                        addInstance(*mesh, model);
                    }
                } else {
                    addInstance(*mesh, *mesh->matrixWorld);
                }
            }
            sensor::SensorTlas tlas(std::move(bounds));
            if (tlas.empty()) {
                sensorSceneReady = false;
                return;
            }
            tlasNodeBuffer = uploadBuffer(tlas.nodes().data(), tlas.nodes().size() * sizeof(sensor::BvhNode),
                                          wgpu::BufferUsage::Storage, "threepp sensor TLAS nodes");
            instanceRefBuffer = uploadBuffer(tlas.instanceIndices().data(),
                                             tlas.instanceIndices().size() * sizeof(std::uint32_t),
                                             wgpu::BufferUsage::Storage, "threepp sensor instance refs");
            instanceBuffer = uploadBuffer(instancesCpu.data(), instancesCpu.size() * sizeof(GpuInstance),
                                          wgpu::BufferUsage::Storage, "threepp sensor instances");
            sensorSceneReady = true;
        }

        void drawMeshes(wgpu::RenderPassEncoder& pass, Object3D& scene, Camera& camera) {
            Matrix4 viewProjection;
            viewProjection.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
            scene.traverseVisible([&](Object3D& object) {
                auto* mesh = dynamic_cast<Mesh*>(&object);
                if (!mesh || !mesh->geometry()) return;
                const auto material = mesh->material();
                if (!material || !material->visible || material->opacity <= 0.f) return;
                auto* geometry = uploadGeometry(*mesh->geometry());
                if (!geometry) return;

                DrawUniforms uniforms{};
                Matrix4 mvp;
                mvp.multiplyMatrices(viewProjection, *mesh->matrixWorld);
                uniforms.mvp = mvp.elements;
                uniforms.model = mesh->matrixWorld->elements;
                if (const auto* colored = dynamic_cast<const MaterialWithColor*>(material.get())) {
                    uniforms.baseColor = {colored->color.r, colored->color.g, colored->color.b,
                                          material->opacity};
                } else {
                    uniforms.baseColor[3] = material->opacity;
                }
                if (const auto* emissive = dynamic_cast<const MaterialWithEmissive*>(material.get())) {
                    uniforms.emissiveRoughness[0] = emissive->emissive.r * emissive->emissiveIntensity;
                    uniforms.emissiveRoughness[1] = emissive->emissive.g * emissive->emissiveIntensity;
                    uniforms.emissiveRoughness[2] = emissive->emissive.b * emissive->emissiveIntensity;
                }
                if (const auto* rough = dynamic_cast<const MaterialWithRoughness*>(material.get())) {
                    uniforms.emissiveRoughness[3] = rough->roughness;
                }
                if (const auto* metal = dynamic_cast<const MaterialWithMetalness*>(material.get())) {
                    uniforms.sunMetalAmbient[3] = metal->metalness;
                }
                auto& resources = objectResources(object);
                queue.WriteBuffer(resources.uniforms, 0, &uniforms, sizeof(uniforms));

                pass.SetPipeline(material->transparent ? transparentPipeline : opaquePipeline);
                pass.SetBindGroup(0, resources.bindGroup);
                pass.SetVertexBuffer(0, geometry->vertices);
                if (geometry->indexCount) {
                    pass.SetIndexBuffer(geometry->indices, wgpu::IndexFormat::Uint32);
                    pass.DrawIndexed(geometry->indexCount);
                } else {
                    pass.Draw(geometry->vertexCount);
                }
            });
        }

        void configureSurface() {
            surfaceWidth = std::max(1u, static_cast<std::uint32_t>(
                                                 std::lround(logicalSize.width() * pixelRatio)));
            surfaceHeight = std::max(1u, static_cast<std::uint32_t>(
                                                  std::lround(logicalSize.height() * pixelRatio)));
            pixelWidth = std::max(1u, static_cast<std::uint32_t>(
                                               std::lround(logicalSize.width() * pixelRatio * scale)));
            pixelHeight = std::max(1u, static_cast<std::uint32_t>(
                                                std::lround(logicalSize.height() * pixelRatio * scale)));

            wgpu::SurfaceConfiguration config{};
            config.device = device;
            config.format = surfaceFormat;
            config.usage = wgpu::TextureUsage::RenderAttachment;
            config.width = surfaceWidth;
            config.height = surfaceHeight;
            config.alphaMode = wgpu::CompositeAlphaMode::Auto;
            config.presentMode = canvas.vsync() ? wgpu::PresentMode::Fifo : wgpu::PresentMode::Immediate;
            if (!offscreenAutomation) surface.Configure(&config);

            wgpu::TextureDescriptor colorDesc{};
            colorDesc.label = "threepp scene color";
            colorDesc.size = {pixelWidth, pixelHeight, 1};
            colorDesc.format = sceneFormat;
            colorDesc.usage = wgpu::TextureUsage::RenderAttachment |
                              wgpu::TextureUsage::TextureBinding |
                              wgpu::TextureUsage::CopySrc;
            sceneColorTexture = device.CreateTexture(&colorDesc);
            sceneColorView = sceneColorTexture.CreateView();

            if (!offscreenAutomation) {
                std::array<wgpu::BindGroupEntry, 2> blitEntries{};
                blitEntries[0].binding = 0;
                blitEntries[0].textureView = sceneColorView;
                blitEntries[1].binding = 1;
                blitEntries[1].sampler = blitSampler;
                wgpu::BindGroupDescriptor blitGroup{};
                blitGroup.label = "threepp presentation bind group";
                blitGroup.layout = blitPipeline.GetBindGroupLayout(0);
                blitGroup.entryCount = blitEntries.size();
                blitGroup.entries = blitEntries.data();
                blitBindGroup = device.CreateBindGroup(&blitGroup);
            }

            wgpu::TextureDescriptor depthDesc{};
            depthDesc.label = "threepp depth";
            depthDesc.size = {pixelWidth, pixelHeight, 1};
            depthDesc.format = wgpu::TextureFormat::Depth32Float;
            depthDesc.usage = wgpu::TextureUsage::RenderAttachment;
            depthTexture = device.CreateTexture(&depthDesc);
            depthView = depthTexture.CreateView();

            readbackBytesPerRow = alignTo(pixelWidth * 4u, 256u);
            wgpu::BufferDescriptor readbackDesc{};
            readbackDesc.label = "threepp frame readback";
            readbackDesc.size = static_cast<std::uint64_t>(readbackBytesPerRow) * pixelHeight;
            readbackDesc.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead;
            readbackBuffer = device.CreateBuffer(&readbackDesc);
            hasFrame = false;
        }

        void render(Object3D& scene, Camera& camera) {
            if (disposed || lost) return;
            scene.updateMatrixWorld();
            camera.updateMatrixWorld();
            updateSensorScene(scene);

            const auto currentSize = canvas.size();
            if (currentSize != logicalSize) {
                logicalSize = currentSize;
                configureSurface();
            }

            wgpu::TextureView surfaceView;
            if (!offscreenAutomation) {
                wgpu::SurfaceTexture surfaceTexture{};
                surface.GetCurrentTexture(&surfaceTexture);
                if (!surfaceOk(surfaceTexture.status)) {
                    if (surfaceTexture.status == wgpu::SurfaceGetCurrentTextureStatus::Outdated ||
                        surfaceTexture.status == wgpu::SurfaceGetCurrentTextureStatus::Lost) {
                        configureSurface();
                        surface.GetCurrentTexture(&surfaceTexture);
                    }
                    if (!surfaceOk(surfaceTexture.status)) {
                        status = "WebGPU canvas acquisition failed (status " +
                                 std::to_string(static_cast<unsigned>(surfaceTexture.status)) + ")";
                        return;
                    }
                }
                surfaceView = surfaceTexture.texture.CreateView();
            }
            wgpu::CommandEncoderDescriptor encoderDesc{};
            encoderDesc.label = "threepp frame";
            auto encoder = device.CreateCommandEncoder(&encoderDesc);

            wgpu::RenderPassColorAttachment color{};
            color.view = sceneColorView;
            color.loadOp = wgpu::LoadOp::Clear;
            color.storeOp = wgpu::StoreOp::Store;
            color.clearValue = {clearColor.r, clearColor.g, clearColor.b, clearAlpha};

            wgpu::RenderPassDepthStencilAttachment depth{};
            depth.view = depthView;
            depth.depthLoadOp = wgpu::LoadOp::Clear;
            depth.depthStoreOp = wgpu::StoreOp::Store;
            depth.depthClearValue = 1.f;

            wgpu::RenderPassDescriptor passDesc{};
            passDesc.label = "threepp forward pass";
            passDesc.colorAttachmentCount = 1;
            passDesc.colorAttachments = &color;
            passDesc.depthStencilAttachment = &depth;
            auto pass = encoder.BeginRenderPass(&passDesc);
            const float sx = static_cast<float>(pixelWidth) / std::max(1, logicalSize.width());
            const float sy = static_cast<float>(pixelHeight) / std::max(1, logicalSize.height());
            pass.SetViewport(std::clamp(viewport.x * sx, 0.f, static_cast<float>(pixelWidth)),
                             std::clamp(viewport.y * sy, 0.f, static_cast<float>(pixelHeight)),
                             std::clamp(viewport.z * sx, 1.f, static_cast<float>(pixelWidth)),
                             std::clamp(viewport.w * sy, 1.f, static_cast<float>(pixelHeight)),
                             0.f, 1.f);
            if (scissorEnabled) {
                const auto x = static_cast<std::uint32_t>(std::clamp(scissor.x * sx, 0.f,
                                                                     static_cast<float>(pixelWidth - 1u)));
                const auto y = static_cast<std::uint32_t>(std::clamp(scissor.y * sy, 0.f,
                                                                     static_cast<float>(pixelHeight - 1u)));
                const auto w = static_cast<std::uint32_t>(std::clamp(scissor.z * sx, 1.f,
                                                                     static_cast<float>(pixelWidth - x)));
                const auto h = static_cast<std::uint32_t>(std::clamp(scissor.w * sy, 1.f,
                                                                     static_cast<float>(pixelHeight - y)));
                pass.SetScissorRect(x, y, w, h);
            }
            drawMeshes(pass, scene, camera);
            pass.End();

            if (!offscreenAutomation) {
                wgpu::RenderPassColorAttachment presentColor{};
                presentColor.view = surfaceView;
                presentColor.loadOp = wgpu::LoadOp::Clear;
                presentColor.storeOp = wgpu::StoreOp::Store;
                presentColor.clearValue = {0.0, 0.0, 0.0, 1.0};
                wgpu::RenderPassDescriptor presentDescriptor{};
                presentDescriptor.label = "threepp presentation pass";
                presentDescriptor.colorAttachmentCount = 1;
                presentDescriptor.colorAttachments = &presentColor;
                auto presentPass = encoder.BeginRenderPass(&presentDescriptor);
                presentPass.SetPipeline(blitPipeline);
                presentPass.SetBindGroup(0, blitBindGroup);
                presentPass.Draw(3);
                presentPass.End();
            }

            auto commands = encoder.Finish();
            queue.Submit(1, &commands);
            // Browser surfaces are presented by requestAnimationFrame. The
            // EmdawnWebGPU implementation intentionally rejects Present().
            hasFrame = true;
            clearColorPending = clearDepthPending = false;
            canvas.showWindow();
        }

        std::vector<unsigned char> readPixels() {
            if (!hasFrame || !readbackBuffer) return {};
            wgpu::CommandEncoderDescriptor encoderDescriptor{};
            encoderDescriptor.label = "threepp frame capture";
            auto encoder = device.CreateCommandEncoder(&encoderDescriptor);
            wgpu::TexelCopyTextureInfo source{};
            source.texture = sceneColorTexture;
            source.aspect = wgpu::TextureAspect::All;
            wgpu::TexelCopyBufferInfo destination{};
            destination.buffer = readbackBuffer;
            destination.layout.bytesPerRow = readbackBytesPerRow;
            destination.layout.rowsPerImage = pixelHeight;
            const wgpu::Extent3D extent{pixelWidth, pixelHeight, 1};
            encoder.CopyTextureToBuffer(&source, &destination, &extent);
            const auto commands = encoder.Finish();
            queue.Submit(1, &commands);
            bool done = false;
            wgpu::MapAsyncStatus mapStatus = wgpu::MapAsyncStatus::Error;
            readbackBuffer.MapAsync(wgpu::MapMode::Read, 0,
                                    static_cast<std::uint64_t>(readbackBytesPerRow) * pixelHeight,
                                    wgpu::CallbackMode::AllowSpontaneous,
                                    [&](wgpu::MapAsyncStatus s, wgpu::StringView message) {
                                        mapStatus = s;
                                        if (s != wgpu::MapAsyncStatus::Success) {
                                            status = "WebGPU frame readback failed: " + stringView(message);
                                        }
                                        done = true;
                                    });
            while (!done) emscripten_sleep(1);
            if (mapStatus != wgpu::MapAsyncStatus::Success) return {};

            const auto* mapped = static_cast<const std::uint8_t*>(readbackBuffer.GetConstMappedRange());
            std::vector<unsigned char> rgb(static_cast<std::size_t>(pixelWidth) * pixelHeight * 3u);
            for (std::uint32_t y = 0; y < pixelHeight; ++y) {
                const auto* row = mapped + static_cast<std::size_t>(y) * readbackBytesPerRow;
                auto* out = rgb.data() + static_cast<std::size_t>(y) * pixelWidth * 3u;
                for (std::uint32_t x = 0; x < pixelWidth; ++x) {
                    out[x * 3u + 0u] = row[x * 4u + 0u];
                    out[x * 3u + 1u] = row[x * 4u + 1u];
                    out[x * 3u + 2u] = row[x * 4u + 2u];
                }
            }
            readbackBuffer.Unmap();
            return rgb;
        }

        int beginScan(const std::vector<LidarBeam>& beams, const LidarParams& params) {
            std::uint32_t slotIndex = 0;
            ScanSlot* selected = nullptr;
            for (std::uint32_t attempt = 0; attempt < scanSlots.size(); ++attempt) {
                slotIndex = nextScan++ % static_cast<std::uint32_t>(scanSlots.size());
                if (!scanSlots[slotIndex].occupied) {
                    selected = &scanSlots[slotIndex];
                    break;
                }
            }
            if (!selected) return SensorRayTracer::kNoScan;
            auto& slot = *selected;
            slot.generation = (slot.generation + 1u) & 0x1fffffffu;
            slot.occupied = true;
            slot.ready.store(false, std::memory_order_release);
            slot.gpu = false;

            const auto samples = std::max(1u, params.samplesPerBeam);
            const auto returns = std::max(1u, params.maxReturns);
            slot.resultCount = static_cast<std::uint32_t>(beams.size()) * samples * returns;
            if (slot.resultCount == 0 || !sensorSceneReady || lost) {
                slot.ready.store(true, std::memory_order_release);
                return static_cast<int>((slot.generation << 2u) | slotIndex);
            }

            std::vector<GpuRay> raysCpu(slot.resultCount);
            std::uint32_t outIndex = 0;
            for (const auto& beam: beams) {
                Vector3 direction(beam.direction);
                if (direction.lengthSq() > 1e-20f) direction.normalize();
                for (std::uint32_t sample = 0; sample < samples; ++sample) {
                    for (std::uint32_t returnIndex = 0; returnIndex < returns; ++returnIndex) {
                        auto& ray = raysCpu[outIndex++];
                        ray.ox = beam.origin.x;
                        ray.oy = beam.origin.y;
                        ray.oz = beam.origin.z;
                        ray.minDistance = params.minRange;
                        ray.dx = direction.x;
                        ray.dy = direction.y;
                        ray.dz = direction.z;
                        ray.maxDistance = params.maxRange;
                    }
                }
            }
            const auto outputBytes = static_cast<std::size_t>(slot.resultCount) * sizeof(GpuHit);
            slot.rayBuffer = uploadBuffer(raysCpu.data(), raysCpu.size() * sizeof(GpuRay),
                                          wgpu::BufferUsage::Storage, "threepp sensor rays");
            slot.outputBuffer = uploadBuffer(nullptr, outputBytes,
                                             wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc,
                                             "threepp sensor hits");
            wgpu::BufferDescriptor readback{};
            readback.label = "threepp sensor readback";
            readback.size = outputBytes;
            readback.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead;
            slot.readbackBuffer = device.CreateBuffer(&readback);
            const std::array<std::uint32_t, 4> info{slot.resultCount, 0, 0, 0};
            slot.infoBuffer = uploadBuffer(info.data(), sizeof(info), wgpu::BufferUsage::Uniform,
                                           "threepp sensor scan info");

            std::array<wgpu::BindGroupEntry, 8> entries{};
            const std::array<wgpu::Buffer, 8> buffers{
                    tlasNodeBuffer, instanceRefBuffer, instanceBuffer, blasNodeBuffer,
                    triangleBuffer, slot.rayBuffer, slot.outputBuffer, slot.infoBuffer};
            for (std::uint32_t i = 0; i < entries.size(); ++i) {
                entries[i].binding = i;
                entries[i].buffer = buffers[i];
                entries[i].size = buffers[i].GetSize();
            }
            entries[7].size = sizeof(info);
            wgpu::BindGroupDescriptor group{};
            group.label = "threepp sensor scan bind group";
            group.layout = sensorPipeline.GetBindGroupLayout(0);
            group.entryCount = entries.size();
            group.entries = entries.data();
            slot.bindGroup = device.CreateBindGroup(&group);

            wgpu::CommandEncoderDescriptor encoderDescriptor{};
            encoderDescriptor.label = "threepp sensor scan";
            auto encoder = device.CreateCommandEncoder(&encoderDescriptor);
            wgpu::ComputePassDescriptor passDescriptor{};
            passDescriptor.label = "threepp sensor BVH pass";
            auto pass = encoder.BeginComputePass(&passDescriptor);
            pass.SetPipeline(sensorPipeline);
            pass.SetBindGroup(0, slot.bindGroup);
            pass.DispatchWorkgroups((slot.resultCount + 63u) / 64u);
            pass.End();
            encoder.CopyBufferToBuffer(slot.outputBuffer, 0, slot.readbackBuffer, 0, outputBytes);
            const auto commands = encoder.Finish();
            queue.Submit(1, &commands);
            slot.gpu = true;
            auto* slotPtr = &slot;
            slot.readbackBuffer.MapAsync(
                    wgpu::MapMode::Read, 0, outputBytes, wgpu::CallbackMode::AllowSpontaneous,
                    [this, slotPtr](wgpu::MapAsyncStatus mapStatus, wgpu::StringView message) {
                        if (mapStatus != wgpu::MapAsyncStatus::Success) {
                            status = "WebGPU sensor readback failed: " + stringView(message);
                            slotPtr->gpu = false;
                        }
                        slotPtr->ready.store(true, std::memory_order_release);
                    });
            return static_cast<int>((slot.generation << 2u) | slotIndex);
        }

        bool scanReady(int handle) const {
            if (handle < 0) return false;
            const auto slotIndex = static_cast<std::uint32_t>(handle) & 3u;
            const auto generation = static_cast<std::uint32_t>(handle) >> 2u;
            const auto& slot = scanSlots[slotIndex];
            return slot.occupied && slot.generation == generation &&
                   slot.ready.load(std::memory_order_acquire);
        }

        bool collectScan(int handle, std::vector<LidarReturn>& results,
                         std::vector<LidarReturn>* cleanResults) {
            if (!scanReady(handle)) return false;
            auto& slot = scanSlots[static_cast<std::uint32_t>(handle) & 3u];
            results.assign(slot.resultCount, miss());
            if (slot.gpu && slot.resultCount) {
                const auto bytes = static_cast<std::size_t>(slot.resultCount) * sizeof(GpuHit);
                const auto* hits = static_cast<const GpuHit*>(slot.readbackBuffer.GetConstMappedRange(0, bytes));
                if (hits) {
                    for (std::uint32_t i = 0; i < slot.resultCount; ++i) {
                        const auto& hit = hits[i];
                        auto& result = results[i];
                        result.position.set(hit.px, hit.py, hit.pz);
                        result.normal.set(hit.nx, hit.ny, hit.nz);
                        result.distance = hit.distance;
                        result.intensity = hit.returnNo ? 1.f : 0.f;
                        result.hitInstanceId = hit.instanceId;
                        result.returnNo = hit.returnNo;
                        result.returnKind = hit.returnKind;
                    }
                }
                slot.readbackBuffer.Unmap();
            }
            if (cleanResults) *cleanResults = results;
            slot.bindGroup = nullptr;
            slot.rayBuffer = nullptr;
            slot.outputBuffer = nullptr;
            slot.readbackBuffer = nullptr;
            slot.infoBuffer = nullptr;
            slot.resultCount = 0;
            slot.gpu = false;
            slot.ready.store(false, std::memory_order_release);
            slot.occupied = false;
            return true;
        }

        static LidarReturn miss() {
            LidarReturn result{};
            result.hitInstanceId = -1;
            return result;
        }
    };

    WebGPURenderer::WebGPURenderer(Canvas& canvas): pimpl_(std::make_unique<Impl>(canvas)) {}
    WebGPURenderer::~WebGPURenderer() { dispose(); }

    void WebGPURenderer::render(Object3D& scene, Camera& camera) { pimpl_->render(scene, camera); }
    WindowSize WebGPURenderer::size() const { return pimpl_->logicalSize; }
    void WebGPURenderer::setSize(const std::pair<int, int>& size) {
        pimpl_->canvas.setSize(size);
        pimpl_->logicalSize = WindowSize(size.first, size.second);
        pimpl_->configureSurface();
    }
    float WebGPURenderer::getTargetPixelRatio() const { return pimpl_->pixelRatio; }
    void WebGPURenderer::setPixelRatio(float value) {
        pimpl_->pixelRatio = std::max(0.25f, value);
        pimpl_->configureSurface();
    }
    void WebGPURenderer::setViewport(const Vector4& v) { pimpl_->viewport = v; }
    void WebGPURenderer::setViewport(int x, int y, int width, int height) {
        pimpl_->viewport.set(static_cast<float>(x), static_cast<float>(y),
                             static_cast<float>(width), static_cast<float>(height));
    }
    void WebGPURenderer::setScissor(const Vector4& v) { pimpl_->scissor = v; }
    void WebGPURenderer::setScissor(int x, int y, int width, int height) {
        pimpl_->scissor.set(static_cast<float>(x), static_cast<float>(y),
                            static_cast<float>(width), static_cast<float>(height));
    }
    void WebGPURenderer::setScissorTest(bool enabled) { pimpl_->scissorEnabled = enabled; }
    void WebGPURenderer::setClearColor(const Color& color, float alpha) {
        pimpl_->clearColor.copy(color);
        pimpl_->clearAlpha = alpha;
    }
    void WebGPURenderer::getClearColor(Color& target) const { target.copy(pimpl_->clearColor); }
    void WebGPURenderer::setClearAlpha(float alpha) { pimpl_->clearAlpha = alpha; }
    float WebGPURenderer::getClearAlpha() const { return pimpl_->clearAlpha; }
    void WebGPURenderer::clear(bool color, bool depth, bool) {
        pimpl_->clearColorPending |= color;
        pimpl_->clearDepthPending |= depth;
    }
    RenderTarget* WebGPURenderer::getRenderTarget() { return nullptr; }
    void WebGPURenderer::setRenderTarget(RenderTarget* renderTarget, int, int) {
        if (renderTarget) throw std::invalid_argument("WebGPURenderer: render targets are not implemented yet");
    }
    std::vector<unsigned char> WebGPURenderer::readRGBPixels() { return pimpl_->readPixels(); }
    void WebGPURenderer::writeFramebuffer(const std::filesystem::path& filename) {
        auto pixels = readRGBPixels();
        if (pixels.empty()) throw std::runtime_error("WebGPURenderer: no frame is available for capture");
        if (!filename.parent_path().empty()) std::filesystem::create_directories(filename.parent_path());
        const auto ext = filename.extension().string();
        int success = 0;
        if (ext == ".png") {
            success = stbi_write_png(filename.string().c_str(), pimpl_->pixelWidth, pimpl_->pixelHeight,
                                     3, pixels.data(), pimpl_->pixelWidth * 3);
        } else if (ext == ".jpg" || ext == ".jpeg") {
            success = stbi_write_jpg(filename.string().c_str(), pimpl_->pixelWidth, pimpl_->pixelHeight,
                                     3, pixels.data(), 95);
        } else if (ext == ".bmp") {
            success = stbi_write_bmp(filename.string().c_str(), pimpl_->pixelWidth, pimpl_->pixelHeight,
                                     3, pixels.data());
        } else {
            throw std::invalid_argument("WebGPURenderer: capture extension must be .png, .jpg or .bmp");
        }
        if (!success) throw std::runtime_error("WebGPURenderer: failed to encode " + filename.string());
    }

    void WebGPURenderer::scanLidar(const std::vector<LidarBeam>& beams,
                                    std::vector<LidarReturn>& results, const LidarParams& params,
                                    std::vector<LidarReturn>* cleanResults) {
        const int handle = scanLidarBegin(beams, params);
        while (!scanLidarReady(handle)) emscripten_sleep(0);
        scanLidarCollect(handle, results, cleanResults);
    }
    int WebGPURenderer::scanLidarBegin(const std::vector<LidarBeam>& beams, const LidarParams& params) {
        return pimpl_->beginScan(beams, params);
    }
    bool WebGPURenderer::scanLidarReady(int handle) const {
        return pimpl_->scanReady(handle);
    }
    bool WebGPURenderer::scanLidarCollect(int handle, std::vector<LidarReturn>& results,
                                          std::vector<LidarReturn>* cleanResults) {
        return pimpl_->collectScan(handle, results, cleanResults);
    }
    void WebGPURenderer::setObjectInstanceId(const Object3D& object, std::uint32_t instanceId) {
        pimpl_->instanceIds[&object] = instanceId;
    }
    void WebGPURenderer::setRenderScale(float scale) {
        pimpl_->scale = std::clamp(scale, 0.35f, 1.f);
        pimpl_->configureSurface();
    }
    float WebGPURenderer::renderScale() const { return pimpl_->scale; }
    const std::string& WebGPURenderer::statusMessage() const { return pimpl_->status; }
    bool WebGPURenderer::deviceLost() const { return pimpl_->lost; }
    void WebGPURenderer::dispose() {
        if (!pimpl_ || pimpl_->disposed) return;
        pimpl_->disposed = true;
        if (pimpl_->device) pimpl_->device.Destroy();
    }

}// namespace threepp
