#include "threepp/renderers/WebGPURenderer.hpp"

#if !defined(__EMSCRIPTEN__)
#error "WebGPURenderer is a browser-only Emscripten backend"
#endif

#include "WebGPUContext.hpp"
#include "WebGPUEnvironment.hpp"
#include "WebGPUFrame.hpp"
#include "WebGPUPipelines.hpp"
#include "WebGPUResources.hpp"
#include "WebGPUSensors.hpp"
#include "WebGPUUniforms.hpp"

#include "threepp/cameras/Camera.hpp"
#include "threepp/core/Object3D.hpp"
#include "threepp/scenes/Scene.hpp"

#include "stb_image_write.h"

#include <emscripten.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>

namespace threepp {

    namespace {

        EM_JS(int, offscreenRequested, (), {
            const value = new URLSearchParams(location.search).get('offscreen');
            return value !== null && value !== '0' && value !== 'false' ? 1 : 0;
        });

        // webgpu_shell.html shows this in the same overlay it uses for its own
        // checks, so a C++-side failure (adapter, device, limits) reads the
        // same way as a missing navigator.gpu.
        EM_JS(void, reportToShell, (const char* title, const char* detail), {
            const t = UTF8ToString(title);
            const d = UTF8ToString(detail);
            if (typeof window !== 'undefined' && window.threeppShell && window.threeppShell.showError) {
                window.threeppShell.showError(t, d);
            }
        });

        // Test hooks: Module.threeppWebGPU.simulateDeviceLoss() destroys the
        // device the way a driver reset would; the renderer has to notice,
        // report it and recover.
        EM_JS(void, installTestHooks, (), {
            Module['threeppWebGPU'] = {
                simulateDeviceLoss: function() { return _threepp_webgpu_simulate_device_loss() !== 0; },
                status: function() { return UTF8ToString(_threepp_webgpu_status()); },
                deviceLost: function() { return _threepp_webgpu_device_lost() !== 0; },
            };
        });

        std::uint32_t toneMappingCode(ToneMapping mapping) {
            switch (mapping) {
                case ToneMapping::Linear: return 1;
                case ToneMapping::Reinhard: return 2;
                case ToneMapping::Cineon: return 3;
                case ToneMapping::ACESFilmic: return 4;
                case ToneMapping::Neutral: return 6;
                case ToneMapping::AgX: return 7;
                default: return 0;
            }
        }

        bool isBgra(wgpu::TextureFormat format) {
            return format == wgpu::TextureFormat::BGRA8Unorm || format == wgpu::TextureFormat::BGRA8UnormSrgb;
        }

        struct Readback {
            wgpu::Buffer buffer;
            std::uint32_t width = 0;
            std::uint32_t height = 0;
            std::uint32_t bytesPerRow = 0;
            bool bgra = false;

            [[nodiscard]] std::uint64_t bytes() const {
                return static_cast<std::uint64_t>(bytesPerRow) * height;
            }

            [[nodiscard]] std::vector<unsigned char> rgb(const std::uint8_t* mapped) const {
                std::vector<unsigned char> out(static_cast<std::size_t>(width) * height * 3u);
                const int r = bgra ? 2 : 0;
                const int b = bgra ? 0 : 2;
                for (std::uint32_t y = 0; y < height; ++y) {
                    const auto* row = mapped + static_cast<std::size_t>(y) * bytesPerRow;
                    auto* dst = out.data() + static_cast<std::size_t>(y) * width * 3u;
                    for (std::uint32_t x = 0; x < width; ++x) {
                        dst[x * 3u + 0u] = row[x * 4u + r];
                        dst[x * 3u + 1u] = row[x * 4u + 1u];
                        dst[x * 3u + 2u] = row[x * 4u + b];
                    }
                }
                return out;
            }
        };

        // What the JS test hooks reach: the renderer constructed last.
        struct HookTarget {
            virtual void simulateLoss() = 0;
            virtual const char* currentStatus() = 0;
            virtual bool lost() const = 0;
            virtual ~HookTarget() = default;
        };
        HookTarget* hookTarget = nullptr;

    }// namespace

    struct WebGPURenderer::Impl final: HookTarget {
        WebGPURenderer& self;
        Canvas& canvas;

        webgpu::Context context;
        webgpu::Pipelines pipelines;
        webgpu::Resources resources;
        webgpu::Environment environment;
        webgpu::Sensors sensors;
        webgpu::FrameRenderer frame;

        WindowSize logicalSize{1, 1};
        float pixelRatio = 1.f;
        float scale = 1.f;
        std::optional<Vector4> viewport;// logical pixels, GL convention (y from the bottom); empty = full
        std::optional<Vector4> scissor;
        bool scissorEnabled = false;
        Color clearColor{0x000000};
        float clearAlpha = 1.f;
        bool clearColorPending = true;
        bool clearDepthPending = true;
        mutable std::string status{"initializing WebGPU"};
        std::string readyStatus;
        bool disposed = false;
        bool offscreen = false;
        bool recoveryFailed = false;
        unsigned recoveries = 0;
        std::uint64_t lastRecoveryFrame = 0;
        std::uint64_t frameNumber = 0;

        std::uint32_t outputWidth = 0, outputHeight = 0;
        std::uint32_t internalWidth = 0, internalHeight = 0;
        unsigned targetGeneration = ~0u;
        wgpu::Texture sceneColor, sceneDepth, output;
        wgpu::TextureView sceneColorView, sceneDepthView, outputView;
        wgpu::Buffer presentBuffer;
        wgpu::BindGroup presentBindGroup;
        wgpu::Sampler presentSampler;
        bool hasFrame = false;
        std::vector<CaptureCallback> pendingCaptures;
        std::shared_ptr<int> alive = std::make_shared<int>(0);

        Impl(WebGPURenderer& self, Canvas& canvas): self(self), canvas(canvas) {
            canvas.initWindow(GraphicsAPI::WebGPU);
            logicalSize = canvas.size();
            offscreen = offscreenRequested() != 0;
            hookTarget = this;
            installTestHooks();
            // Reported before the throw: the throw happens after ASYNCIFY
            // sleeps and may not reach a catch block (see Context::create).
            if (const auto error = initializeDevice(); !error.empty()) {
                status = error;
                reportToShell("WebGPU could not start", error.c_str());
                std::cerr << "threepp WebGPU: " << error << '\n';
                if (hookTarget == this) hookTarget = nullptr;
                throw std::runtime_error(error);
            }
        }

        ~Impl() override {
            if (hookTarget == this) hookTarget = nullptr;
        }

        void simulateLoss() override {
            if (context.valid()) context.simulateLoss();
        }

        const char* currentStatus() override {
            refreshStatus();
            return status.c_str();
        }

        [[nodiscard]] bool lost() const override {
            return context.lost();
        }

        std::string initializeDevice() {
            if (auto error = context.create(!offscreen); !error.empty()) return error;
            pipelines.create(context);
            resources.create(context, pipelines);
            environment.create(context, pipelines, resources);
            sensors.create(context, pipelines);
            frame.create(context, pipelines, resources, environment);

            wgpu::SamplerDescriptor sampler{};
            sampler.label = "threepp present sampler";
            sampler.magFilter = wgpu::FilterMode::Linear;
            sampler.minFilter = wgpu::FilterMode::Linear;
            presentSampler = context.device.CreateSampler(&sampler);
            wgpu::BufferDescriptor buffer{};
            buffer.label = "threepp present parameters";
            buffer.size = sizeof(webgpu::PresentUniforms);
            buffer.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
            presentBuffer = context.device.CreateBuffer(&buffer);
            targetGeneration = ~0u;
            readyStatus = "WebGPU ready (" + context.adapterName + (offscreen ? ", offscreen" : "") + ")";
            status = readyStatus;
            return {};
        }

        void dropDeviceObjects() {
            frame.reset();
            sensors.reset();
            environment.reset();
            resources.reset();
            pipelines.reset();
            sceneColor = sceneDepth = output = nullptr;
            sceneColorView = sceneDepthView = outputView = nullptr;
            presentBuffer = nullptr;
            presentBindGroup = nullptr;
            presentSampler = nullptr;
            outputWidth = outputHeight = internalWidth = internalHeight = 0;
            hasFrame = false;
        }

        // One re-initialisation per loss: a new adapter and device, every cache
        // rebuilt lazily. A device lost again within a few frames of being
        // re-created is not retried: some browser configurations destroy the
        // device on every canvas present (headless Chrome on SwiftShader without
        // a compositor that can import WebGPU textures), and retrying would
        // churn devices forever.
        bool recover() {
            if (recoveryFailed) return false;
            const std::string reason = context.state().lostMessage;
            if (recoveries > 0 && frameNumber - lastRecoveryFrame < 120u) {
                recoveryFailed = true;
                status = "WebGPU device lost again right after being re-created (" + reason +
                         "); giving up. If this browser cannot present WebGPU canvases, add ?offscreen=1 to the URL.";
                reportToShell("WebGPU device lost", status.c_str());
                return false;
            }
            std::cerr << "threepp WebGPU: re-creating the device after a loss (" << reason << ")\n";
            dropDeviceObjects();
            if (const auto error = initializeDevice(); !error.empty()) {
                recoveryFailed = true;
                status = "WebGPU device lost (" + reason + ") and could not be re-created: " + error;
                reportToShell("WebGPU device lost", status.c_str());
                return false;
            }
            ++recoveries;
            lastRecoveryFrame = frameNumber;
            readyStatus = "WebGPU ready (" + context.adapterName + "), recovered from a device loss (" + reason + ")";
            status = readyStatus;
            clearColorPending = clearDepthPending = true;
            return true;
        }

        void refreshStatus() const {
            if (disposed) return;
            if (context.lost() && !recoveryFailed) {
                status = "WebGPU device lost (" + context.state().lostMessage + "), re-creating on the next frame";
            } else if (context.valid() && !context.state().firstError.empty() &&
                       status.rfind("WebGPU validation error", 0) != 0) {
                // The first error is the actionable one: a bad bind group makes
                // the encoder and then the submit invalid too.
                status = context.state().firstError;
            }
        }

        void ensureTargets() {
            const auto size = canvas.size();
            if (size.width() > 0 && size.height() > 0) logicalSize = size;
            const auto maxDimension = std::max(1u, context.limits.maxTextureDimension2D);
            const auto ow = std::clamp(static_cast<std::uint32_t>(std::max(1, logicalSize.width())), 1u, maxDimension);
            const auto oh = std::clamp(static_cast<std::uint32_t>(std::max(1, logicalSize.height())), 1u, maxDimension);
            const auto iw = std::clamp(static_cast<std::uint32_t>(std::lround(static_cast<float>(ow) * pixelRatio * scale)),
                                       1u, maxDimension);
            const auto ih = std::clamp(static_cast<std::uint32_t>(std::lround(static_cast<float>(oh) * pixelRatio * scale)),
                                       1u, maxDimension);
            const bool sameDevice = targetGeneration == context.generation;
            const bool outputChanged = !sameDevice || ow != outputWidth || oh != outputHeight;
            const bool internalChanged = !sameDevice || iw != internalWidth || ih != internalHeight;
            if (!outputChanged && !internalChanged) return;

            if (outputChanged) {
                context.configureSurface(ow, oh);
                wgpu::TextureDescriptor descriptor{};
                descriptor.label = "threepp output image";
                descriptor.size = {ow, oh, 1};
                descriptor.format = context.surfaceFormat;
                descriptor.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc |
                                   wgpu::TextureUsage::TextureBinding;
                output = context.device.CreateTexture(&descriptor);
                outputView = output.CreateView();
                outputWidth = ow;
                outputHeight = oh;
                hasFrame = false;
            }
            if (internalChanged) {
                wgpu::TextureDescriptor color{};
                color.label = "threepp HDR scene colour";
                color.size = {iw, ih, 1};
                color.format = webgpu::kSceneColorFormat;
                color.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::TextureBinding;
                sceneColor = context.device.CreateTexture(&color);
                sceneColorView = sceneColor.CreateView();
                wgpu::TextureDescriptor depth{};
                depth.label = "threepp scene depth";
                depth.size = {iw, ih, 1};
                depth.format = webgpu::kSceneDepthFormat;
                depth.usage = wgpu::TextureUsage::RenderAttachment;
                sceneDepth = context.device.CreateTexture(&depth);
                sceneDepthView = sceneDepth.CreateView();
                internalWidth = iw;
                internalHeight = ih;
                clearColorPending = clearDepthPending = true;

                std::array<wgpu::BindGroupEntry, 3> entries{};
                entries[0].binding = 0;
                entries[0].textureView = sceneColorView;
                entries[1].binding = 1;
                entries[1].sampler = presentSampler;
                entries[2].binding = 2;
                entries[2].buffer = presentBuffer;
                entries[2].size = sizeof(webgpu::PresentUniforms);
                wgpu::BindGroupDescriptor group{};
                group.label = "threepp present bind group";
                group.layout = pipelines.presentLayout;
                group.entryCount = entries.size();
                group.entries = entries.data();
                presentBindGroup = context.device.CreateBindGroup(&group);
            }
            targetGeneration = context.generation;
        }

        // GL convention (origin bottom-left, logical pixels) to the internal
        // target's pixels (origin top-left).
        std::array<float, 4> toInternal(const Vector4& rect) const {
            const float sx = static_cast<float>(internalWidth) / static_cast<float>(std::max(1, logicalSize.width()));
            const float sy = static_cast<float>(internalHeight) / static_cast<float>(std::max(1, logicalSize.height()));
            const float x = std::clamp(rect.x * sx, 0.f, static_cast<float>(internalWidth));
            const float w = std::clamp(rect.z * sx, 0.f, static_cast<float>(internalWidth) - x);
            const float top = static_cast<float>(logicalSize.height()) - rect.y - rect.w;
            const float y = std::clamp(top * sy, 0.f, static_cast<float>(internalHeight));
            const float h = std::clamp(rect.w * sy, 0.f, static_cast<float>(internalHeight) - y);
            return {x, y, w, h};
        }

        Readback encodeReadback(wgpu::CommandEncoder& encoder) const {
            Readback readback;
            readback.width = outputWidth;
            readback.height = outputHeight;
            readback.bytesPerRow = static_cast<std::uint32_t>(webgpu::alignTo(outputWidth * 4u, 256u));
            readback.bgra = isBgra(context.surfaceFormat);
            wgpu::BufferDescriptor descriptor{};
            descriptor.label = "threepp frame readback";
            descriptor.size = readback.bytes();
            descriptor.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead;
            readback.buffer = context.device.CreateBuffer(&descriptor);
            wgpu::TexelCopyTextureInfo source{};
            source.texture = output;
            wgpu::TexelCopyBufferInfo destination{};
            destination.buffer = readback.buffer;
            destination.layout.bytesPerRow = readback.bytesPerRow;
            destination.layout.rowsPerImage = outputHeight;
            const wgpu::Extent3D extent{outputWidth, outputHeight, 1};
            encoder.CopyTextureToBuffer(&source, &destination, &extent);
            return readback;
        }

        void render(Object3D& scene, Camera& camera) {
            if (disposed) return;
            if (context.lost() && !recover()) return;
            if (!context.valid()) return;
            ++frameNumber;

            const auto* asScene = dynamic_cast<Scene*>(&scene);
            if (!asScene || asScene->autoUpdate) scene.updateMatrixWorld();
            camera.updateMatrixWorld();
            sensors.update(scene, frameNumber);
            ensureTargets();

            webgpu::FrameSettings settings;
            settings.internalWidth = internalWidth;
            settings.internalHeight = internalHeight;
            settings.outputWidth = outputWidth;
            settings.outputHeight = outputHeight;
            settings.outputFormat = context.surfaceFormat;
            settings.toneMapping = toneMappingCode(self.toneMapping);
            settings.exposure = self.toneMappingExposure;
            settings.srgbOutput = self.outputColorSpace == ColorSpace::sRGB;
            settings.legacyLights = self.useLegacyLights;
            settings.sortObjects = self.sortObjects;
            frame.collect(scene, camera, settings, frameNumber);
            frame.prepare(frameNumber);

            Color effectiveClear = clearColor;
            const bool backgroundClear = frame.backgroundColor(effectiveClear);
            const bool clearColorNow = (self.autoClear && self.autoClearColor) || clearColorPending || backgroundClear;
            const bool clearDepthNow = (self.autoClear && self.autoClearDepth) || clearDepthPending || backgroundClear;

            webgpu::PresentUniforms present{};
            const float effectiveAlpha = backgroundClear ? 1.f : std::clamp(clearAlpha, 0.f, 1.f);
            present.clearColor = {effectiveClear.r, effectiveClear.g, effectiveClear.b, effectiveAlpha};
            present.mode = {settings.toneMapping, settings.srgbOutput ? 1u : 0u, 0u, 0u};
            present.params = {settings.exposure, 0.f, 0.f, 0.f};
            context.queue.WriteBuffer(presentBuffer, 0, &present, sizeof(present));

            wgpu::CommandEncoderDescriptor encoderDescriptor{};
            encoderDescriptor.label = "threepp frame";
            auto encoder = context.device.CreateCommandEncoder(&encoderDescriptor);

            {
                // The clear writes alpha 0: present.wgsl reads alpha as coverage.
                wgpu::RenderPassColorAttachment color{};
                color.view = sceneColorView;
                color.loadOp = clearColorNow ? wgpu::LoadOp::Clear : wgpu::LoadOp::Load;
                color.storeOp = wgpu::StoreOp::Store;
                color.clearValue = {effectiveClear.r, effectiveClear.g, effectiveClear.b, 0.0};
                wgpu::RenderPassDepthStencilAttachment depth{};
                depth.view = sceneDepthView;
                depth.depthLoadOp = clearDepthNow ? wgpu::LoadOp::Clear : wgpu::LoadOp::Load;
                depth.depthStoreOp = wgpu::StoreOp::Store;
                depth.depthClearValue = 1.f;
                wgpu::RenderPassDescriptor descriptor{};
                descriptor.label = "threepp forward pass";
                descriptor.colorAttachmentCount = 1;
                descriptor.colorAttachments = &color;
                descriptor.depthStencilAttachment = &depth;
                auto pass = encoder.BeginRenderPass(&descriptor);
                if (viewport) {
                    const auto v = toInternal(*viewport);
                    pass.SetViewport(v[0], v[1], std::max(v[2], 1.f), std::max(v[3], 1.f), 0.f, 1.f);
                }
                if (scissorEnabled && scissor) {
                    const auto s = toInternal(*scissor);
                    pass.SetScissorRect(static_cast<std::uint32_t>(s[0]), static_cast<std::uint32_t>(s[1]),
                                        static_cast<std::uint32_t>(s[2]), static_cast<std::uint32_t>(s[3]));
                }
                frame.encodeScene(pass);
                pass.End();
            }
            {
                wgpu::RenderPassColorAttachment color{};
                color.view = outputView;
                color.loadOp = wgpu::LoadOp::Clear;
                color.storeOp = wgpu::StoreOp::Store;
                wgpu::RenderPassDescriptor descriptor{};
                descriptor.label = "threepp present pass";
                descriptor.colorAttachmentCount = 1;
                descriptor.colorAttachments = &color;
                auto pass = encoder.BeginRenderPass(&descriptor);
                pass.SetPipeline(pipelines.present(context.surfaceFormat));
                pass.SetBindGroup(0, presentBindGroup);
                pass.Draw(3);
                pass.End();
            }
            if (frame.hasScreenSprites()) {
                // Screen-space sprites (HUD panels, labels) at output resolution,
                // over the tone-mapped image and without depth, as GLRenderer
                // draws them after the scene.
                wgpu::RenderPassColorAttachment color{};
                color.view = outputView;
                color.loadOp = wgpu::LoadOp::Load;
                color.storeOp = wgpu::StoreOp::Store;
                wgpu::RenderPassDescriptor descriptor{};
                descriptor.label = "threepp screen-space sprites";
                descriptor.colorAttachmentCount = 1;
                descriptor.colorAttachments = &color;
                auto pass = encoder.BeginRenderPass(&descriptor);
                frame.encodeScreen(pass);
                pass.End();
            }
            if (context.presenting) {
                wgpu::SurfaceTexture surfaceTexture{};
                context.surface.GetCurrentTexture(&surfaceTexture);
                const auto ok = [](wgpu::SurfaceGetCurrentTextureStatus value) {
                    return value == wgpu::SurfaceGetCurrentTextureStatus::SuccessOptimal ||
                           value == wgpu::SurfaceGetCurrentTextureStatus::SuccessSuboptimal;
                };
                if (!ok(surfaceTexture.status)) {
                    context.configureSurface(outputWidth, outputHeight);
                    context.surface.GetCurrentTexture(&surfaceTexture);
                }
                if (ok(surfaceTexture.status) && surfaceTexture.texture &&
                    surfaceTexture.texture.GetWidth() == outputWidth &&
                    surfaceTexture.texture.GetHeight() == outputHeight) {
                    wgpu::TexelCopyTextureInfo source{};
                    source.texture = output;
                    wgpu::TexelCopyTextureInfo destination{};
                    destination.texture = surfaceTexture.texture;
                    const wgpu::Extent3D extent{outputWidth, outputHeight, 1};
                    encoder.CopyTextureToTexture(&source, &destination, &extent);
                } else {
                    status = "WebGPU canvas acquisition failed (status " +
                             std::to_string(static_cast<unsigned>(surfaceTexture.status)) + ")";
                }
            }
            std::vector<std::pair<Readback, CaptureCallback>> captures;
            for (auto& callback: pendingCaptures) captures.emplace_back(encodeReadback(encoder), std::move(callback));
            pendingCaptures.clear();

            auto commands = encoder.Finish();
            context.queue.Submit(1, &commands);
            // Browsers present the canvas on requestAnimationFrame;
            // Emdawnwebgpu rejects Surface::Present().
            hasFrame = true;
            clearColorPending = clearDepthPending = false;

            for (auto& [readback, callback]: captures) {
                const auto bytes = readback.bytes();
                auto buffer = readback.buffer;
                buffer.MapAsync(wgpu::MapMode::Read, 0, bytes, wgpu::CallbackMode::AllowSpontaneous,
                                [alive = std::weak_ptr<int>(alive), readback, callback](wgpu::MapAsyncStatus mapStatus,
                                                                                        wgpu::StringView) {
                                    if (alive.expired()) return;
                                    if (mapStatus != wgpu::MapAsyncStatus::Success) {
                                        callback({}, 0, 0);
                                        return;
                                    }
                                    const auto* mapped = static_cast<const std::uint8_t*>(
                                            readback.buffer.GetConstMappedRange(0, readback.bytes()));
                                    auto rgb = mapped ? readback.rgb(mapped) : std::vector<unsigned char>{};
                                    readback.buffer.Unmap();
                                    callback(std::move(rgb), static_cast<int>(readback.width),
                                             static_cast<int>(readback.height));
                                });
            }

            if (frameNumber % 60u == 0u) {
                resources.sweep(frameNumber);
                frame.sweep(frameNumber);
            }
            refreshStatus();
            canvas.showWindow();
        }

        std::vector<unsigned char> readPixels() {
            if (!hasFrame || !context.valid() || context.lost() || !output) return {};
            auto encoder = context.device.CreateCommandEncoder();
            const auto readback = encodeReadback(encoder);
            auto commands = encoder.Finish();
            context.queue.Submit(1, &commands);
            bool done = false;
            auto mapStatus = wgpu::MapAsyncStatus::Error;
            readback.buffer.MapAsync(wgpu::MapMode::Read, 0, readback.bytes(), wgpu::CallbackMode::AllowSpontaneous,
                                     [&](wgpu::MapAsyncStatus value, wgpu::StringView message) {
                                         mapStatus = value;
                                         if (value != wgpu::MapAsyncStatus::Success) {
                                             status = "WebGPU frame readback failed: " + webgpu::toString(message);
                                         }
                                         done = true;
                                     });
            while (!done) emscripten_sleep(1);
            if (mapStatus != wgpu::MapAsyncStatus::Success) return {};
            const auto* mapped = static_cast<const std::uint8_t*>(readback.buffer.GetConstMappedRange(0, readback.bytes()));
            auto rgb = mapped ? readback.rgb(mapped) : std::vector<unsigned char>{};
            readback.buffer.Unmap();
            return rgb;
        }
    };

}// namespace threepp

extern "C" {

EMSCRIPTEN_KEEPALIVE int threepp_webgpu_simulate_device_loss() {
    if (!threepp::hookTarget) return 0;
    threepp::hookTarget->simulateLoss();
    return 1;
}

EMSCRIPTEN_KEEPALIVE const char* threepp_webgpu_status() {
    return threepp::hookTarget ? threepp::hookTarget->currentStatus() : "";
}

EMSCRIPTEN_KEEPALIVE int threepp_webgpu_device_lost() {
    return threepp::hookTarget && threepp::hookTarget->lost() ? 1 : 0;
}

}

namespace threepp {

    WebGPURenderer::WebGPURenderer(Canvas& canvas): pimpl_(std::make_unique<Impl>(*this, canvas)) {}
    WebGPURenderer::~WebGPURenderer() { dispose(); }

    void WebGPURenderer::render(Object3D& scene, Camera& camera) { pimpl_->render(scene, camera); }

    WindowSize WebGPURenderer::size() const { return pimpl_->logicalSize; }

    void WebGPURenderer::setSize(const std::pair<int, int>& size) {
        pimpl_->canvas.setSize(size);
        pimpl_->logicalSize = WindowSize(size.first, size.second);
        // As three.js: setSize resets the viewport to the whole canvas.
        pimpl_->viewport.reset();
    }

    float WebGPURenderer::getTargetPixelRatio() const { return pimpl_->pixelRatio; }

    void WebGPURenderer::setPixelRatio(float value) {
        pimpl_->pixelRatio = std::clamp(value, 0.25f, 4.f);
    }

    void WebGPURenderer::setViewport(const Vector4& v) { pimpl_->viewport = v; }

    void WebGPURenderer::setViewport(int x, int y, int width, int height) {
        pimpl_->viewport = Vector4(static_cast<float>(x), static_cast<float>(y), static_cast<float>(width),
                                   static_cast<float>(height));
    }

    void WebGPURenderer::setScissor(const Vector4& v) { pimpl_->scissor = v; }

    void WebGPURenderer::setScissor(int x, int y, int width, int height) {
        pimpl_->scissor = Vector4(static_cast<float>(x), static_cast<float>(y), static_cast<float>(width),
                                  static_cast<float>(height));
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

    void WebGPURenderer::captureAsync(CaptureCallback callback) {
        if (callback) pimpl_->pendingCaptures.push_back(std::move(callback));
    }

    void WebGPURenderer::writeFramebuffer(const std::filesystem::path& filename) {
        auto pixels = readRGBPixels();
        if (pixels.empty()) throw std::runtime_error("WebGPURenderer: no frame is available for capture");
        if (!filename.parent_path().empty()) std::filesystem::create_directories(filename.parent_path());
        const auto ext = filename.extension().string();
        const auto width = static_cast<int>(pimpl_->outputWidth);
        const auto height = static_cast<int>(pimpl_->outputHeight);
        int success = 0;
        if (ext == ".png") {
            success = stbi_write_png(filename.string().c_str(), width, height, 3, pixels.data(), width * 3);
        } else if (ext == ".jpg" || ext == ".jpeg") {
            success = stbi_write_jpg(filename.string().c_str(), width, height, 3, pixels.data(), 95);
        } else if (ext == ".bmp") {
            success = stbi_write_bmp(filename.string().c_str(), width, height, 3, pixels.data());
        } else {
            throw std::invalid_argument("WebGPURenderer: capture extension must be .png, .jpg or .bmp");
        }
        if (!success) throw std::runtime_error("WebGPURenderer: failed to encode " + filename.string());
    }

    void WebGPURenderer::scanLidar(const std::vector<LidarBeam>& beams, std::vector<LidarReturn>& results,
                                   const LidarParams& params, std::vector<LidarReturn>* cleanResults) {
        const int handle = scanLidarBegin(beams, params);
        while (!scanLidarReady(handle)) emscripten_sleep(0);
        scanLidarCollect(handle, results, cleanResults);
    }

    int WebGPURenderer::scanLidarBegin(const std::vector<LidarBeam>& beams, const LidarParams& params) {
        return pimpl_->sensors.beginScan(beams, params);
    }

    bool WebGPURenderer::scanLidarReady(int handle) const { return pimpl_->sensors.scanReady(handle); }

    bool WebGPURenderer::scanLidarCollect(int handle, std::vector<LidarReturn>& results,
                                          std::vector<LidarReturn>* cleanResults) {
        return pimpl_->sensors.collectScan(handle, results, cleanResults);
    }

    void WebGPURenderer::setObjectInstanceId(const Object3D& object, std::uint32_t instanceId) {
        pimpl_->sensors.setObjectInstanceId(object, instanceId);
    }

    void WebGPURenderer::setRenderScale(float scale) { pimpl_->scale = std::clamp(scale, 0.35f, 1.f); }
    float WebGPURenderer::renderScale() const { return pimpl_->scale; }

    WindowSize WebGPURenderer::outputSize() const {
        return {static_cast<int>(pimpl_->outputWidth), static_cast<int>(pimpl_->outputHeight)};
    }

    WindowSize WebGPURenderer::internalSize() const {
        return {static_cast<int>(pimpl_->internalWidth), static_cast<int>(pimpl_->internalHeight)};
    }

    WebGPURenderer::Info WebGPURenderer::info() const {
        Info info;
        info.geometries = pimpl_->resources.geometryCount();
        info.textures = pimpl_->resources.textureCount();
        info.drawCalls = pimpl_->frame.drawCount();
        const auto sensors = pimpl_->sensors.stats();
        info.sensorGeometries = sensors.geometries;
        info.sensorArenaBytes = (static_cast<std::uint64_t>(sensors.arenaNodes) + sensors.arenaTriangles) * 48u;
        return info;
    }

    const std::string& WebGPURenderer::statusMessage() const {
        pimpl_->refreshStatus();
        return pimpl_->status;
    }

    bool WebGPURenderer::deviceLost() const { return pimpl_->context.lost(); }

    void WebGPURenderer::dispose() {
        if (!pimpl_ || pimpl_->disposed) return;
        pimpl_->disposed = true;
        pimpl_->pendingCaptures.clear();
        pimpl_->context.destroy();
    }

}// namespace threepp
