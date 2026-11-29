#include "WebGPUContext.hpp"

#include <emscripten.h>

#include <algorithm>
#include <sstream>

namespace threepp::webgpu {

    namespace {

        // 512 MiB is what the Ålesund sensor scene asks for; the arena grows
        // toward it as terrain tiles stream in (WebGPUSensors).
        constexpr std::uint64_t kStorageTarget = 512ull << 20u;

        EM_JS(int, browserHasWebGPU, (), {
            return (typeof navigator !== 'undefined' && navigator.gpu) ? 1 : 0;
        });

        std::string mib(std::uint64_t bytes) {
            std::ostringstream out;
            out << (bytes >> 20u) << " MiB";
            return out.str();
        }

        const char* errorKind(wgpu::ErrorType type) {
            switch (type) {
                case wgpu::ErrorType::Validation: return "validation";
                case wgpu::ErrorType::OutOfMemory: return "out of memory";
                case wgpu::ErrorType::Internal: return "internal";
                default: return "unknown";
            }
        }

        const char* lossReason(wgpu::DeviceLostReason reason) {
            switch (reason) {
                case wgpu::DeviceLostReason::Destroyed: return "destroyed";
                case wgpu::DeviceLostReason::FailedCreation: return "failed creation";
                case wgpu::DeviceLostReason::CallbackCancelled: return "callback cancelled";
                default: return "unknown";
            }
        }

        // Every report starts with "WebGPU validation error" whatever the error
        // type: the browser test harness fails a page on that prefix, and an
        // out-of-memory or internal error must fail it just the same.
        void recordError(DeviceState& state, const std::string& text) {
            ++state.errorCount;
            if (state.firstError.empty()) state.firstError = text;
            std::cerr << text << '\n';
        }

        void onUncapturedError(const wgpu::Device&, wgpu::ErrorType type, wgpu::StringView message,
                               DeviceState* state) {
            if (state->lost || state->disposing) return;
            recordError(*state, std::string("WebGPU validation error (") + errorKind(type) + "): " +
                                        toString(message));
        }

    }// namespace

    const std::vector<LimitRequirement>& requiredLimits() {
        // The sensor tracer binds the whole BVH arena as one storage buffer, and
        // the Ålesund scene needs more than the 128 MiB WebGPU guarantees.
        static const std::vector<LimitRequirement> table{
                {"maxStorageBufferBindingSize", 192ull << 20u, &wgpu::Limits::maxStorageBufferBindingSize},
        };
        return table;
    }

    Context::~Context() {
        destroy();
    }

    std::string Context::create(bool presentToCanvas) {
        if (!browserHasWebGPU()) {
            return "WebGPU unavailable: this browser does not expose navigator.gpu. Use a current "
                   "Chrome or Edge on the desktop, and open the page from https:// or http://localhost.";
        }
        state_ = std::make_shared<DeviceState>();
        device = nullptr;
        queue = nullptr;
        adapter = nullptr;

        instance = wgpu::CreateInstance();
        if (!instance) return "WebGPU: could not create an instance";

        bool done = false;
        wgpu::RequestAdapterStatus adapterStatus = wgpu::RequestAdapterStatus::Error;
        std::string adapterMessage;
        wgpu::RequestAdapterOptions options{};
        options.powerPreference = wgpu::PowerPreference::HighPerformance;
        instance.RequestAdapter(&options, wgpu::CallbackMode::AllowSpontaneous,
                                [&](wgpu::RequestAdapterStatus status, wgpu::Adapter value, wgpu::StringView message) {
                                    adapterStatus = status;
                                    adapter = std::move(value);
                                    adapterMessage = toString(message);
                                    done = true;
                                });
        while (!done) emscripten_sleep(1);
        if (adapterStatus != wgpu::RequestAdapterStatus::Success || !adapter) {
            return "WebGPU adapter unavailable: navigator.gpu.requestAdapter() found no GPU" +
                   (adapterMessage.empty() ? std::string{} : " (" + adapterMessage + ")") +
                   ". Check chrome://gpu: WebGPU may be blocklisted or hardware acceleration disabled.";
        }

        wgpu::AdapterInfo info{};
        adapter.GetInfo(&info);
        adapterName = toString(info.description);
        if (adapterName.empty()) adapterName = toString(info.vendor) + " " + toString(info.architecture);

        wgpu::Limits supported{};
        adapter.GetLimits(&supported);
        std::vector<std::string> missing;
        for (const auto& requirement: requiredLimits()) {
            const auto available = supported.*(requirement.field);
            if (available < requirement.minimum) {
                missing.push_back(std::string(requirement.name) + " " + mib(available) + " (needs " +
                                  mib(requirement.minimum) + ")");
            }
        }
        if (!missing.empty()) {
            std::string list;
            for (const auto& entry: missing) list += (list.empty() ? "" : ", ") + entry;
            return "WebGPU adapter limits are below what the renderer requires: " + list;
        }

        wgpu::Limits required{};
        required.maxStorageBufferBindingSize = std::min(supported.maxStorageBufferBindingSize, kStorageTarget);
        required.maxBufferSize = std::min(supported.maxBufferSize, kStorageTarget);

        wgpu::DeviceDescriptor descriptor{};
        descriptor.label = "threepp WebGPU device";
        descriptor.requiredLimits = &required;
        descriptor.SetUncapturedErrorCallback(onUncapturedError, state_.get());
        // The lambda keeps the state alive until the loss settles; that can be
        // after this Context has been destroyed.
        descriptor.SetDeviceLostCallback(
                wgpu::CallbackMode::AllowSpontaneous,
                [state = state_](const wgpu::Device&, wgpu::DeviceLostReason reason, wgpu::StringView message) {
                    if (state->disposing || reason == wgpu::DeviceLostReason::CallbackCancelled) return;
                    state->lost = true;
                    state->lostMessage = std::string(lossReason(reason)) + ": " + toString(message);
                    std::cerr << "WebGPU device lost (" << state->lostMessage << ")\n";
                });

        done = false;
        wgpu::RequestDeviceStatus deviceStatus = wgpu::RequestDeviceStatus::Error;
        std::string deviceMessage;
        adapter.RequestDevice(&descriptor, wgpu::CallbackMode::AllowSpontaneous,
                              [&](wgpu::RequestDeviceStatus status, wgpu::Device value, wgpu::StringView message) {
                                  deviceStatus = status;
                                  device = std::move(value);
                                  deviceMessage = toString(message);
                                  done = true;
                              });
        while (!done) emscripten_sleep(1);
        if (deviceStatus != wgpu::RequestDeviceStatus::Success || !device) {
            return "WebGPU device unavailable" + (deviceMessage.empty() ? std::string{} : ": " + deviceMessage);
        }
        device.GetLimits(&limits);
        queue = device.GetQueue();

        presenting = presentToCanvas;
        surfaceFormat = wgpu::TextureFormat::RGBA8Unorm;
        if (presentToCanvas) {
            wgpu::EmscriptenSurfaceSourceCanvasHTMLSelector canvasSource{};
            canvasSource.selector = "#canvas";
            wgpu::SurfaceDescriptor surfaceDescriptor{};
            surfaceDescriptor.label = "threepp canvas surface";
            surfaceDescriptor.nextInChain = &canvasSource;
            surface = instance.CreateSurface(&surfaceDescriptor);
            if (!surface) return "WebGPU: could not bind the #canvas element";
            wgpu::SurfaceCapabilities capabilities{};
            surface.GetCapabilities(adapter, &capabilities);
            if (capabilities.formatCount == 0) return "WebGPU: the canvas offers no texture format";
            // The first format is navigator.gpu.getPreferredCanvasFormat():
            // bgra8unorm on most desktops, rgba8unorm on others. Using it
            // avoids a conversion copy inside the browser.
            surfaceFormat = capabilities.formats[0];
            alphaMode = wgpu::CompositeAlphaMode::Opaque;
            for (std::size_t i = 0; i < capabilities.alphaModeCount; ++i) {
                if (capabilities.alphaModes[i] == wgpu::CompositeAlphaMode::Premultiplied) {
                    alphaMode = wgpu::CompositeAlphaMode::Premultiplied;
                }
            }
        } else {
            surface = nullptr;
        }
        ++generation;
        return {};
    }

    void Context::destroy() {
        if (!device) return;
        state_->disposing = true;
        if (surface && presenting) surface.Unconfigure();
        device.Destroy();
        device = nullptr;
        queue = nullptr;
    }

    void Context::simulateLoss() {
        if (device) device.Destroy();
    }

    wgpu::ShaderModule Context::createShader(const char* label, std::initializer_list<ShaderPart> parts) const {
        struct Segment {
            std::string file;
            std::uint64_t firstLine;
        };
        std::string code;
        std::vector<Segment> segments;
        for (const auto& part: parts) {
            segments.push_back({part.file, 1u + static_cast<std::uint64_t>(std::count(code.begin(), code.end(), '\n'))});
            code += part.code;
            if (!code.empty() && code.back() != '\n') code += '\n';
        }
        wgpu::ShaderSourceWGSL wgsl{};
        wgsl.code = code.c_str();
        wgpu::ShaderModuleDescriptor descriptor{};
        descriptor.label = label;
        descriptor.nextInChain = &wgsl;
        pushScope();
        auto module = device.CreateShaderModule(&descriptor);
        popScope(std::string("shader module ") + label);

        // Tint's messages name lines of the concatenated source; map each one
        // back to the .wgsl file and line it came from.
        module.GetCompilationInfo(
                wgpu::CallbackMode::AllowSpontaneous,
                [label = std::string(label), segments, state = state_](wgpu::CompilationInfoRequestStatus status,
                                                                       const wgpu::CompilationInfo* info) {
                    if (status != wgpu::CompilationInfoRequestStatus::Success || !info) return;
                    for (std::size_t i = 0; i < info->messageCount; ++i) {
                        const auto& message = info->messages[i];
                        std::string where = label;
                        for (auto it = segments.rbegin(); it != segments.rend(); ++it) {
                            if (message.lineNum >= it->firstLine) {
                                where = it->file + ":" + std::to_string(message.lineNum - it->firstLine + 1) +
                                        ":" + std::to_string(message.linePos);
                                break;
                            }
                        }
                        const auto text = toString(message.message);
                        if (message.type == wgpu::CompilationMessageType::Error) {
                            recordError(*state, "WebGPU validation error (WGSL) at " + where + ": " + text);
                        } else {
                            std::cerr << "WGSL "
                                      << (message.type == wgpu::CompilationMessageType::Warning ? "warning" : "note")
                                      << " at " << where << ": " << text << '\n';
                        }
                    }
                });
        return module;
    }

    void Context::pushScope() const {
        device.PushErrorScope(wgpu::ErrorFilter::Validation);
    }

    void Context::popScope(const std::string& label) const {
        device.PopErrorScope(wgpu::CallbackMode::AllowSpontaneous,
                             [label, state = state_](wgpu::PopErrorScopeStatus status, wgpu::ErrorType type,
                                                     wgpu::StringView message) {
                                 if (status != wgpu::PopErrorScopeStatus::Success ||
                                     type == wgpu::ErrorType::NoError || state->lost || state->disposing) {
                                     return;
                                 }
                                 recordError(*state, "WebGPU validation error in " + label + ": " + toString(message));
                             });
    }

    void Context::configureSurface(std::uint32_t width, std::uint32_t height) const {
        if (!surface || !presenting) return;
        wgpu::SurfaceConfiguration config{};
        config.device = device;
        config.format = surfaceFormat;
        // CopyDst: the frame is resolved into an output texture of our own
        // (which capture reads) and copied onto the canvas texture.
        config.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopyDst;
        config.width = width;
        config.height = height;
        config.alphaMode = alphaMode;
        // Browsers present on requestAnimationFrame; Fifo is the only mode
        // Emdawnwebgpu accepts.
        config.presentMode = wgpu::PresentMode::Fifo;
        surface.Configure(&config);
    }

}// namespace threepp::webgpu
