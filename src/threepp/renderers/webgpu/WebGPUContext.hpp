// Instance, adapter, device, queue and canvas surface of the WebGPU backend,
// plus the device callbacks and the diagnostics around shader and pipeline
// creation.

#ifndef THREEPP_WEBGPU_CONTEXT_HPP
#define THREEPP_WEBGPU_CONTEXT_HPP

#include "WebGPUCommon.hpp"

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

namespace threepp::webgpu {

    // What the device callbacks write. Held by shared_ptr: device.lost settles
    // asynchronously, possibly after the renderer that created the device is
    // gone, and the callback still needs somewhere valid to write.
    struct DeviceState {
        bool lost = false;     // lost for a reason other than our own dispose()
        bool disposing = false;// dispose() destroyed the device on purpose
        std::string lostMessage;
        std::string firstError;// first validation error since the device was created
        unsigned errorCount = 0;
    };

    // One file of a shader module. WGSL has no #include, so a module is the
    // concatenation of its parts; compilation messages are mapped back to the
    // part and line they came from.
    struct ShaderPart {
        const char* file;
        const char* code;
    };

    // A limit the backend needs above the WebGPU default. webgpu_shell.html
    // checks the same table before the module starts, so a page can say which
    // limit is missing before it downloads and starts the module; keep the two
    // in step.
    struct LimitRequirement {
        const char* name;
        std::uint64_t minimum;
        std::uint64_t wgpu::Limits::* field;
    };

    [[nodiscard]] const std::vector<LimitRequirement>& requiredLimits();

    class Context {

    public:
        Context() = default;
        Context(const Context&) = delete;
        Context& operator=(const Context&) = delete;
        ~Context();

        // Instance, adapter, device and, when presentToCanvas, the #canvas
        // surface. Blocks through ASYNCIFY until the browser answers. Returns
        // an empty string, or a message meant for the user (no WebGPU, no
        // adapter, which limits are too small).
        //
        // It returns rather than throws because a C++ exception raised after an
        // ASYNCIFY sleep escapes try blocks entered before the sleep (seen with
        // Emscripten 5.0.6: the WebGPURenderer constructor's catch never ran,
        // and the page showed nothing).
        [[nodiscard]] std::string create(bool presentToCanvas);

        // Destroys the device as our own disposal: the loss it triggers is not
        // reported as a device loss.
        void destroy();

        // Destroys the device the way a driver reset would: the loss callback
        // sees a loss it did not ask for. The JS test hook calls this.
        void simulateLoss();

        [[nodiscard]] bool valid() const { return device != nullptr; }
        [[nodiscard]] bool lost() const { return state_ && state_->lost; }
        [[nodiscard]] const DeviceState& state() const { return *state_; }

        wgpu::ShaderModule createShader(const char* label, std::initializer_list<ShaderPart> parts) const;

        // An error scope around pipeline creation. Validation errors inside it
        // are reported with the label (and counted as validation errors), not
        // left to the uncaptured-error callback without context.
        void pushScope() const;
        void popScope(const std::string& label) const;

        void configureSurface(std::uint32_t width, std::uint32_t height) const;

        wgpu::Instance instance;
        wgpu::Adapter adapter;
        wgpu::Device device;
        wgpu::Queue queue;
        wgpu::Surface surface;
        wgpu::TextureFormat surfaceFormat = wgpu::TextureFormat::RGBA8Unorm;
        // Premultiplied where the canvas supports it, so a clear alpha below 1
        // shows the page behind the canvas; present.wgsl writes premultiplied.
        wgpu::CompositeAlphaMode alphaMode = wgpu::CompositeAlphaMode::Opaque;
        bool presenting = false;
        wgpu::Limits limits{};
        std::string adapterName;
        // Incremented by every successful create(); caches compare it to drop
        // objects that belong to a previous device.
        unsigned generation = 0;

    private:
        std::shared_ptr<DeviceState> state_ = std::make_shared<DeviceState>();
    };

}// namespace threepp::webgpu

#endif// THREEPP_WEBGPU_CONTEXT_HPP
