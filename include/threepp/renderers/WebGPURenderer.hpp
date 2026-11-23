// Browser WebGPU renderer backed by Emdawnwebgpu.

#ifndef THREEPP_WEBGPURENDERER_HPP
#define THREEPP_WEBGPURENDERER_HPP

#include "threepp/helpers/SensorRayTracer.hpp"
#include "threepp/renderers/Renderer.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace threepp {

    /**
     * WebGPU renderer for the Emscripten target.
     *
     * Forward HDR rendering: the scene is shaded into an RGBA16Float target at
     * the internal resolution (output size * pixel ratio * render scale), then
     * a present pass applies toneMapping, toneMappingExposure and the
     * outputColorSpace encode into the canvas. Materials follow the three.js
     * metallic-roughness model (MeshStandardMaterial, MeshPhysicalMaterial) or
     * are unlit (MeshBasicMaterial); see doc/webgpu.md for the supported subset.
     *
     * The public header deliberately does not expose Dawn types. Consumers only
     * need Emdawnwebgpu on the final link line; all WebGPU handles and pipelines
     * are owned by the implementation object.
     */
    class WebGPURenderer final: public Renderer, public SensorRayTracer {

    public:
        /** RGB rows, top row first, of an image width x height. */
        using CaptureCallback = std::function<void(std::vector<unsigned char> rgb, int width, int height)>;

        explicit WebGPURenderer(Canvas& canvas);
        ~WebGPURenderer() override;

        WebGPURenderer(const WebGPURenderer&) = delete;
        WebGPURenderer& operator=(const WebGPURenderer&) = delete;

        void render(Object3D& scene, Camera& camera) override;

        [[nodiscard]] WindowSize size() const override;
        void setSize(const std::pair<int, int>& size) override;
        [[nodiscard]] float getTargetPixelRatio() const override;
        void setPixelRatio(float value) override;

        void setViewport(const Vector4& v) override;
        void setViewport(int x, int y, int width, int height) override;
        void setScissor(const Vector4& v) override;
        void setScissor(int x, int y, int width, int height) override;
        void setScissorTest(bool enabled) override;

        void setClearColor(const Color& color, float alpha = 1.f) override;
        void getClearColor(Color& target) const override;
        void setClearAlpha(float alpha) override;
        [[nodiscard]] float getClearAlpha() const override;
        void clear(bool color = true, bool depth = true, bool stencil = true) override;

        RenderTarget* getRenderTarget() override;
        void setRenderTarget(RenderTarget* renderTarget, int activeCubeFace = 0,
                             int activeMipmapLevel = 0) override;

        /**
         * The last presented image (tone-mapped, what the canvas shows), RGB,
         * top row first, outputSize() pixels. Blocks through ASYNCIFY until
         * the GPU has copied it; captureAsync() does not block.
         */
        [[nodiscard]] std::vector<unsigned char> readRGBPixels() override;
        void writeFramebuffer(const std::filesystem::path& filename) override;

        /**
         * Copies the image the next render() presents and hands it to callback
         * once the GPU readback completes, on a later frame. The callback gets
         * an empty vector if the readback fails (for example on a device loss).
         */
        void captureAsync(CaptureCallback callback);

        void scanLidar(const std::vector<LidarBeam>& beams,
                       std::vector<LidarReturn>& results,
                       const LidarParams& params = {},
                       std::vector<LidarReturn>* cleanResults = nullptr) override;
        [[nodiscard]] int scanLidarBegin(const std::vector<LidarBeam>& beams,
                                         const LidarParams& params = {}) override;
        [[nodiscard]] bool scanLidarReady(int handle) const override;
        bool scanLidarCollect(int handle, std::vector<LidarReturn>& results,
                              std::vector<LidarReturn>* cleanResults = nullptr) override;
        void setObjectInstanceId(const Object3D& object, std::uint32_t instanceId) override;

        /** Internal-resolution multiplier (0.35 .. 1.0) on top of the pixel ratio. */
        void setRenderScale(float scale);
        [[nodiscard]] float renderScale() const;

        /** Size of the presented image in pixels (the canvas backing store). */
        [[nodiscard]] WindowSize outputSize() const;
        /** Size of the HDR scene target: outputSize * pixel ratio * render scale. */
        [[nodiscard]] WindowSize internalSize() const;

        /** What the renderer holds on the GPU, and what the last render() drew. */
        struct Info {
            std::size_t geometries = 0;      // cached geometry buffers
            std::size_t textures = 0;        // cached textures
            std::size_t drawCalls = 0;       // draws recorded by the last render()
            std::size_t sensorGeometries = 0;// geometries with a sensor BVH
            std::uint64_t sensorArenaBytes = 0;// sensor BVH storage on the GPU
        };
        [[nodiscard]] Info info() const;

        /** Last initialization, validation or device-loss diagnostic. */
        [[nodiscard]] const std::string& statusMessage() const;
        /** True while the device is lost and not (yet) re-created. */
        [[nodiscard]] bool deviceLost() const;

        void dispose() override;

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp

#endif// THREEPP_WEBGPURENDERER_HPP
