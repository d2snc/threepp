// Browser WebGPU renderer backed by EmdawnWebGPU.

#ifndef THREEPP_WEBGPURENDERER_HPP
#define THREEPP_WEBGPURENDERER_HPP

#include "threepp/helpers/SensorRayTracer.hpp"
#include "threepp/renderers/Renderer.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace threepp {

    /**
     * WebGPU renderer for the Emscripten target.
     *
     * The public header deliberately does not expose Dawn types. Consumers only
     * need EmdawnWebGPU on the final link line; all WebGPU handles and pipelines
     * are owned by the implementation object.
     */
    class WebGPURenderer final: public Renderer, public SensorRayTracer {

    public:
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

        [[nodiscard]] std::vector<unsigned char> readRGBPixels() override;
        void writeFramebuffer(const std::filesystem::path& filename) override;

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

        /** Current internal-resolution multiplier (0.35 .. 1.0). */
        void setRenderScale(float scale);
        [[nodiscard]] float renderScale() const;

        /** Last initialization, validation or device-loss diagnostic. */
        [[nodiscard]] const std::string& statusMessage() const;
        [[nodiscard]] bool deviceLost() const;

        void dispose() override;

    private:
        struct Impl;
        std::unique_ptr<Impl> pimpl_;
    };

}// namespace threepp

#endif// THREEPP_WEBGPURENDERER_HPP
