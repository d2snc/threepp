// Browser WebGPU renderer backed by Emdawnwebgpu.

#ifndef THREEPP_WEBGPURENDERER_HPP
#define THREEPP_WEBGPURENDERER_HPP

#include "threepp/helpers/SensorRayTracer.hpp"
#include "threepp/math/Color.hpp"
#include "threepp/math/Vector3.hpp"
#include "threepp/renderers/Renderer.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace threepp {

    struct Weather;

    /**
     * Rain as the WebGPU renderer draws it for the camera: the weather's rain
     * cells as a participating medium (a column of falling rain reads as a
     * darker, greyer column against what is behind it), and streaks of drops
     * in a slab that follows the camera. The renderer copies it on setRain().
     *
     * The defaults are the Python USV demo's look (usv_radar_sonar.py,
     * rain_columns() and make_streaks()). update() fills the per-frame part
     * from a Weather, as that demo's weather_frame() does.
     */
    struct WebGPURain {
        static constexpr std::size_t kMaxCells = 8;

        // One rain cell at the current time (RainCell::centreAt), x and z.
        struct Cell {
            float x = 0.f;
            float z = 0.f;
            float radius = 300.f;// Gaussian sigma of the rain rate across the cell (m)
            float top = 1500.f;  // world y the column stands to
            float rainRate = 8.f;// mm/h at the centre
        };

        // --- The medium. Up to kMaxCells cells are drawn; none costs nothing.
        std::vector<Cell> cells;
        // Extinction sigma = sigmaA * R^sigmaB per metre at a rain rate R in
        // mm/h (the lidar-measured fit 0.16 R^0.74 per km).
        float sigmaA = 0.16e-3f;
        float sigmaB = 0.74f;
        float cutRate = 0.05f;// mm/h below which there is no rain, as for the radar
        float topFade = 0.15f;// the top fraction of the column fades out
        Color albedo{0.40f, 0.40f, 0.41f};
        float anisotropy = 0.6f;// Henyey-Greenstein g of the sun's in-scatter
        int mediumSteps = 24;   // march steps per cell along a view ray

        // --- Streaks around the camera. liveCount 0 draws none and costs nothing.
        std::uint32_t capacity = 200000;
        std::uint32_t liveCount = 0;
        Vector3 followCentre;               // usually the camera position
        Vector3 slabOffset{0.f, 6.f, 0.f};  // slab centre relative to followCentre
        Vector3 slabHalfExtent{26.f, 10.f, 26.f};
        Vector3 wind;          // m/s, the drops' horizontal drift
        float fallSpeed = 9.f; // m/s
        float speedSpread = 0.35f;
        Color colorA{0.72f, 0.79f, 0.90f};
        Color colorB{0.60f, 0.67f, 0.78f};
        float size = 0.013f;            // streak half width (m)
        float opacity = 0.30f;
        float brightness = 1.f;         // scales the sky light the drops carry
        float stretchSeconds = 0.024f;  // a streak is the drop's path over this exposure
        float stretchMaxScreen = 0.045f;// ... capped at this fraction of the screen height
        float nearFade = 1.2f;          // m: drops closer to the lens fade out
        float depthFade = 0.5f;         // m: soft against the surfaces behind
        float edgeFade = 2.f;           // m: soft where drops wrap at the slab's sides
        double time = 0;                // s: animates the streaks
        std::uint32_t seed = 20260822;

        /**
         * The weather at `time` around a camera at `camera`: the cells where
         * their velocity has carried them, the wind, the follow centre, and a
         * live streak count of capacity * clamp(rate at the camera / fullRate,
         * 0, 1) (none below cutRate).
         */
        void update(const Weather& weather, double time, const Vector3& camera, float fullRate = 25.f);
    };

    /**
     * WebGPU renderer for the Emscripten target.
     *
     * Forward HDR rendering: the scene is shaded into an RGBA16Float target at
     * the internal resolution (output size * pixel ratio * render scale), with
     * depth and screen motion. A temporal resolve accumulates the jittered
     * frames into a history at the output resolution (anti-aliasing and
     * upscaling in one), then a present pass sharpens it and applies
     * toneMapping, toneMappingExposure and the outputColorSpace encode into
     * the canvas. Materials follow the three.js metallic-roughness model
     * (MeshStandardMaterial, MeshPhysicalMaterial) or are unlit
     * (MeshBasicMaterial); the first shadow-casting DirectionalLight gets
     * cascaded shadow maps. See doc/webgpu.md for the supported subset.
     *
     * The public header deliberately does not expose Dawn types. Consumers only
     * need Emdawnwebgpu on the final link line; all WebGPU handles and pipelines
     * are owned by the implementation object.
     */
    class WebGPURenderer final: public Renderer, public SensorRayTracer {

    public:
        /** RGB rows, top row first, of an image width x height. */
        using CaptureCallback = std::function<void(std::vector<unsigned char> rgb, int width, int height)>;

        /**
         * Cascaded shadow maps of the sun: the first visible DirectionalLight
         * with castShadow, while shadowMap().enabled. Meshes with castShadow
         * cast, meshes with receiveShadow receive. The light's shadow->bias,
         * normalBias (m; 0 = 1.5 texels), radius (PCF texels) and intensity
         * are honoured.
         */
        struct ShadowSettings {
            unsigned cascades = 4;    // 1 .. 4
            unsigned mapSize = 0;     // texels per cascade; 0 = the light's shadow->mapSize.x
            float distance = 600.f;   // m from the camera the cascades cover (at most its far plane)
            float splitLambda = 0.8f; // 0 = uniform splits, 1 = logarithmic
            float cascadeBlend = 0.1f;// fraction of each cascade blended into the next
        };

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

        /**
         * Lets the renderer pick the render scale: it measures the interval
         * between render() calls, averages it over 30 frames, and lowers the
         * scale while the average is above targetMs * 1.1 or raises it while
         * below targetMs * 0.8, then waits another 30 frames. The scale never
         * leaves [0.35, 1.0]. setRenderScale() still sets it directly.
         */
        void setAutoRenderScale(bool enabled, float targetMs = 33.f);
        [[nodiscard]] bool autoRenderScale() const;
        [[nodiscard]] float autoRenderScaleTarget() const;
        /** Frame interval the controller measures, averaged (ms; 0 before two frames). */
        [[nodiscard]] float averageFrameMs() const;
        /**
         * Test hook: a value > 0 replaces the measured interval between
         * render() calls (ms), so the controller can be driven
         * deterministically. 0 measures again.
         */
        void setFrameTimeOverride(float ms);

        /**
         * The temporal resolve: sub-pixel jitter, reprojection through the
         * motion vectors, neighbourhood clipping and upscaling to the output
         * size. On by default. A render() with a viewport, a scissor test or
         * without a clear draws without it (the history needs whole frames).
         */
        void setTemporalAntialiasing(bool enabled);
        [[nodiscard]] bool temporalAntialiasing() const;
        /** Contrast-adaptive sharpening of the resolved image, 0 (off) .. 1. */
        void setSharpness(float sharpness);
        [[nodiscard]] float sharpness() const;
        /**
         * Restarts the temporal history on the next render(), for a camera cut
         * the renderer cannot see (it already restarts on a resize, a render
         * scale change, another camera, or a jump of the camera).
         */
        void resetTemporalHistory();

        /** Pins ocean animation to application time; negative resumes the browser clock. */
        void setSimTime(double seconds);
        [[nodiscard]] double simTime() const;

        void setShadowSettings(const ShadowSettings& settings);
        [[nodiscard]] const ShadowSettings& shadowSettings() const;

        /** The rain drawn from the next render() on (see WebGPURain). */
        void setRain(const WebGPURain& rain);
        [[nodiscard]] const WebGPURain& rain() const;

        /**
         * Called at the end of the output pass, after the screen-space sprites,
         * with the WGPURenderPassEncoder of a pass over the output image
         * (outputFormat(), outputSize(), no depth). ImguiContext draws there.
         */
        void setOverlayCallback(std::function<void(void* renderPassEncoder)> callback);
        /** WGPUDevice of the current device (changes after a device loss). */
        [[nodiscard]] void* nativeDevice() const;
        /** WGPUQueue of the current device. */
        [[nodiscard]] void* nativeQueue() const;
        /** WGPUTextureFormat of the output pass. */
        [[nodiscard]] int outputFormat() const;
        /** Incremented each time a device is created, recoveries included. */
        [[nodiscard]] unsigned deviceGeneration() const;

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
            unsigned shadowCascades = 0;     // cascades the last render() drew (0: no shadows)
            std::size_t shadowDraws = 0;     // caster draws over all cascades
            bool temporal = false;           // the last render() went through the temporal resolve
            std::uint64_t historyResets = 0; // times the temporal history restarted
            std::uint32_t rainCells = 0;     // rain cells the last render() marched
            std::uint32_t rainStreaks = 0;   // streaks the last render() drew
            std::size_t oceans = 0;           // live FFT-displaced ocean meshes
            std::size_t oceanCascades = 0;    // active FFT cascades
            std::size_t oceanReadbacks = 0;   // completed asynchronous height mirrors
            std::size_t oceanWakePatches = 0; // live world-anchored producer wake patches
            std::uint64_t oceanWakeSteps = 0; // persistent wake compute steps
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
