// The temporal side of the WebGPU backend's frame: the sub-pixel jitter
// sequence of the temporal resolve, and the controller that picks the render
// scale from the measured frame interval.

#ifndef THREEPP_WEBGPU_TEMPORAL_HPP
#define THREEPP_WEBGPU_TEMPORAL_HPP

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace threepp::webgpu {

    // Halton(2, 3) offsets in (-0.5, 0.5) pixels: 16 positions that cover the
    // pixel evenly, so the history converges to the pixel's area average.
    inline std::array<float, 2> haltonJitter(std::uint32_t index) {
        auto halton = [](std::uint32_t i, std::uint32_t base) {
            float f = 1.f, r = 0.f;
            while (i > 0) {
                f /= static_cast<float>(base);
                r += f * static_cast<float>(i % base);
                i /= base;
            }
            return r;
        };
        const auto i = index % 16u + 1u;
        return {halton(i, 2) - 0.5f, halton(i, 3) - 0.5f};
    }

    // Keeps the frame interval near a target by moving the render scale: the
    // GPU cost of the scene passes goes roughly with the pixel count, so a
    // frame `average` ms long at scale s takes about target ms at
    // s * sqrt(target / average). Every decision waits for 30 fresh samples
    // at the current scale, and the band [0.8, 1.1] x target around the
    // target keeps it from oscillating between two scales.
    class RenderScaleController {

    public:
        static constexpr float kMinScale = 0.35f;
        static constexpr float kMaxScale = 1.f;
        static constexpr std::uint32_t kWindow = 30;

        bool enabled = false;
        float targetMs = 33.f;
        float overrideMs = 0.f;// > 0: used instead of the measured interval

        // One render() at `nowMs`; returns the scale to render it with.
        float update(double nowMs, float scale) {
            float interval;
            if (overrideMs > 0.f) {
                interval = overrideMs;
            } else {
                const double last = lastMs_;
                lastMs_ = nowMs;
                if (last < 0.0) return scale;
                interval = static_cast<float>(nowMs - last);
                // A hidden tab or a breakpoint is not a slow frame.
                if (!(interval > 0.f) || interval > 1000.f) return scale;
            }
            sum_ += interval;
            ++count_;
            if (!haveWindow_) average_ = static_cast<float>(sum_ / count_);
            if (count_ < kWindow) return scale;
            average_ = static_cast<float>(sum_ / count_);
            haveWindow_ = true;
            sum_ = 0.0;
            count_ = 0;
            if (!enabled) return scale;

            const float target = std::max(targetMs, 1.f);
            float next = scale;
            if (average_ > target * 1.1f) {
                next = std::clamp(scale * std::sqrt(target / average_), scale - 0.25f, scale - 0.02f);
            } else if (average_ < target * 0.8f) {
                next = std::clamp(scale * std::min(std::sqrt(target / average_), 1.25f), scale + 0.02f, scale + 0.15f);
            }
            next = std::round(next * 100.f) / 100.f;
            return std::clamp(next, kMinScale, kMaxScale);
        }

        [[nodiscard]] float average() const { return average_; }

    private:
        double lastMs_ = -1.0;
        double sum_ = 0.0;
        std::uint32_t count_ = 0;
        bool haveWindow_ = false;
        float average_ = 0.f;
    };

}// namespace threepp::webgpu

#endif// THREEPP_WEBGPU_TEMPORAL_HPP
