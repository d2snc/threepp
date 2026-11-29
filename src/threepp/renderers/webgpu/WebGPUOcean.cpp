#include "WebGPUOcean.hpp"

#include "WebGPUCommon.hpp"

#include "threepp/math/Rng.hpp"
#include "threepp/core/BufferAttribute.hpp"
#include "threepp/objects/DisplacedMesh.hpp"
#include "threepp/renderers/webgpu/shaders/ocean_climate.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/ocean_displace.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/ocean_ifft.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/ocean_pack.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/ocean_sensor_wake.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/ocean_spectrum.wgsl.hpp"
#include "threepp/renderers/webgpu/shaders/ocean_wake.wgsl.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace threepp::webgpu {

    namespace {

        struct alignas(16) SpectrumUniforms {
            std::array<std::uint32_t, 4> counts{};
            std::array<float, 4> sea{};
            std::array<float, 4> band{};
            std::array<float, 4> swell{};
        };
        static_assert(sizeof(SpectrumUniforms) == 64);

        struct alignas(16) DisplaceUniforms {
            std::array<std::uint32_t, 4> counts{};
            std::array<std::uint32_t, 4> moreCounts{};
            std::array<float, 4> extent{};
            std::array<float, 4> waves{};
            std::array<float, 4> shape{};
            std::array<float, 4> hull0{};
            std::array<float, 4> hull1{};
            std::array<float, 4> hull2{};
            std::array<std::uint32_t, 4> fieldOffsets{};
            std::array<std::uint32_t, 4> wakeCounts{};
            std::array<float, 4> wakeLook{};
            std::array<std::array<float, 4>, DisplacedMesh::kMaxWakePatches> wakePatches{};
            std::array<float, 4> climate{};
        };
        static_assert(sizeof(DisplaceUniforms) == 320);

        struct alignas(16) PackUniforms {
            std::array<std::uint32_t, 4> values{};// count, destination, reserved
        };
        static_assert(sizeof(PackUniforms) == 16);

        struct alignas(16) WakePatchGpu {
            std::array<float, 4> current{};
            std::array<float, 4> previous{};
            std::array<float, 4> ripple{};
        };
        static_assert(sizeof(WakePatchGpu) == 48);

        struct alignas(16) WakeUniforms {
            std::array<std::uint32_t, 4> counts{};
            std::array<float, 4> time{};
            std::array<float, 4> lives0{};
            std::array<float, 4> lives1{};
            std::array<WakePatchGpu, DisplacedMesh::kMaxWakePatches> patches{};
        };
        static_assert(sizeof(WakeUniforms) == 448);

        struct alignas(16) WakeSourceGpu {
            std::array<float, 4> path{};
            std::array<float, 4> motion{};
            std::array<float, 4> contents{};
            std::array<float, 4> shape{};
            std::array<float, 4> depth{};
        };
        static_assert(sizeof(WakeSourceGpu) == 80);

        struct alignas(16) SensorWakeUniforms {
            std::array<std::uint32_t, 4> counts{};
        };
        static_assert(sizeof(SensorWakeUniforms) == 16);

        struct SeaSignature {
            std::uint32_t size = 0;
            std::array<float, 11> values{};
            bool shortWave = false;
            bool operator==(const SeaSignature& other) const {
                return size == other.size && values == other.values && shortWave == other.shortWave;
            }
        };

        wgpu::Buffer buffer(Context& context, const char* label, std::uint64_t size, wgpu::BufferUsage usage,
                            const void* data = nullptr) {
            wgpu::BufferDescriptor descriptor{};
            descriptor.label = label;
            descriptor.size = std::max<std::uint64_t>(16u, alignTo(size, 4u));
            descriptor.usage = usage;
            auto result = context.device.CreateBuffer(&descriptor);
            if (data && size) context.queue.WriteBuffer(result, 0, data, size);
            return result;
        }

        wgpu::BindGroupLayoutEntry binding(std::uint32_t index, wgpu::BufferBindingType type,
                                           std::uint64_t minimum = 0) {
            wgpu::BindGroupLayoutEntry entry{};
            entry.binding = index;
            entry.visibility = wgpu::ShaderStage::Compute;
            entry.buffer.type = type;
            entry.buffer.minBindingSize = minimum;
            return entry;
        }

        wgpu::BindGroupLayout layout(Context& context, const char* label,
                                     const std::vector<wgpu::BindGroupLayoutEntry>& entries) {
            wgpu::BindGroupLayoutDescriptor descriptor{};
            descriptor.label = label;
            descriptor.entryCount = entries.size();
            descriptor.entries = entries.data();
            return context.device.CreateBindGroupLayout(&descriptor);
        }

        wgpu::PipelineLayout pipelineLayout(Context& context, const char* label,
                                            const wgpu::BindGroupLayout& group) {
            wgpu::PipelineLayoutDescriptor descriptor{};
            descriptor.label = label;
            descriptor.bindGroupLayoutCount = 1;
            descriptor.bindGroupLayouts = &group;
            return context.device.CreatePipelineLayout(&descriptor);
        }

        wgpu::ComputePipeline compute(Context& context, const char* label, const wgpu::ShaderModule& module,
                                      const char* entryPoint, const wgpu::PipelineLayout& pipelineLayout) {
            wgpu::ComputePipelineDescriptor descriptor{};
            descriptor.label = label;
            descriptor.layout = pipelineLayout;
            descriptor.compute.module = module;
            descriptor.compute.entryPoint = entryPoint;
            context.pushScope();
            auto result = context.device.CreateComputePipeline(&descriptor);
            context.popScope(label);
            return result;
        }

        wgpu::TextureView uploadClimate(Context& context, std::uint32_t width, std::uint32_t height,
                                        const float* data) {
            wgpu::TextureDescriptor descriptor{};
            descriptor.label = "threepp ocean wave climate";
            descriptor.size = {width, height, 1u};
            descriptor.format = wgpu::TextureFormat::RGBA32Float;
            descriptor.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst;
            auto texture = context.device.CreateTexture(&descriptor);
            wgpu::TexelCopyTextureInfo target{};
            target.texture = texture;
            wgpu::TexelCopyBufferLayout layout{};
            layout.bytesPerRow = width * 16u;
            layout.rowsPerImage = height;
            context.queue.WriteTexture(&target, data, std::uint64_t(width) * height * 16u, &layout, &descriptor.size);
            return texture.CreateView();
        }

        std::string replaceAll(std::string value, const std::string& from, const std::string& to) {
            for (std::size_t at = 0; (at = value.find(from, at)) != std::string::npos; at += to.size()) {
                value.replace(at, from.size(), to);
            }
            return value;
        }

        bool powerOfTwo(std::uint32_t value) {
            return value >= 2u && (value & (value - 1u)) == 0u;
        }

        float swellShape(double kx, double kz, float period, float theta, float spread) {
            constexpr double pi = 3.14159265358979323846;
            const double kl = std::hypot(kx, kz);
            const double w = std::sqrt(9.81 * kl);
            const double x = period * w / (2.0 * pi);
            const double sigma = x <= 1.0 ? 0.07 : 0.09;
            const double d = (x - 1.0) / sigma;
            const double gamma = std::pow(6.0, std::exp(-0.5 * d * d));
            const double x2 = x * x;
            const double sf = std::exp(-1.25 / (x2 * x2)) * gamma / (x2 * x2 * x);
            const double c = std::clamp(-(kx * std::cos(theta) + kz * std::sin(theta)) / kl, -1.0, 1.0);
            const double halfCos = std::max(std::sqrt(0.5 * (1.0 + c)), 1e-6);
            return static_cast<float>(sf * std::pow(halfCos, 2.0 * std::max(spread, 1.f)) / (w * kl));
        }

        float swellScale(const DisplacedMesh& mesh, std::uint32_t n, float tile, float kMin, float kMax,
                         float cutoff) {
            const auto& p = mesh.params;
            if (!(p.swellHeight > 0.f) || !(p.swellPeriod > 0.f) || !(tile > 0.f)) return 0.f;
            constexpr double pi = 3.14159265358979323846;
            const double dk = 2.0 * pi / tile;
            const double kp = std::pow(2.0 * pi / p.swellPeriod, 2.0) / 9.81;
            if (kp < 2.0 * dk || kp < kMin || (kMax > 0.f && kp > kMax)) return 0.f;
            double sum = 0.0;
            for (std::uint32_t y = 0; y < n; ++y) {
                for (std::uint32_t x = 0; x < n; ++x) {
                    const double kx = (double(x) - 0.5 * n) * dk;
                    const double kz = (double(y) - 0.5 * n) * dk;
                    const double kl = std::hypot(kx, kz);
                    if (kl < 1e-4 || kl < kMin || (kMax > 0.f && kl > kMax)) continue;
                    sum += swellShape(kx, kz, p.swellPeriod, p.swellTheta, p.swellSpread) *
                           std::exp(-(kx * kx + kz * kz) * cutoff * cutoff);
                }
            }
            if (!(sum > 0.0)) return 0.f;
            const double variance = double(p.swellHeight) * p.swellHeight / 16.0;
            return static_cast<float>(variance * tile * tile / (2.0 * sum));
        }

    }// namespace

    struct Oceans::State {
        struct Cascade {
            std::uint32_t size = 0;
            float tile = 0.f;
            wgpu::Buffer noise;
            wgpu::Buffer h0;
            wgpu::Buffer height;
            wgpu::Buffer displacement;
            wgpu::Buffer uniforms;
            wgpu::BindGroup spectrumGroup;
            wgpu::BindGroup fftGroup;
            wgpu::Buffer packUniforms;
            wgpu::BindGroup packGroup;
            SeaSignature signature;
            bool spectrumDirty = true;
        };
        struct Readback {
            wgpu::Buffer buffer;
            bool busy = false;
            bool pendingMap = false;
        };

        unsigned id = 0;
        std::weak_ptr<Object3D> owner;
        DisplacedMesh* mesh = nullptr;
        std::array<Cascade, 3> cascades;
        std::uint32_t mask = 0;
        wgpu::Buffer displaceUniforms;
        wgpu::Buffer surface;
        std::array<std::uint32_t, 3> surfaceOffsets{};
        std::array<wgpu::BindGroup, 2> displaceGroups;
        const void* positionBuffer = nullptr;
        const void* normalBuffer = nullptr;
        const void* colorBuffer = nullptr;
        struct Wake {
            std::uint32_t resolution = 0;
            std::uint32_t layers = 0;
            std::uint32_t liveMask = 0;
            std::array<wgpu::Buffer, 2> fields;
            wgpu::Buffer uniforms;
            wgpu::Buffer sources;
            std::array<wgpu::BindGroup, 2> groups;
            wgpu::Buffer sensorUniforms;
            std::array<wgpu::BindGroup, 2> sensorGroups;
            std::uint32_t sensorOffset = 0;
            std::array<float, DisplacedMesh::kMaxWakePatches> previousOriginX{};
            std::array<float, DisplacedMesh::kMaxWakePatches> previousOriginZ{};
            std::array<float, DisplacedMesh::kMaxWakePatches> previousSize{};
            std::uint32_t parity = 0;
            double previousTime = -1.0;
            std::uint64_t steps = 0;
        } wake;
        std::array<Readback, 4> readbacks;
        std::array<std::uint64_t, 6> readbackOffsets{};
        std::uint64_t readbackBytes = 0;
        SensorData sensor;
        struct BoundsLevel {
            std::uint32_t inputSize;
            std::uint32_t layers;
            std::uint32_t outputOffset;
            std::uint32_t inputOffset;
            wgpu::BindGroup group;
        };
        std::vector<BoundsLevel> sensorBounds;
        std::uint64_t climateVersion = ~0ull;
        std::uint64_t lastUsed = 0;
        std::size_t nextReadback = 0;
    };

    void Oceans::create(Context& context) {
        reset();
        context_ = &context;
        alive_ = std::make_shared<int>(0);
        const float neutral[4]{1.f, 1.f, 1.f, 0.f};
        defaultClimate_ = uploadClimate(context, 1, 1, neutral);
        createPipelines();
    }

    void Oceans::reset() {
        alive_.reset();
        states_.clear();
        fftPipelines_.clear();
        jobs_.clear();
        defaultClimate_ = nullptr;
        spectrumModule_ = nullptr;
        packModule_ = nullptr;
        wakeModule_ = nullptr;
        sensorWakeModule_ = nullptr;
        displaceModule_ = nullptr;
        spectrumLayout_ = nullptr;
        fftLayout_ = nullptr;
        packLayout_ = nullptr;
        wakeLayout_ = nullptr;
        sensorWakeLayout_ = nullptr;
        displaceLayout_ = nullptr;
        spectrumPipelineLayout_ = nullptr;
        fftPipelineLayout_ = nullptr;
        packPipelineLayout_ = nullptr;
        wakePipelineLayout_ = nullptr;
        sensorWakePipelineLayout_ = nullptr;
        displacePipelineLayout_ = nullptr;
        buildSpectrumPipeline_ = nullptr;
        evolvePipeline_ = nullptr;
        packPipeline_ = nullptr;
        wakePipeline_ = nullptr;
        sensorWakePipeline_ = nullptr;
        sensorBoundsPipeline_ = nullptr;
        displacePipeline_ = nullptr;
        context_ = nullptr;
        readbacksCompleted_ = 0;
    }

    void Oceans::createPipelines() {
        spectrumLayout_ = layout(*context_, "threepp ocean spectrum layout",
                                 {binding(0, wgpu::BufferBindingType::Uniform, sizeof(SpectrumUniforms)),
                                  binding(1, wgpu::BufferBindingType::ReadOnlyStorage),
                                  binding(2, wgpu::BufferBindingType::Storage),
                                  binding(3, wgpu::BufferBindingType::Storage),
                                  binding(4, wgpu::BufferBindingType::Storage)});
        fftLayout_ = layout(*context_, "threepp ocean IFFT layout",
                            {binding(0, wgpu::BufferBindingType::Storage),
                             binding(1, wgpu::BufferBindingType::Storage)});
        packLayout_ = layout(*context_, "threepp ocean packing layout",
                             {binding(0, wgpu::BufferBindingType::Uniform, sizeof(PackUniforms)),
                              binding(1, wgpu::BufferBindingType::ReadOnlyStorage),
                              binding(2, wgpu::BufferBindingType::ReadOnlyStorage),
                              binding(3, wgpu::BufferBindingType::Storage)});
        wakeLayout_ = layout(*context_, "threepp ocean wake layout",
                             {binding(0, wgpu::BufferBindingType::Uniform, sizeof(WakeUniforms)),
                              binding(1, wgpu::BufferBindingType::ReadOnlyStorage),
                              binding(2, wgpu::BufferBindingType::ReadOnlyStorage),
                              binding(3, wgpu::BufferBindingType::Storage)});
        sensorWakeLayout_ = layout(*context_, "threepp ocean sensor-wake layout",
                                   {binding(0, wgpu::BufferBindingType::Uniform, sizeof(SensorWakeUniforms)),
                                    binding(1, wgpu::BufferBindingType::ReadOnlyStorage),
                                    binding(2, wgpu::BufferBindingType::Storage)});
        wgpu::BindGroupLayoutEntry climateBinding{};
        climateBinding.binding = 6;
        climateBinding.visibility = wgpu::ShaderStage::Compute;
        climateBinding.texture.sampleType = wgpu::TextureSampleType::UnfilterableFloat;
        climateBinding.texture.viewDimension = wgpu::TextureViewDimension::e2D;
        displaceLayout_ = layout(*context_, "threepp ocean displacement layout",
                                 {binding(0, wgpu::BufferBindingType::Uniform, sizeof(DisplaceUniforms)),
                                  binding(1, wgpu::BufferBindingType::ReadOnlyStorage),
                                  binding(2, wgpu::BufferBindingType::ReadOnlyStorage),
                                  binding(3, wgpu::BufferBindingType::Storage),
                                  binding(4, wgpu::BufferBindingType::Storage),
                                  binding(5, wgpu::BufferBindingType::Storage), climateBinding});
        spectrumPipelineLayout_ = pipelineLayout(*context_, "threepp ocean spectrum pipeline layout", spectrumLayout_);
        fftPipelineLayout_ = pipelineLayout(*context_, "threepp ocean IFFT pipeline layout", fftLayout_);
        packPipelineLayout_ = pipelineLayout(*context_, "threepp ocean packing pipeline layout", packLayout_);
        wakePipelineLayout_ = pipelineLayout(*context_, "threepp ocean wake pipeline layout", wakeLayout_);
        sensorWakePipelineLayout_ = pipelineLayout(*context_, "threepp ocean sensor-wake pipeline layout",
                                                   sensorWakeLayout_);
        displacePipelineLayout_ = pipelineLayout(*context_, "threepp ocean displacement pipeline layout", displaceLayout_);

        spectrumModule_ = context_->createShader("ocean_spectrum.wgsl", {{wgsl::ocean_spectrumFile, wgsl::ocean_spectrum}});
        packModule_ = context_->createShader("ocean_pack.wgsl", {{wgsl::ocean_packFile, wgsl::ocean_pack}});
        wakeModule_ = context_->createShader("ocean_wake.wgsl", {{wgsl::ocean_wakeFile, wgsl::ocean_wake}});
        sensorWakeModule_ = context_->createShader("ocean_sensor_wake.wgsl",
                                                   {{wgsl::ocean_sensor_wakeFile, wgsl::ocean_sensor_wake}});
        displaceModule_ = context_->createShader("ocean_displace.wgsl",
                                                  {{wgsl::ocean_climateFile, wgsl::ocean_climate},
                                                   {wgsl::ocean_displaceFile, wgsl::ocean_displace}});
        buildSpectrumPipeline_ = compute(*context_, "threepp ocean h0 pipeline", spectrumModule_, "buildH0",
                                         spectrumPipelineLayout_);
        evolvePipeline_ = compute(*context_, "threepp ocean evolve pipeline", spectrumModule_, "evolve",
                                  spectrumPipelineLayout_);
        packPipeline_ = compute(*context_, "threepp ocean surface packing", packModule_, "pack",
                                packPipelineLayout_);
        wakePipeline_ = compute(*context_, "threepp ocean producer wake", wakeModule_, "step",
                                wakePipelineLayout_);
        sensorWakePipeline_ = compute(*context_, "threepp ocean sensor wake packing", sensorWakeModule_, "pack",
                                      sensorWakePipelineLayout_);
        sensorBoundsPipeline_ = compute(*context_, "threepp ocean sensor bounds", sensorWakeModule_, "reduceBounds",
                                        sensorWakePipelineLayout_);
        displacePipeline_ = compute(*context_, "threepp ocean displacement pipeline", displaceModule_, "displace",
                                    displacePipelineLayout_);
    }

    Oceans::FftPipelines& Oceans::fft(std::uint32_t size) {
        if (auto it = fftPipelines_.find(size); it != fftPipelines_.end()) return it->second;
        if (!powerOfTwo(size) || size > 512u) throw std::runtime_error("WebGPU ocean FFT size must be a power of two up to 512");
        std::uint32_t log = 0;
        for (auto n = size; n > 1u; n >>= 1u) ++log;
        std::string source = wgsl::ocean_ifft;
        source = replaceAll(std::move(source), "__DOUBLE_N__", std::to_string(2u * size));
        source = replaceAll(std::move(source), "__HALF_N__", std::to_string(size / 2u));
        source = replaceAll(std::move(source), "__LOG_N__", std::to_string(log));
        source = replaceAll(std::move(source), "__N__", std::to_string(size));
        FftPipelines result;
        result.module = context_->createShader("ocean_ifft.wgsl", {{wgsl::ocean_ifftFile, source.c_str()}});
        result.horizontal = compute(*context_, "threepp ocean horizontal IFFT", result.module, "horizontal",
                                    fftPipelineLayout_);
        result.vertical = compute(*context_, "threepp ocean vertical IFFT", result.module, "vertical",
                                  fftPipelineLayout_);
        return fftPipelines_.emplace(size, std::move(result)).first->second;
    }

    std::shared_ptr<Oceans::State> Oceans::makeState(DisplacedMesh& mesh) {
        auto state = std::make_shared<State>();
        state->id = mesh.id;
        state->owner = mesh.weak_from_this();
        state->mesh = &mesh;
        const std::array<float, 3> tiles{mesh.params.tileSize0, mesh.params.tileSize1, mesh.params.tileSize2};
        const std::array<std::uint32_t, 3> sizes{mesh.params.textureSize0, mesh.params.textureSize1,
                                                 mesh.params.textureSize2};
        for (std::uint32_t i = 0; i < 3; ++i) {
            if (!(tiles[i] > 0.f)) continue;
            if (!powerOfTwo(sizes[i]) || sizes[i] < 2u || sizes[i] > 512u) {
                throw std::runtime_error("WebGPU ocean cascade size must be a power of two in [2, 512]");
            }
            auto& cascade = state->cascades[i];
            cascade.size = sizes[i];
            cascade.tile = tiles[i];
            const std::uint64_t cells = std::uint64_t(sizes[i]) * sizes[i];
            std::vector<float> gaussian(static_cast<std::size_t>(cells) * 2u);
            math::Rng rng(0xC0FFEEu);
            for (auto& value: gaussian) value = rng.nextGaussian();
            cascade.noise = buffer(*context_, "threepp ocean Gaussian noise", cells * 8u,
                                   wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst, gaussian.data());
            cascade.h0 = buffer(*context_, "threepp ocean h0", cells * 16u,
                                wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst);
            const auto fieldUsage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc |
                                    wgpu::BufferUsage::CopyDst;
            cascade.height = buffer(*context_, "threepp ocean height", cells * 8u, fieldUsage);
            cascade.displacement = buffer(*context_, "threepp ocean horizontal displacement", cells * 8u, fieldUsage);
            cascade.uniforms = buffer(*context_, "threepp ocean spectrum uniforms", sizeof(SpectrumUniforms),
                                      wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst);
            std::array<wgpu::BindGroupEntry, 5> entries{};
            const std::array<wgpu::Buffer, 5> buffers{cascade.uniforms, cascade.noise, cascade.h0, cascade.height,
                                                       cascade.displacement};
            for (std::uint32_t b = 0; b < entries.size(); ++b) {
                entries[b].binding = b;
                entries[b].buffer = buffers[b];
                entries[b].size = buffers[b].GetSize();
            }
            wgpu::BindGroupDescriptor descriptor{};
            descriptor.label = "threepp ocean spectrum group";
            descriptor.layout = spectrumLayout_;
            descriptor.entryCount = entries.size();
            descriptor.entries = entries.data();
            cascade.spectrumGroup = context_->device.CreateBindGroup(&descriptor);
            std::array<wgpu::BindGroupEntry, 2> fftEntries{};
            fftEntries[0].binding = 0;
            fftEntries[0].buffer = cascade.height;
            fftEntries[0].size = cascade.height.GetSize();
            fftEntries[1].binding = 1;
            fftEntries[1].buffer = cascade.displacement;
            fftEntries[1].size = cascade.displacement.GetSize();
            descriptor.label = "threepp ocean IFFT group";
            descriptor.layout = fftLayout_;
            descriptor.entryCount = fftEntries.size();
            descriptor.entries = fftEntries.data();
            cascade.fftGroup = context_->device.CreateBindGroup(&descriptor);
            state->mask |= 1u << i;
            static_cast<void>(fft(sizes[i]));
        }
        // The displacement layout is fixed at three cascades. Disabled slots
        // bind a tiny valid buffer and are masked before the shader reads it.
        for (std::uint32_t i = 0; i < 3; ++i) {
            if ((state->mask & (1u << i)) != 0u) continue;
            auto& cascade = state->cascades[i];
            cascade.size = 1;
            cascade.tile = 1.f;
            cascade.height = buffer(*context_, "threepp ocean disabled height", 16u,
                                    wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst);
            cascade.displacement = buffer(*context_, "threepp ocean disabled displacement", 16u,
                                          wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst);
        }
        std::uint64_t surfaceCells = 0;
        for (std::uint32_t i = 0; i < 3; ++i) {
            state->surfaceOffsets[i] = static_cast<std::uint32_t>(surfaceCells);
            if ((state->mask & (1u << i)) != 0u) {
                surfaceCells += std::uint64_t(state->cascades[i].size) * state->cascades[i].size;
            }
        }
        state->surface = buffer(*context_, "threepp packed ocean surface", surfaceCells * 16u,
                                wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst);
        for (std::uint32_t i = 0; i < 3; ++i) {
            if ((state->mask & (1u << i)) == 0u) continue;
            auto& cascade = state->cascades[i];
            PackUniforms pack{{cascade.size * cascade.size, state->surfaceOffsets[i], 0u, 0u}};
            cascade.packUniforms = buffer(*context_, "threepp ocean packing uniforms", sizeof(pack),
                                          wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, &pack);
            std::array<wgpu::BindGroupEntry, 4> entries{};
            const std::array<wgpu::Buffer, 4> buffers{cascade.packUniforms, cascade.height,
                                                       cascade.displacement, state->surface};
            for (std::uint32_t b = 0; b < entries.size(); ++b) {
                entries[b].binding = b;
                entries[b].buffer = buffers[b];
                entries[b].size = buffers[b].GetSize();
            }
            wgpu::BindGroupDescriptor descriptor{};
            descriptor.label = "threepp ocean packing group";
            descriptor.layout = packLayout_;
            descriptor.entryCount = entries.size();
            descriptor.entries = entries.data();
            cascade.packGroup = context_->device.CreateBindGroup(&descriptor);
        }

        auto& wake = state->wake;
        wake.resolution = mesh.wakeField.resolution;
        if (wake.resolution > 512u) {
            throw std::runtime_error("WebGPU wake resolution must be at most 512");
        }
        wake.layers = wake.resolution > 0u
                ? std::clamp(mesh.wakeField.patches, 1u, DisplacedMesh::kMaxWakePatches)
                : 1u;
        const std::uint64_t wakeCells = wake.resolution > 0u
                ? std::uint64_t(wake.resolution) * wake.resolution * wake.layers : 1u;
        const auto wakeUsage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst;
        for (auto& field: wake.fields) {
            field = buffer(*context_, "threepp ocean wake field", wakeCells * 32u, wakeUsage);
        }
        wake.uniforms = buffer(*context_, "threepp ocean wake uniforms", sizeof(WakeUniforms),
                               wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst);
        wake.sources = buffer(*context_, "threepp ocean wake sources",
                              DisplacedMesh::kMaxWakeSources * sizeof(WakeSourceGpu), wakeUsage);
        for (std::uint32_t parity = 0; parity < 2; ++parity) {
            std::array<wgpu::BindGroupEntry, 4> entries{};
            const std::array<wgpu::Buffer, 4> buffers{wake.uniforms, wake.sources, wake.fields[parity],
                                                       wake.fields[1u - parity]};
            for (std::uint32_t b = 0; b < entries.size(); ++b) {
                entries[b].binding = b;
                entries[b].buffer = buffers[b];
                entries[b].size = buffers[b].GetSize();
            }
            wgpu::BindGroupDescriptor descriptor{};
            descriptor.label = "threepp ocean wake group";
            descriptor.layout = wakeLayout_;
            descriptor.entryCount = entries.size();
            descriptor.entries = entries.data();
            wake.groups[parity] = context_->device.CreateBindGroup(&descriptor);
        }
        std::uint64_t sensorBytes = 0;
        for (std::uint32_t i = 0; i < 3; ++i) {
            state->sensor.offsets[i] = static_cast<std::uint32_t>(sensorBytes / 8u);
            if ((state->mask & (1u << i)) != 0u) {
                sensorBytes += std::uint64_t(state->cascades[i].size) * state->cascades[i].size * 8u;
            }
        }
        wake.sensorOffset = static_cast<std::uint32_t>(sensorBytes / 8u);
        if (wake.resolution > 0u) sensorBytes += wakeCells * 8u;
        for (std::uint32_t i = 0; i < 4; ++i) {
            if (i < 3 && (state->mask & (1u << i)) == 0u) continue;
            auto size = i < 3 ? state->cascades[i].size : wake.resolution;
            const auto layers = i < 3 ? 1u : wake.layers;
            auto source = i < 3 ? state->sensor.offsets[i] : wake.sensorOffset;
            source |= 0x80000000u;// the source holds scalar heights on the first level
            state->sensor.boundsOffsets[i] = static_cast<std::uint32_t>(sensorBytes / 8u);
            while (size > 1u) {
                const auto output = static_cast<std::uint32_t>(sensorBytes / 8u);
                state->sensorBounds.push_back({size, layers, output, source, {}});
                size = (size + 1u) / 2u;
                sensorBytes += std::uint64_t(size) * size * layers * 8u;
                source = output;
            }
        }
        state->sensor.heights = buffer(*context_, "threepp packed sensor ocean heights", sensorBytes,
                                       wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst);
        for (auto& level: state->sensorBounds) {
            const SensorWakeUniforms params{{level.inputSize, level.layers, level.outputOffset, level.inputOffset}};
            auto uniform = buffer(*context_, "threepp ocean bounds uniforms", sizeof(params),
                                  wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, &params);
            std::array<wgpu::BindGroupEntry, 3> entries{};
            const std::array<wgpu::Buffer, 3> buffers{uniform, wake.fields[0], state->sensor.heights};
            for (std::uint32_t b = 0; b < entries.size(); ++b) {
                entries[b].binding = b;
                entries[b].buffer = buffers[b];
                entries[b].size = buffers[b].GetSize();
            }
            wgpu::BindGroupDescriptor descriptor{};
            descriptor.label = "threepp ocean bounds group";
            descriptor.layout = sensorWakeLayout_;
            descriptor.entryCount = entries.size();
            descriptor.entries = entries.data();
            level.group = context_->device.CreateBindGroup(&descriptor);
        }
        if (wake.resolution > 0u) {
            SensorWakeUniforms sensorWake{{wake.resolution, wake.layers, wake.sensorOffset, 0u}};
            wake.sensorUniforms = buffer(*context_, "threepp ocean sensor-wake uniforms", sizeof(sensorWake),
                                         wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, &sensorWake);
            for (std::uint32_t parity = 0; parity < 2; ++parity) {
                std::array<wgpu::BindGroupEntry, 3> entries{};
                const std::array<wgpu::Buffer, 3> buffers{wake.sensorUniforms, wake.fields[parity],
                                                          state->sensor.heights};
                for (std::uint32_t b = 0; b < entries.size(); ++b) {
                    entries[b].binding = b;
                    entries[b].buffer = buffers[b];
                    entries[b].size = buffers[b].GetSize();
                }
                wgpu::BindGroupDescriptor descriptor{};
                descriptor.label = "threepp ocean sensor-wake group";
                descriptor.layout = sensorWakeLayout_;
                descriptor.entryCount = entries.size();
                descriptor.entries = entries.data();
                wake.sensorGroups[parity] = context_->device.CreateBindGroup(&descriptor);
            }
        }
        state->displaceUniforms = buffer(*context_, "threepp ocean displacement uniforms", sizeof(DisplaceUniforms),
                                         wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst);
        std::uint64_t offset = 0;
        for (std::uint32_t i = 0; i < 3; ++i) {
            if ((state->mask & (1u << i)) == 0u) continue;
            const auto bytes = std::uint64_t(state->cascades[i].size) * state->cascades[i].size * 8u;
            state->readbackOffsets[2u * i] = offset;
            offset += alignTo(bytes, 4u);
            state->readbackOffsets[2u * i + 1u] = offset;
            offset += alignTo(bytes, 4u);
        }
        state->readbackBytes = offset;
        for (auto& readback: state->readbacks) {
            readback.buffer = buffer(*context_, "threepp ocean height readback", offset,
                                     wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead);
        }
        return state;
    }

    void Oceans::beginFrame(std::uint64_t frame) {
        frame_ = frame;
        jobs_.clear();
    }

    void Oceans::ensureGeometry(DisplacedMesh& mesh) {
        if (auto material = mesh.material()) material->vertexColors = true;
        const auto geometry = mesh.geometry();
        if (!geometry) return;
        const auto* position = geometry->getAttribute("position");
        if (!position || position->count() == 0) return;
        const auto* colour = geometry->getAttribute("color");
        if (colour && colour->count() >= position->count() && colour->itemSize() >= 4) return;
        geometry->setAttribute("color", FloatBufferAttribute::create(
                std::vector<float>(static_cast<std::size_t>(position->count()) * 4u, 1.f), 4));
    }

    void Oceans::prepare(DisplacedMesh& mesh, GeometryBuffers& geometry) {
        auto& state = states_[mesh.id];
        if (!state) state = makeState(mesh);
        state->lastUsed = frame_;
        if (std::find(jobs_.begin(), jobs_.end(), state) == jobs_.end()) jobs_.push_back(state);
        const bool climateChanged = updateClimate(*state);
        if (climateChanged || state->positionBuffer != geometry.buffers[0].Get() ||
            state->normalBuffer != geometry.buffers[1].Get() ||
            state->colorBuffer != geometry.buffers[4].Get()) {
            rebuildGroups(*state, geometry);
        }
    }

    bool Oceans::updateClimate(State& state) {
        const auto& climate = state.mesh->waveClimate();
        if (state.climateVersion == climate.version) return false;
        state.climateVersion = climate.version;
        state.sensor.climateView = defaultClimate_;
        state.sensor.climate = {};
        state.sensor.minGain = {1.f, 1.f, 1.f, 0.f};
        state.sensor.maxGain = state.sensor.minGain;
        if (climate.width && climate.height) {
            state.sensor.climateView = uploadClimate(*context_, climate.width, climate.height, climate.data.data());
            state.sensor.climate = {climate.originX, climate.originZ, climate.sizeX, climate.sizeZ};
            for (std::size_t i = 0; i < climate.data.size(); i += 4) {
                for (int c = 0; c < 3; ++c) {
                    state.sensor.minGain[c] = std::min(state.sensor.minGain[c], climate.data[i + c]);
                    state.sensor.maxGain[c] = std::max(state.sensor.maxGain[c], climate.data[i + c]);
                }
            }
        }
        return true;
    }

    void Oceans::rebuildGroups(State& state, GeometryBuffers& geometry) {
        if (!geometry.buffers[0] || !geometry.buffers[1] || !geometry.buffers[4]) return;
        for (std::uint32_t parity = 0; parity < 2; ++parity) {
            std::array<wgpu::BindGroupEntry, 7> entries{};
            const std::array<wgpu::Buffer, 6> buffers{state.displaceUniforms, state.surface,
                                                       state.wake.fields[parity], geometry.buffers[0],
                                                       geometry.buffers[1], geometry.buffers[4]};
            for (std::uint32_t b = 0; b < buffers.size(); ++b) {
                entries[b].binding = b;
                entries[b].buffer = buffers[b];
                entries[b].size = buffers[b].GetSize();
            }
            entries[6].binding = 6;
            entries[6].textureView = state.sensor.climateView;
            wgpu::BindGroupDescriptor descriptor{};
            descriptor.label = "threepp ocean displacement group";
            descriptor.layout = displaceLayout_;
            descriptor.entryCount = entries.size();
            descriptor.entries = entries.data();
            state.displaceGroups[parity] = context_->device.CreateBindGroup(&descriptor);
        }
        state.positionBuffer = geometry.buffers[0].Get();
        state.normalBuffer = geometry.buffers[1].Get();
        state.colorBuffer = geometry.buffers[4].Get();
    }

    void Oceans::encode(wgpu::CommandEncoder& encoder, float elapsedSeconds) {
        constexpr float twoPi = 6.28318530717958647692f;
        for (const auto& state: jobs_) {
            auto& mesh = *state->mesh;
            const float tiles[3]{mesh.params.tileSize0, mesh.params.tileSize1, mesh.params.tileSize2};
            const float handoff01 = tiles[1] > 0.f ? twoPi / tiles[1] : 0.f;
            const float handoffMetres = tiles[2] > 0.f
                    ? std::max(DisplacedMesh::kShortWaveHandoff * tiles[1],
                               5.f * tiles[1] / float(mesh.params.textureSize1))
                    : 0.f;
            const float handoff12 = handoffMetres > 0.f ? twoPi / handoffMetres : 0.f;

            wgpu::ComputePassDescriptor passDescriptor{};
            passDescriptor.label = "threepp ocean FFT";
            auto pass = encoder.BeginComputePass(&passDescriptor);
            for (std::uint32_t i = 0; i < 3; ++i) {
                if ((state->mask & (1u << i)) == 0u) continue;
                auto& cascade = state->cascades[i];
                const float kMin = i == 0 ? 0.f : (i == 1 ? handoff01 : handoff12);
                const float kMax = i == 0 ? handoff01 : (i == 1 ? handoff12 : 0.f);
                const float cutoff = kMax > 0.f
                        ? (i == 0 || handoffMetres > 0.f ? 0.05f : 0.12f) * (twoPi / kMax)
                        : cascade.tile / float(cascade.size);
                SpectrumUniforms uniforms{};
                uniforms.counts = {cascade.size, mesh.shortWaveSpectrumOn() ? 1u : 0u, 0u, 0u};
                uniforms.sea = {cascade.tile,
                                mesh.params.windTheta + (i == 1 ? 0.463647609f : 0.f),
                                mesh.params.windSpeed, cutoff};
                uniforms.band = {kMin, kMax, mesh.params.fetch,
                                 i == 0 ? swellScale(mesh, cascade.size, cascade.tile, kMin, kMax, cutoff) : 0.f};
                uniforms.swell = {mesh.params.swellPeriod, mesh.params.swellTheta,
                                  std::max(mesh.params.swellSpread, 1.f), elapsedSeconds};
                context_->queue.WriteBuffer(cascade.uniforms, 0, &uniforms, sizeof(uniforms));
                SeaSignature signature;
                signature.size = cascade.size;
                signature.values = {uniforms.sea[0], uniforms.sea[1], uniforms.sea[2], uniforms.sea[3],
                                    uniforms.band[0], uniforms.band[1], uniforms.band[2], uniforms.band[3],
                                    uniforms.swell[0], uniforms.swell[1], uniforms.swell[2]};
                signature.shortWave = mesh.shortWaveSpectrumOn();
                if (!(signature == cascade.signature)) {
                    cascade.signature = signature;
                    cascade.spectrumDirty = true;
                }
                pass.SetBindGroup(0, cascade.spectrumGroup);
                if (cascade.spectrumDirty) {
                    pass.SetPipeline(buildSpectrumPipeline_);
                    pass.DispatchWorkgroups((cascade.size + 7u) / 8u, (cascade.size + 7u) / 8u);
                    cascade.spectrumDirty = false;
                }
                const auto& external = mesh.externalCascades[i];
                const auto cells = std::size_t(cascade.size) * cascade.size;
                const bool supplied = external.dim == cascade.size && external.height.size() >= cells * 2u &&
                                      external.disp.size() >= cells * 2u;
                if (supplied) {
                    context_->queue.WriteBuffer(cascade.height, 0, external.height.data(), cells * 8u);
                    context_->queue.WriteBuffer(cascade.displacement, 0, external.disp.data(), cells * 8u);
                } else {
                    pass.SetPipeline(evolvePipeline_);
                    pass.DispatchWorkgroups((cascade.size + 7u) / 8u, (cascade.size + 7u) / 8u);
                    auto& pipelines = fft(cascade.size);
                    pass.SetBindGroup(0, cascade.fftGroup);
                    pass.SetPipeline(pipelines.horizontal);
                    pass.DispatchWorkgroups(cascade.size);
                    pass.SetPipeline(pipelines.vertical);
                    pass.DispatchWorkgroups(cascade.size);
                }
            }
            pass.End();

            passDescriptor.label = "threepp ocean surface packing";
            auto packPass = encoder.BeginComputePass(&passDescriptor);
            packPass.SetPipeline(packPipeline_);
            for (std::uint32_t i = 0; i < 3; ++i) {
                if ((state->mask & (1u << i)) == 0u) continue;
                const auto& cascade = state->cascades[i];
                packPass.SetBindGroup(0, cascade.packGroup);
                packPass.DispatchWorkgroups((cascade.size * cascade.size + 63u) / 64u);
            }
            packPass.End();

            for (std::uint32_t i = 0; i < 3; ++i) {
                if ((state->mask & (1u << i)) == 0u) continue;
                const auto bytes = std::uint64_t(state->cascades[i].size) * state->cascades[i].size * 8u;
                encoder.CopyBufferToBuffer(state->cascades[i].height, 0, state->sensor.heights,
                                           std::uint64_t(state->sensor.offsets[i]) * 8u, bytes);
            }

            auto& wake = state->wake;
            WakeUniforms wakeUniforms{};
            std::vector<WakeSourceGpu> wakeSources;
            if (wake.resolution > 0u) {
                const double since = double(elapsedSeconds) - wake.previousTime;
                const bool restart = wake.previousTime < 0.0 || since < 0.0;
                const float wakeDt = restart ? 0.f : std::min(static_cast<float>(since), 0.1f);
                wake.previousTime = elapsedSeconds;
                std::uint32_t liveMask = 0;
                for (std::uint32_t i = 0; i < wake.layers; ++i) {
                    const auto& patch = mesh.wakePatches[i];
                    if (!(patch.size > 0.f)) {
                        wake.previousSize[i] = 0.f;
                        continue;
                    }
                    const float texel = patch.size / static_cast<float>(wake.resolution);
                    const float originX = std::floor((patch.centerX - 0.5f * patch.size) / texel) * texel;
                    const float originZ = std::floor((patch.centerZ - 0.5f * patch.size) / texel) * texel;
                    const bool history = wake.previousSize[i] == patch.size;
                    auto& gpu = wakeUniforms.patches[i];
                    gpu.current = {originX, originZ, patch.size, texel};
                    gpu.previous = {history ? wake.previousOriginX[i] : originX,
                                    history ? wake.previousOriginZ[i] : originZ,
                                    patch.size, history ? 1.f : 0.f};
                    const bool ownRipple = patch.rippleSize > 0.f;
                    const float rippleSize = ownRipple ? patch.rippleSize : patch.size;
                    gpu.ripple = {ownRipple ? patch.rippleCenterX - 0.5f * rippleSize : originX,
                                  ownRipple ? patch.rippleCenterZ - 0.5f * rippleSize : originZ,
                                  rippleSize,
                                  std::max(patch.eddy > 0.f ? patch.eddy : mesh.wakeField.eddyTexels * texel,
                                           3.f * texel)};
                    wake.previousOriginX[i] = originX;
                    wake.previousOriginZ[i] = originZ;
                    wake.previousSize[i] = patch.size;
                    liveMask |= 1u << i;
                }
                const auto sourceCount = std::min<std::size_t>(mesh.wakeSources.size(),
                                                                DisplacedMesh::kMaxWakeSources);
                wakeSources.resize(sourceCount);
                for (std::size_t i = 0; i < sourceCount; ++i) {
                    const auto& source = mesh.wakeSources[i];
                    auto& gpu = wakeSources[i];
                    gpu.path = {source.x0, source.z0, source.x1, source.z1};
                    gpu.motion = {source.vx, source.vz, source.radius, source.foam};
                    gpu.contents = {source.aeration, source.turbulence, source.lane, source.push};
                    gpu.shape = {source.ax, source.az, static_cast<float>(source.patch), source.taper};
                    gpu.depth = {source.draft, 0.f, 0.f, 0.f};
                }
                const auto& field = mesh.wakeField;
                wakeUniforms.counts = {wake.resolution, wake.layers,
                                       static_cast<std::uint32_t>(sourceCount), liveMask};
                wakeUniforms.time = {wakeDt, elapsedSeconds, std::max(field.rippleLife, 0.1f), field.rippleGain};
                wakeUniforms.lives0 = {std::max(field.foamLife, 1e-3f), std::max(field.aerationLife, 1e-3f),
                                       std::max(field.turbulenceLife, 1e-3f), std::max(field.laneLife, 1e-3f)};
                wakeUniforms.lives1 = {std::max(field.velocityLife, 1e-3f), std::max(field.spread, 0.f),
                                       std::max(field.foamThinning, 1.f), 0.f};
                wake.liveMask = liveMask;
                context_->queue.WriteBuffer(wake.uniforms, 0, &wakeUniforms, sizeof(wakeUniforms));
                if (!wakeSources.empty()) {
                    context_->queue.WriteBuffer(wake.sources, 0, wakeSources.data(),
                                                wakeSources.size() * sizeof(WakeSourceGpu));
                }
                passDescriptor.label = "threepp ocean producer wake";
                auto wakePass = encoder.BeginComputePass(&passDescriptor);
                wakePass.SetPipeline(wakePipeline_);
                wakePass.SetBindGroup(0, wake.groups[wake.parity]);
                wakePass.DispatchWorkgroups((wake.resolution + 7u) / 8u,
                                            (wake.resolution + 7u) / 8u, wake.layers);
                wakePass.End();
                wake.parity = 1u - wake.parity;
                if (liveMask != 0u) ++wake.steps;
                passDescriptor.label = "threepp ocean sensor wake packing";
                auto sensorWakePass = encoder.BeginComputePass(&passDescriptor);
                sensorWakePass.SetPipeline(sensorWakePipeline_);
                sensorWakePass.SetBindGroup(0, wake.sensorGroups[wake.parity]);
                sensorWakePass.DispatchWorkgroups(
                        (wake.resolution * wake.resolution * wake.layers + 63u) / 64u);
                sensorWakePass.End();
            }

            passDescriptor.label = "threepp ocean bounds";
            auto boundsPass = encoder.BeginComputePass(&passDescriptor);
            boundsPass.SetPipeline(sensorBoundsPipeline_);
            for (const auto& level: state->sensorBounds) {
                boundsPass.SetBindGroup(0, level.group);
                const auto groups = ((level.inputSize + 1u) / 2u + 7u) / 8u;
                boundsPass.DispatchWorkgroups(groups, groups, level.layers);
            }
            boundsPass.End();

            DisplaceUniforms displacement{};
            const auto geometry = state->mesh->geometry();
            const auto* position = geometry ? geometry->getAttribute("position") : nullptr;
            const auto vertexCount = position && state->positionBuffer && state->displaceGroups[wake.parity]
                    ? static_cast<std::uint32_t>(position->count()) : 0u;
            displacement.counts = {vertexCount, mesh.lod.slots, state->cascades[0].size, state->cascades[1].size};
            displacement.moreCounts = {state->cascades[2].size, state->mask, mesh.gridWidth, mesh.gridDepth};
            float halfX = mesh.lod.halfX;
            float halfZ = mesh.lod.halfZ;
            float centreX = 0.f, centreZ = 0.f;
            if (!(halfX > 0.f) || !(halfZ > 0.f)) {
                halfX = halfZ = std::max(mesh.warp.halfRange, mesh.params.tileSize0 * 0.5f);
                centreX = mesh.warp.centerX;
                centreZ = mesh.warp.centerZ;
            } else if (mesh.warp.halfRange > 0.f) {
                // Until the WebGPU backend has the Vulkan CDLOD table, keep
                // Ocean::create's fixed patch topology useful by applying its
                // documented cubic focus warp around the vessel/camera.
                centreX = mesh.warp.centerX;
                centreZ = mesh.warp.centerZ;
            }
            displacement.extent = {halfX, halfZ, centreX, centreZ};
            displacement.waves = {mesh.params.tileSize0, mesh.params.tileSize1, mesh.params.tileSize2,
                                  mesh.params.waveScale};
            const float finest = std::max(DisplacedMesh::lodFinest(mesh.params.tileSize1, mesh.params.tileSize2), 0.02f);
            const auto& hull = mesh.hullExclusion;
            displacement.shape = {mesh.effectiveChoppiness(), finest, hull.halfLength > 0.f ? 1.f : 0.f,
                                  mesh.warp.halfRange > 0.f ? std::clamp(mesh.warp.coefA, 0.f, 1.f) : -1.f};
            displacement.hull0 = {hull.centerX, hull.centerZ, hull.halfLength, hull.halfBeam};
            displacement.hull1 = {hull.sinYaw, hull.cosYaw, hull.centerY, hull.sternBeam};
            displacement.hull2 = {hull.pitch, hull.roll, mesh.hullContactOn() ? 1.f : 0.f, 0.f};
            displacement.fieldOffsets = {state->surfaceOffsets[0], state->surfaceOffsets[1],
                                         state->surfaceOffsets[2], 0u};
            displacement.wakeCounts = {wake.resolution, wake.layers, wake.liveMask, 0u};
            displacement.wakeLook = {std::max(mesh.wakeField.albedo, 0.f),
                                     std::clamp(mesh.wakeField.lace, 0.f, 0.9f), 0.f, 0.f};
            for (std::uint32_t i = 0; i < wake.layers; ++i) {
                displacement.wakePatches[i] = wakeUniforms.patches[i].current;
            }
            displacement.climate = state->sensor.climate;
            state->sensor.counts = {state->cascades[0].size, state->cascades[1].size,
                                    state->cascades[2].size, state->mask};
            state->sensor.tiles = {mesh.params.tileSize0, mesh.params.tileSize1, mesh.params.tileSize2,
                                   mesh.params.waveScale};
            state->sensor.extent = displacement.extent;
            state->sensor.shape = {mesh.matrixWorld ? mesh.matrixWorld->elements[13] : mesh.position.y,
                                   finest, 1.f, 0.f};
            state->sensor.wake = {wake.resolution, wake.layers, wake.liveMask, wake.sensorOffset};
            for (std::uint32_t i = 0; i < wake.layers; ++i) {
                state->sensor.wakePatches[i] = wakeUniforms.patches[i].current;
            }
            context_->queue.WriteBuffer(state->displaceUniforms, 0, &displacement, sizeof(displacement));
            if (state->displaceGroups[wake.parity] && vertexCount > 0) {
                passDescriptor.label = "threepp ocean vertex displacement";
                auto displacePass = encoder.BeginComputePass(&passDescriptor);
                displacePass.SetPipeline(displacePipeline_);
                displacePass.SetBindGroup(0, state->displaceGroups[wake.parity]);
                displacePass.DispatchWorkgroups((vertexCount + 63u) / 64u);
                displacePass.End();
            }
            if (mesh.wantsHeightReadback) scheduleReadback(encoder, *state);
        }
    }

    void Oceans::scheduleReadback(wgpu::CommandEncoder& encoder, State& state) {
        for (std::size_t attempt = 0; attempt < state.readbacks.size(); ++attempt) {
            auto& slot = state.readbacks[state.nextReadback];
            state.nextReadback = (state.nextReadback + 1u) % state.readbacks.size();
            if (slot.busy) continue;
            for (std::uint32_t i = 0; i < 3; ++i) {
                if ((state.mask & (1u << i)) == 0u) continue;
                const auto bytes = std::uint64_t(state.cascades[i].size) * state.cascades[i].size * 8u;
                encoder.CopyBufferToBuffer(state.cascades[i].height, 0, slot.buffer,
                                           state.readbackOffsets[2u * i], bytes);
                encoder.CopyBufferToBuffer(state.cascades[i].displacement, 0, slot.buffer,
                                           state.readbackOffsets[2u * i + 1u], bytes);
            }
            slot.busy = true;
            slot.pendingMap = true;
            return;
        }
    }

    void Oceans::afterSubmit() {
        for (const auto& state: jobs_) {
            for (auto& slot: state->readbacks) {
                if (!slot.pendingMap) continue;
                slot.pendingMap = false;
                auto* slotPtr = &slot;
                auto weakAlive = std::weak_ptr<int>(alive_);
                slot.buffer.MapAsync(wgpu::MapMode::Read, 0, state->readbackBytes,
                                     wgpu::CallbackMode::AllowSpontaneous,
                                     [this, weakAlive, state, slotPtr](wgpu::MapAsyncStatus status,
                                                                       wgpu::StringView message) {
                    if (weakAlive.expired()) return;
                    if (status != wgpu::MapAsyncStatus::Success) {
                        std::cerr << "WebGPU ocean readback failed: " << toString(message) << '\n';
                        slotPtr->busy = false;
                        return;
                    }
                    auto owner = state->owner.lock();
                    auto* mesh = owner ? dynamic_cast<DisplacedMesh*>(owner.get()) : nullptr;
                    const auto* mapped = static_cast<const std::uint8_t*>(
                            slotPtr->buffer.GetConstMappedRange(0, state->readbackBytes));
                    if (mesh && mapped) {
                        for (std::uint32_t i = 0; i < 3; ++i) {
                            if ((state->mask & (1u << i)) == 0u) continue;
                            const auto n = state->cascades[i].size;
                            const auto floats = std::size_t(n) * n * 2u;
                            auto& field = mesh->heightFields[i];
                            field.dim = n;
                            field.tileSize = state->cascades[i].tile;
                            field.data.resize(floats);
                            field.disp.resize(floats);
                            std::memcpy(field.data.data(), mapped + state->readbackOffsets[2u * i], floats * sizeof(float));
                            std::memcpy(field.disp.data(), mapped + state->readbackOffsets[2u * i + 1u], floats * sizeof(float));
                        }
                        ++readbacksCompleted_;
                    }
                    slotPtr->buffer.Unmap();
                    slotPtr->busy = false;
                });
            }
        }
    }

    void Oceans::sweep(std::uint64_t frame) {
        for (auto it = states_.begin(); it != states_.end();) {
            if (it->second->lastUsed + Resources::kEvictAfterFrames < frame) it = states_.erase(it);
            else ++it;
        }
    }

    std::size_t Oceans::cascadeCount() const {
        std::size_t count = 0;
        for (const auto& [_, state]: states_) count += std::popcount(state->mask);
        return count;
    }

    std::size_t Oceans::wakePatchCount() const {
        std::size_t count = 0;
        for (const auto& [_, state]: states_) count += std::popcount(state->wake.liveMask);
        return count;
    }

    std::uint64_t Oceans::wakeSteps() const {
        std::uint64_t result = 0;
        for (const auto& [_, state]: states_) result += state->wake.steps;
        return result;
    }

    bool Oceans::sensorData(unsigned objectId, SensorData& target) const {
        const auto found = states_.find(objectId);
        if (found == states_.end() || !found->second || found->second->sensor.shape[2] < 0.5f) return false;
        target = found->second->sensor;
        return true;
    }

}// namespace threepp::webgpu
