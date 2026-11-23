#include "WebGPUResources.hpp"

#include "WebGPUUniforms.hpp"

#include "threepp/core/AttributeView.hpp"
#include "threepp/core/BufferGeometry.hpp"
#include "threepp/objects/InstancedMesh.hpp"
#include "threepp/textures/Texture.hpp"

#include <algorithm>
#include <cmath>

namespace threepp::webgpu {

    namespace {

        struct AttributeSource {
            const char* name;
            int components;
            int minimumItemSize;
            std::uint8_t bit;
            const char* label;
        };

        // Slots 0..5 of mesh.wgsl. Colours may come as RGB; the missing alpha is 1.
        constexpr std::array<AttributeSource, 6> kAttributes{{
                {"position", 3, 3, 0, "threepp positions"},
                {"normal", 3, 3, HasNormal, "threepp normals"},
                {"uv", 2, 2, HasUv, "threepp uvs"},
                {"uv2", 2, 2, HasUv2, "threepp uv2s"},
                {"color", 4, 3, HasColor, "threepp vertex colours"},
                {"tangent", 4, 4, HasTangent, "threepp tangents"},
        }};

        bool usesMipmaps(Filter filter) {
            return filter != Filter::Nearest && filter != Filter::Linear;
        }

        std::uint32_t mipCount(std::uint32_t width, std::uint32_t height) {
            std::uint32_t levels = 1;
            for (auto size = std::max(width, height); size > 1; size >>= 1u) ++levels;
            return levels;
        }

    }// namespace

    void Resources::create(Context& context, Pipelines& pipelines) {
        reset();
        context_ = &context;
        pipelines_ = &pipelines;
        ringAlignment_ = std::max<std::uint32_t>(256u, context.limits.minUniformBufferOffsetAlignment);

        std::array<float, 40> constants{};
        std::copy(kIdentity.begin(), kIdentity.end(), constants.begin());
        std::copy(kIdentity.begin(), kIdentity.end(), constants.begin() + 16);
        std::fill(constants.begin() + 32, constants.begin() + 36, 1.f);
        defaults = upload(constants.data(), sizeof(constants), wgpu::BufferUsage::Vertex,
                          "threepp default vertex attributes");

        wgpu::TextureDescriptor whiteDescriptor{};
        whiteDescriptor.label = "threepp white texture";
        whiteDescriptor.size = {1, 1, 1};
        whiteDescriptor.format = wgpu::TextureFormat::RGBA8Unorm;
        whiteDescriptor.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst;
        white_ = context.device.CreateTexture(&whiteDescriptor);
        const std::array<std::uint8_t, 4> texel{255, 255, 255, 255};
        wgpu::TexelCopyTextureInfo destination{};
        destination.texture = white_;
        wgpu::TexelCopyBufferLayout layout{};
        layout.bytesPerRow = 4;
        layout.rowsPerImage = 1;
        const wgpu::Extent3D extent{1, 1, 1};
        context.queue.WriteTexture(&destination, texel.data(), texel.size(), &layout, &extent);
        whiteView = white_.CreateView();

        wgpu::SamplerDescriptor sampler{};
        sampler.label = "threepp linear clamp sampler";
        sampler.magFilter = wgpu::FilterMode::Linear;
        sampler.minFilter = wgpu::FilterMode::Linear;
        sampler.mipmapFilter = wgpu::MipmapFilterMode::Nearest;
        defaultSampler = context.device.CreateSampler(&sampler);
    }

    void Resources::reset() {
        geometries_.clear();
        instances_.clear();
        textures_.clear();
        samplers_.clear();
        ring_.clear();
        ringBuffer_ = nullptr;
        ++ringGeneration_;
        defaults = nullptr;
        whiteView = nullptr;
        white_ = nullptr;
        defaultSampler = nullptr;
        context_ = nullptr;
        pipelines_ = nullptr;
    }

    wgpu::Buffer Resources::upload(const void* data, std::uint64_t bytes, wgpu::BufferUsage usage,
                                   const char* label) const {
        wgpu::BufferDescriptor descriptor{};
        descriptor.label = label;
        descriptor.size = std::max<std::uint64_t>(16u, alignTo(bytes, 4u));
        descriptor.usage = usage | wgpu::BufferUsage::CopyDst;
        auto buffer = context_->device.CreateBuffer(&descriptor);
        if (data && bytes) context_->queue.WriteBuffer(buffer, 0, data, alignTo(bytes, 4u));
        return buffer;
    }

    GeometryBuffers* Resources::geometry(BufferGeometry& geometry, std::uint64_t frame) {
        const auto* position = geometry.getAttribute("position");
        if (!position || position->itemSize() < 3 || position->count() == 0) return nullptr;
        auto& entry = geometries_[geometry.id];
        entry.lastUsed = frame;
        entry.vertexCount = static_cast<std::uint32_t>(position->count());
        entry.attributes = 0;

        for (std::size_t slot = 0; slot < kAttributes.size(); ++slot) {
            const auto& source = kAttributes[slot];
            const auto* attribute = slot == 0 ? position : geometry.getAttribute(source.name);
            const bool usable = attribute && attribute->count() >= position->count() &&
                                attribute->itemSize() >= source.minimumItemSize;
            if (!usable) {
                entry.buffers[slot] = nullptr;
                entry.sources[slot] = nullptr;
                continue;
            }
            entry.attributes |= source.bit;
            if (entry.buffers[slot] && entry.sources[slot] == attribute && entry.versions[slot] == attribute->version) {
                continue;
            }
            // FloatAttributeView is zero-copy for float data and widens narrow or
            // interleaved attributes, normalized ones included.
            FloatAttributeView view(attribute);
            const auto vertices = static_cast<std::size_t>(entry.vertexCount);
            const auto components = static_cast<std::size_t>(source.components);
            const float* data = view.data();
            std::vector<float> packed;
            if (static_cast<std::size_t>(view.itemSize()) != components) {
                const auto itemSize = static_cast<std::size_t>(view.itemSize());
                packed.resize(vertices * components);
                for (std::size_t i = 0; i < vertices; ++i) {
                    for (std::size_t c = 0; c < components; ++c) {
                        packed[i * components + c] = c < itemSize ? view[i * itemSize + c] : (c == 3 ? 1.f : 0.f);
                    }
                }
                data = packed.data();
            }
            const auto bytes = static_cast<std::uint64_t>(vertices * components * sizeof(float));
            // An attribute rewritten in place (same size) reuses its buffer:
            // WriteBuffer is ordered after the work already submitted, so a frame
            // in flight still reads the old contents.
            if (entry.buffers[slot] && entry.buffers[slot].GetSize() == std::max<std::uint64_t>(16u, bytes)) {
                context_->queue.WriteBuffer(entry.buffers[slot], 0, data, bytes);
            } else {
                auto usage = wgpu::BufferUsage::Vertex;
                // The ocean compute path rewrites position, normal and its
                // wake/foam vertex colour in place before mesh passes consume
                // them. Storage on ordinary colour attributes is harmless and
                // lets Resources stay independent of the owning Mesh type.
                if (slot == 0 || slot == 1 || slot == 4) usage |= wgpu::BufferUsage::Storage;
                entry.buffers[slot] = upload(data, bytes, usage, source.label);
            }
            entry.sources[slot] = attribute;
            entry.versions[slot] = attribute->version;
        }

        const auto* index = geometry.getIndex();
        if (index && index->count() > 0) {
            const auto slot = GeometryBuffers::kIndexSlot;
            if (!entry.buffers[slot] || entry.sources[slot] != index || entry.versions[slot] != index->version) {
                const auto bytes = static_cast<std::uint64_t>(index->count()) * sizeof(std::uint32_t);
                if (entry.buffers[slot] && entry.buffers[slot].GetSize() == std::max<std::uint64_t>(16u, bytes)) {
                    context_->queue.WriteBuffer(entry.buffers[slot], 0, index->data(), bytes);
                } else {
                    entry.buffers[slot] = upload(index->data(), bytes, wgpu::BufferUsage::Index, "threepp indices");
                }
                entry.sources[slot] = index;
                entry.versions[slot] = index->version;
            }
            entry.indexCount = static_cast<std::uint32_t>(index->count());
        } else {
            entry.buffers[GeometryBuffers::kIndexSlot] = nullptr;
            entry.sources[GeometryBuffers::kIndexSlot] = nullptr;
            entry.indexCount = 0;
        }
        return &entry;
    }

    InstanceBuffers* Resources::instances(InstancedMesh& mesh, std::uint64_t frame) {
        auto* matrices = mesh.instanceMatrix();
        if (!matrices || matrices->count() == 0) return nullptr;
        auto& entry = instances_[mesh.id];
        entry.lastUsed = frame;
        const auto capacity = static_cast<std::uint32_t>(matrices->count());
        // Interleaved current | previous matrix per instance. When the
        // matrices change, the ones uploaded before become "previous" for one
        // frame; the frame after, previous is the current again, so a moving
        // instance that stops shows no motion.
        auto write = [&](const float* current, const float* previous) {
            std::vector<float> interleaved(static_cast<std::size_t>(capacity) * 32u);
            for (std::size_t i = 0; i < capacity; ++i) {
                std::memcpy(&interleaved[i * 32u], current + i * 16u, 16u * sizeof(float));
                std::memcpy(&interleaved[i * 32u + 16u], previous + i * 16u, 16u * sizeof(float));
            }
            const auto bytes = interleaved.size() * sizeof(float);
            if (entry.matrices && entry.matrices.GetSize() == std::max<std::uint64_t>(16u, bytes)) {
                context_->queue.WriteBuffer(entry.matrices, 0, interleaved.data(), bytes);
            } else {
                entry.matrices = upload(interleaved.data(), bytes, wgpu::BufferUsage::Vertex,
                                        "threepp instance matrices");
            }
        };
        const auto* data = static_cast<const float*>(matrices->data());
        const auto floats = static_cast<std::size_t>(capacity) * 16u;
        if (!entry.matrices || entry.matrixVersion != matrices->version || entry.capacity != capacity) {
            const bool hadPrevious = entry.matrices && entry.capacity == capacity && entry.current.size() == floats;
            if (!hadPrevious) {
                entry.colors = nullptr;
                entry.colorVersion = ~0u;
            }
            std::vector<float> next(data, data + floats);
            write(next.data(), hadPrevious ? entry.current.data() : next.data());
            entry.previousDiffers = hadPrevious;
            entry.changedFrame = frame;
            entry.current = std::move(next);
            entry.matrixVersion = matrices->version;
            entry.capacity = capacity;
        } else if (entry.previousDiffers && entry.changedFrame != frame) {
            write(entry.current.data(), entry.current.data());
            entry.previousDiffers = false;
        }
        if (auto* colors = mesh.instanceColor(); colors && colors->count() >= static_cast<int>(capacity)) {
            if (!entry.colors || entry.colorVersion != colors->version) {
                FloatAttributeView view(colors);
                std::vector<float> rgb(static_cast<std::size_t>(capacity) * 3u, 1.f);
                const auto itemSize = static_cast<std::size_t>(view.itemSize());
                for (std::size_t i = 0; i < capacity; ++i) {
                    for (std::size_t c = 0; c < 3 && c < itemSize; ++c) rgb[i * 3 + c] = view[i * itemSize + c];
                }
                const auto bytes = rgb.size() * sizeof(float);
                if (entry.colors && entry.colors.GetSize() == std::max<std::uint64_t>(16u, bytes)) {
                    context_->queue.WriteBuffer(entry.colors, 0, rgb.data(), bytes);
                } else {
                    entry.colors = upload(rgb.data(), bytes, wgpu::BufferUsage::Vertex, "threepp instance colours");
                }
                entry.colorVersion = colors->version;
            }
        } else {
            entry.colors = nullptr;
            entry.colorVersion = ~0u;
        }
        return &entry;
    }

    std::uint32_t Resources::samplerKey(const Texture& texture, bool mipmapped) {
        auto wrap = [](TextureWrapping mode) -> std::uint32_t {
            switch (mode) {
                case TextureWrapping::Repeat: return 0;
                case TextureWrapping::MirroredRepeat: return 1;
                default: return 2;
            }
        };
        const bool magLinear = texture.magFilter != Filter::Nearest && texture.magFilter != Filter::NearestMipmapNearest &&
                               texture.magFilter != Filter::NearestMipmapLinear;
        const bool minLinear = texture.minFilter == Filter::Linear || texture.minFilter == Filter::LinearMipmapNearest ||
                               texture.minFilter == Filter::LinearMipmapLinear;
        const bool mipLinear = texture.minFilter == Filter::NearestMipmapLinear ||
                               texture.minFilter == Filter::LinearMipmapLinear;
        const bool useMips = mipmapped && usesMipmaps(texture.minFilter);
        // WebGPU allows anisotropy only with every filter linear.
        const std::uint32_t anisotropy =
                magLinear && minLinear && mipLinear ? static_cast<std::uint32_t>(std::clamp(texture.anisotropy, 1, 16)) : 1u;
        return wrap(texture.wrapS) | wrap(texture.wrapT) << 2u | static_cast<std::uint32_t>(magLinear) << 4u |
               static_cast<std::uint32_t>(minLinear) << 5u | static_cast<std::uint32_t>(mipLinear) << 6u |
               static_cast<std::uint32_t>(useMips) << 7u | anisotropy << 8u;
    }

    wgpu::Sampler Resources::sampler(std::uint32_t key) {
        if (auto it = samplers_.find(key); it != samplers_.end()) return it->second;
        auto address = [](std::uint32_t bits) {
            return bits == 0 ? wgpu::AddressMode::Repeat :
                   bits == 1 ? wgpu::AddressMode::MirrorRepeat :
                               wgpu::AddressMode::ClampToEdge;
        };
        wgpu::SamplerDescriptor descriptor{};
        descriptor.label = "threepp texture sampler";
        descriptor.addressModeU = address(key & 3u);
        descriptor.addressModeV = address((key >> 2u) & 3u);
        descriptor.magFilter = (key >> 4u) & 1u ? wgpu::FilterMode::Linear : wgpu::FilterMode::Nearest;
        descriptor.minFilter = (key >> 5u) & 1u ? wgpu::FilterMode::Linear : wgpu::FilterMode::Nearest;
        descriptor.mipmapFilter = (key >> 6u) & 1u ? wgpu::MipmapFilterMode::Linear : wgpu::MipmapFilterMode::Nearest;
        // A minFilter without mipmaps samples the base level only, as GL does.
        descriptor.lodMaxClamp = (key >> 7u) & 1u ? 32.f : 0.f;
        descriptor.maxAnisotropy = static_cast<std::uint16_t>(std::max(1u, key >> 8u));
        auto sampler = context_->device.CreateSampler(&descriptor);
        samplers_.emplace(key, sampler);
        return sampler;
    }

    TextureEntry* Resources::texture(Texture& texture, std::uint64_t frame, bool forceMipmaps) {
        auto& entry = textures_[texture.id];
        entry.lastUsed = frame;
        const bool needsMips = forceMipmaps && entry.valid && entry.mipLevels == 1 &&
                               std::max(entry.width, entry.height) > 1;
        if (entry.version != texture.version() || needsMips) {
            entry.version = texture.version();
            entry.forcedMipmaps = entry.forcedMipmaps || forceMipmaps;
            entry.valid = uploadTexture(texture, entry, entry.forcedMipmaps);
        }
        if (!entry.valid) return nullptr;
        const auto key = samplerKey(texture, entry.mipLevels > 1);
        if (!entry.sampler || key != entry.samplerKey) {
            entry.sampler = sampler(key);
            entry.samplerKey = key;
        }
        return &entry;
    }

    bool Resources::uploadTexture(Texture& texture, TextureEntry& entry, bool forceMipmaps) {
        if (texture.images().empty()) {
            warnOnce("texture '" + texture.name + "' has no image; it renders as white");
            return false;
        }
        const Image& image = texture.image();
        const auto width = image.width();
        const auto height = image.height();
        if (width == 0 || height == 0) return false;
        if (image.compressedFormat) {
            warnOnce("compressed textures are not supported; '" + texture.name + "' renders as white");
            return false;
        }
        if (image.depth() > 1) {
            warnOnce("3D and array textures are not supported; '" + texture.name + "' renders as white");
            return false;
        }
        const int channels = image.channels();
        if (channels < 1 || channels > 4) return false;
        const auto pixels = static_cast<std::size_t>(width) * height;
        const auto needed = pixels * static_cast<std::size_t>(channels);

        // Every texture goes to the GPU as RGBA: 8-bit data as rgba8unorm (or
        // its -srgb twin for colour data, so sampling linearizes as three.js's
        // sRGBToLinear does), float data as rgba16float, which core WebGPU can
        // filter where rgba32float cannot. 16-bit data is either half floats
        // (Type::HalfFloat) or 16-bit integers; core WebGPU filters neither
        // rgba16uint nor rgba16unorm, so the integers are normalised into half
        // floats too, which keeps 11 bits where 8-bit storage would keep 8.
        const bool floating = image.isFloat() || image.isHalfFloat();
        const bool srgb = !floating && texture.colorSpace == ColorSpace::sRGB;
        const auto format = floating ? wgpu::TextureFormat::RGBA16Float :
                            srgb     ? wgpu::TextureFormat::RGBA8UnormSrgb :
                                       wgpu::TextureFormat::RGBA8Unorm;

        auto swizzle = [&](auto read, auto one, auto zero, auto& out) {
            const auto fmt = texture.format;
            for (std::size_t i = 0; i < pixels; ++i) {
                auto* o = &out[i * 4];
                const auto base = i * static_cast<std::size_t>(channels);
                switch (channels) {
                    case 1:
                        if (fmt == Format::Red || fmt == Format::RedInteger) {
                            o[0] = read(base), o[1] = zero, o[2] = zero, o[3] = one;
                        } else if (fmt == Format::Alpha) {
                            o[0] = zero, o[1] = zero, o[2] = zero, o[3] = read(base);
                        } else {
                            o[0] = o[1] = o[2] = read(base), o[3] = one;
                        }
                        break;
                    case 2:
                        if (fmt == Format::RG || fmt == Format::RGInteger) {
                            o[0] = read(base), o[1] = read(base + 1), o[2] = zero, o[3] = one;
                        } else {
                            o[0] = o[1] = o[2] = read(base), o[3] = read(base + 1);
                        }
                        break;
                    case 3:
                        if (fmt == Format::BGR) {
                            o[0] = read(base + 2), o[1] = read(base + 1), o[2] = read(base);
                        } else {
                            o[0] = read(base), o[1] = read(base + 1), o[2] = read(base + 2);
                        }
                        o[3] = one;
                        break;
                    default:
                        if (fmt == Format::BGRA) {
                            o[0] = read(base + 2), o[1] = read(base + 1), o[2] = read(base), o[3] = read(base + 3);
                        } else {
                            o[0] = read(base), o[1] = read(base + 1), o[2] = read(base + 2), o[3] = read(base + 3);
                        }
                        break;
                }
            }
        };

        std::vector<std::uint8_t> bytes8;
        std::vector<std::uint16_t> halves;
        if (image.isFloat()) {
            const auto& data = image.data<float>();
            if (data.size() < needed) return false;
            halves.resize(pixels * 4);
            swizzle([&](std::size_t i) { return toHalf(data[i]); }, toHalf(1.f), toHalf(0.f), halves);
        } else if (image.isHalfFloat()) {
            const auto& data = image.data<std::uint16_t>();
            if (data.size() < needed) return false;
            halves.resize(pixels * 4);
            if (texture.type == Type::HalfFloat) {
                swizzle([&](std::size_t i) { return data[i]; }, toHalf(1.f), toHalf(0.f), halves);
            } else {
                swizzle([&](std::size_t i) { return toHalf(static_cast<float>(data[i]) / 65535.f); }, toHalf(1.f),
                        toHalf(0.f), halves);
            }
        } else {
            const auto& data = image.data<unsigned char>();
            if (data.size() < needed) return false;
            bytes8.resize(pixels * 4);
            swizzle([&](std::size_t i) { return data[i]; }, std::uint8_t{255}, std::uint8_t{0}, bytes8);
        }

        const bool wantMips = forceMipmaps || (texture.generateMipmaps && usesMipmaps(texture.minFilter));
        const auto levels = wantMips ? mipCount(width, height) : 1u;
        if (!entry.texture || entry.width != width || entry.height != height || entry.format != format ||
            entry.mipLevels != levels) {
            wgpu::TextureDescriptor descriptor{};
            descriptor.label = texture.name.empty() ? "threepp texture" : texture.name.c_str();
            descriptor.size = {width, height, 1};
            descriptor.format = format;
            descriptor.mipLevelCount = levels;
            descriptor.usage = wgpu::TextureUsage::TextureBinding | wgpu::TextureUsage::CopyDst |
                               (levels > 1 ? wgpu::TextureUsage::RenderAttachment : wgpu::TextureUsage::None);
            entry.texture = context_->device.CreateTexture(&descriptor);
            entry.view = entry.texture.CreateView();
            entry.width = width;
            entry.height = height;
            entry.format = format;
            entry.mipLevels = levels;
            entry.sampler = nullptr;
        }
        entry.srgb = srgb;

        wgpu::TexelCopyTextureInfo destination{};
        destination.texture = entry.texture;
        wgpu::TexelCopyBufferLayout layout{};
        layout.bytesPerRow = width * (floating ? 8u : 4u);
        layout.rowsPerImage = height;
        const wgpu::Extent3D extent{width, height, 1};
        if (floating) {
            context_->queue.WriteTexture(&destination, halves.data(), halves.size() * sizeof(std::uint16_t), &layout,
                                         &extent);
        } else {
            context_->queue.WriteTexture(&destination, bytes8.data(), bytes8.size(), &layout, &extent);
        }
        if (levels > 1) generateMipmaps(entry);
        return true;
    }

    void Resources::generateMipmaps(TextureEntry& entry) {
        auto pipeline = pipelines_->mipmap(entry.format);
        wgpu::CommandEncoderDescriptor encoderDescriptor{};
        encoderDescriptor.label = "threepp mipmaps";
        auto encoder = context_->device.CreateCommandEncoder(&encoderDescriptor);
        for (std::uint32_t level = 1; level < entry.mipLevels; ++level) {
            wgpu::TextureViewDescriptor sourceView{};
            sourceView.baseMipLevel = level - 1;
            sourceView.mipLevelCount = 1;
            sourceView.dimension = wgpu::TextureViewDimension::e2D;
            wgpu::TextureViewDescriptor targetView = sourceView;
            targetView.baseMipLevel = level;

            std::array<wgpu::BindGroupEntry, 2> entries{};
            entries[0].binding = 0;
            entries[0].textureView = entry.texture.CreateView(&sourceView);
            entries[1].binding = 1;
            entries[1].sampler = defaultSampler;
            wgpu::BindGroupDescriptor group{};
            group.layout = pipelines_->textureSamplerLayout;
            group.entryCount = entries.size();
            group.entries = entries.data();
            auto bindGroup = context_->device.CreateBindGroup(&group);

            wgpu::RenderPassColorAttachment color{};
            color.view = entry.texture.CreateView(&targetView);
            color.loadOp = wgpu::LoadOp::Clear;
            color.storeOp = wgpu::StoreOp::Store;
            wgpu::RenderPassDescriptor pass{};
            pass.label = "threepp mip level";
            pass.colorAttachmentCount = 1;
            pass.colorAttachments = &color;
            auto encoderPass = encoder.BeginRenderPass(&pass);
            encoderPass.SetPipeline(pipeline);
            encoderPass.SetBindGroup(0, bindGroup);
            encoderPass.Draw(3);
            encoderPass.End();
        }
        auto commands = encoder.Finish();
        context_->queue.Submit(1, &commands);
    }

    void Resources::touchGeometry(unsigned id, std::uint64_t frame) {
        if (auto it = geometries_.find(id); it != geometries_.end()) it->second.lastUsed = frame;
    }

    void Resources::touchTexture(const Texture* texture, std::uint64_t frame) {
        if (!texture) return;
        if (auto it = textures_.find(texture->id); it != textures_.end()) it->second.lastUsed = frame;
    }

    void Resources::sweep(std::uint64_t frame) {
        auto stale = [frame](std::uint64_t lastUsed) { return lastUsed + kEvictAfterFrames < frame; };
        std::erase_if(geometries_, [&](const auto& item) { return stale(item.second.lastUsed); });
        std::erase_if(instances_, [&](const auto& item) { return stale(item.second.lastUsed); });
        std::erase_if(textures_, [&](const auto& item) { return stale(item.second.lastUsed); });
    }

    void Resources::beginUniforms() {
        ring_.clear();
    }

    std::uint32_t Resources::pushUniform(const void* data, std::size_t size) {
        const auto offset = alignTo(ring_.size(), ringAlignment_);
        ring_.resize(alignTo(offset + size, 16u));
        std::memcpy(ring_.data() + offset, data, size);
        return static_cast<std::uint32_t>(offset);
    }

    void Resources::flushUniforms() {
        if (ring_.empty()) return;
        // Room past the last block for the largest binding window, so every
        // dynamic offset leaves a full binding inside the buffer.
        const auto required = alignTo(ring_.size(), 256u) + 512u;
        if (!ringBuffer_ || ringBuffer_.GetSize() < required) {
            std::uint64_t size = 64u << 10u;
            while (size < required) size *= 2u;
            wgpu::BufferDescriptor descriptor{};
            descriptor.label = "threepp uniform ring";
            descriptor.size = size;
            descriptor.usage = wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst;
            ringBuffer_ = context_->device.CreateBuffer(&descriptor);
            ++ringGeneration_;
        }
        context_->queue.WriteBuffer(ringBuffer_, 0, ring_.data(), ring_.size());
    }

}// namespace threepp::webgpu
