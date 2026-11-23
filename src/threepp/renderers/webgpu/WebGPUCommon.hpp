// Small helpers shared by the WebGPU backend's translation units.

#ifndef THREEPP_WEBGPU_COMMON_HPP
#define THREEPP_WEBGPU_COMMON_HPP

#include "threepp/core/BufferAttribute.hpp"
#include "threepp/math/Matrix4.hpp"

#include <webgpu/webgpu_cpp.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <unordered_set>

namespace threepp::webgpu {

    constexpr std::uint64_t alignTo(std::uint64_t value, std::uint64_t alignment) {
        return (value + alignment - 1u) / alignment * alignment;
    }

    inline std::string toString(wgpu::StringView view) {
        if (!view.data) return {};
        return view.length == WGPU_STRLEN ? std::string(view.data) : std::string(view.data, view.length);
    }

    // A message that would otherwise repeat every frame (an unsupported object
    // type, a material the backend approximates) is printed the first time.
    inline void warnOnce(const std::string& message) {
        static std::mutex mutex;
        static std::unordered_set<std::string> seen;
        std::lock_guard lock(mutex);
        if (seen.insert(message).second) std::cerr << "threepp WebGPU: " << message << '\n';
    }

    inline void copyMatrix(const Matrix4& m, float* out) {
        std::memcpy(out, m.elements.data(), 16 * sizeof(float));
    }

    // One scalar of an attribute as float, applying the normalized flag. Used by
    // the sensor BVH builder, which walks triangles through the index.
    inline float component(const BufferAttribute& attribute, std::size_t scalarIndex) {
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

    // IEEE half from float, round to nearest. Float environment maps go to the
    // GPU as RGBA16Float: core WebGPU cannot filter 32-bit float textures.
    inline std::uint16_t toHalf(float value) {
        std::uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        const std::uint32_t sign = (bits >> 16u) & 0x8000u;
        const std::int32_t exponent = static_cast<std::int32_t>((bits >> 23u) & 0xffu) - 127 + 15;
        std::uint32_t mantissa = bits & 0x7fffffu;
        if (((bits >> 23u) & 0xffu) == 0xffu) {
            return static_cast<std::uint16_t>(sign | 0x7c00u | (mantissa ? 0x200u : 0u));
        }
        if (exponent >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
        if (exponent <= 0) {
            if (exponent < -10) return static_cast<std::uint16_t>(sign);
            mantissa |= 0x800000u;
            const auto shift = static_cast<std::uint32_t>(14 - exponent);
            std::uint32_t half = mantissa >> shift;
            if ((mantissa >> (shift - 1u)) & 1u) ++half;
            return static_cast<std::uint16_t>(sign | half);
        }
        std::uint32_t half = sign | (static_cast<std::uint32_t>(exponent) << 10u) | (mantissa >> 13u);
        if (mantissa & 0x1000u) ++half;// may carry into the exponent, which is the correct rounding
        return static_cast<std::uint16_t>(half);
    }

}// namespace threepp::webgpu

#endif// THREEPP_WEBGPU_COMMON_HPP
