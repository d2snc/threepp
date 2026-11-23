// Shared bits of the WebGPU browser test pages: the verdict protocol of
// tests/webgpu/run_browser_tests.py and pixel helpers for readRGBPixels()
// images (RGB, top row first).

#ifndef THREEPP_WEBGPU_TEST_PAGE_HPP
#define THREEPP_WEBGPU_TEST_PAGE_HPP

#include <emscripten.h>

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace webgputest {

    EM_JS(void, publishVerdict, (int passed, const char* details), {
        window.__threeppTest = {done: true, passed: !!passed, details: JSON.parse(UTF8ToString(details))};
    });

    inline std::string escape(const std::string& text) {
        std::string out;
        for (const char c: text) {
            if (c == '"' || c == '\\') out += '\\';
            if (c == '\n') {
                out += "\\n";
                continue;
            }
            if (static_cast<unsigned char>(c) < 0x20) continue;
            out += c;
        }
        return out;
    }

    struct Rgb {
        int r = 0, g = 0, b = 0;

        [[nodiscard]] std::string str() const {
            std::ostringstream out;
            out << '(' << r << ',' << g << ',' << b << ')';
            return out.str();
        }

        [[nodiscard]] int luminance() const { return (2126 * r + 7152 * g + 722 * b) / 10000; }
    };

    inline int difference(const Rgb& a, const Rgb& b) {
        return std::max({std::abs(a.r - b.r), std::abs(a.g - b.g), std::abs(a.b - b.b)});
    }

    struct Pixels {
        std::vector<unsigned char> rgb;
        int width = 0;
        int height = 0;

        [[nodiscard]] bool valid() const {
            return width > 0 && height > 0 && rgb.size() == static_cast<std::size_t>(width) * height * 3u;
        }

        // x from the left, y from the top.
        [[nodiscard]] Rgb at(int x, int y) const {
            x = std::clamp(x, 0, width - 1);
            y = std::clamp(y, 0, height - 1);
            const auto* p = &rgb[(static_cast<std::size_t>(y) * width + x) * 3u];
            return {p[0], p[1], p[2]};
        }

        // Fractions of the image, (0, 0) top-left.
        [[nodiscard]] Rgb atFraction(float fx, float fy) const {
            return at(static_cast<int>(fx * static_cast<float>(width)), static_cast<int>(fy * static_cast<float>(height)));
        }
    };

    class Report {

    public:
        void check(bool ok, const std::string& what) {
            (ok ? passed_ : failed_).push_back(what);
        }

        void note(const std::string& what) {
            notes_.push_back(what);
        }

        [[nodiscard]] bool passed() const { return failed_.empty(); }

        void publish() const {
            std::ostringstream out;
            auto list = [&](const char* name, const std::vector<std::string>& items) {
                out << '"' << name << "\":[";
                for (std::size_t i = 0; i < items.size(); ++i) out << (i ? "," : "") << '"' << escape(items[i]) << '"';
                out << ']';
            };
            out << '{';
            list("failed", failed_);
            out << ',';
            list("passed", passed_);
            out << ',';
            list("notes", notes_);
            out << '}';
            publishVerdict(passed() ? 1 : 0, out.str().c_str());
        }

    private:
        std::vector<std::string> passed_;
        std::vector<std::string> failed_;
        std::vector<std::string> notes_;
    };

}// namespace webgputest

#endif// THREEPP_WEBGPU_TEST_PAGE_HPP
