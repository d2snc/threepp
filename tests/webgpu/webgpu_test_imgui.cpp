// Dear ImGui on WebGPU through ImguiContext: a window drawn at a known place
// changes those pixels and leaves the rest of the image alone, and the font
// atlas goes through the 1.92 texture protocol (created, then updated when a
// larger font size needs new glyphs). The page publishes io.WantCaptureMouse
// in window.__threeppImgui every frame; the harness moves the mouse over the
// window and away from it and reads it.

#include "WebGPUTestPage.hpp"

#include "threepp/cameras/OrthographicCamera.hpp"
#include "threepp/canvas/Canvas.hpp"
#include "threepp/extras/imgui/ImguiContext.hpp"
#include "threepp/renderers/WebGPURenderer.hpp"
#include "threepp/scenes/Scene.hpp"

using namespace threepp;
using namespace webgputest;

namespace {

    EM_JS(void, publishImgui, (int frames, int wantMouse, int wantKeyboard, double mouseX, double mouseY), {
        window.__threeppImgui = {frames: frames, wantCaptureMouse: !!wantMouse, wantCaptureKeyboard: !!wantKeyboard,
                                 mouse: [mouseX, mouseY], window: [40, 40, 240, 160]};
    });

    constexpr int kWidth = 480;
    constexpr int kHeight = 320;

    bool texturesSettled() {
        const auto& textures = ImGui::GetPlatformIO().Textures;
        if (textures.Size == 0) return false;
        for (const ImTextureData* texture: textures) {
            if (texture->Status != ImTextureStatus_OK || texture->TexID == ImTextureID_Invalid) return false;
        }
        return true;
    }

    bool texturesPending() {
        for (const ImTextureData* texture: ImGui::GetPlatformIO().Textures) {
            if (texture->Status == ImTextureStatus_WantCreate || texture->Status == ImTextureStatus_WantUpdates) {
                return true;
            }
        }
        return false;
    }

}// namespace

int main() {
    Canvas canvas(Canvas::Parameters{}.title("webgpu_test_imgui").size(kWidth, kHeight));
    WebGPURenderer renderer(canvas);
    renderer.toneMapping = ToneMapping::None;
    renderer.setClearColor(Color(0xd0e0f0));

    Scene scene;
    OrthographicCamera camera(-1, 1, 1, -1, 0.1f, 10.f);
    camera.position.z = 5;

    float value = 0.5f;
    bool largeText = false;
    ImguiFunctionalContext ui(canvas, renderer, [&] {
        ImGui::SetNextWindowPos(ImVec2(40, 40), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(240, 160), ImGuiCond_Always);
        ImGui::Begin("threepp ImGui");
        ImGui::Text("WebGPU backend");
        ImGui::SliderFloat("value", &value, 0.f, 1.f);
        if (largeText) {
            // A new size bakes new glyphs into the atlas: ImTextureStatus_WantUpdates.
            ImGui::PushFont(nullptr, 34.f);
            ImGui::Text("Large 0123456789");
            ImGui::PopFont();
        }
        ImGui::End();
    });

    Report report;
    int frames = 0;
    bool sawCreate = false, sawUpdate = false, settledAfterUpdate = false;
    bool done = false;
    canvas.animate([&] {
        // Keeps drawing after the verdict: the harness then moves the mouse
        // and reads WantCaptureMouse. The overlay draws the draw data of the previous ui.render(), and
        // with it applies that frame's texture requests.
        renderer.render(scene, camera);
        if (sawUpdate && texturesSettled()) settledAfterUpdate = true;
        ui.render();
        ++frames;
        if (texturesPending()) {
            if (frames <= 2) sawCreate = true;
            if (largeText) sawUpdate = true;
        }
        if (frames == 20) largeText = true;
        const auto& io = ImGui::GetIO();
        publishImgui(frames, io.WantCaptureMouse ? 1 : 0, io.WantCaptureKeyboard ? 1 : 0, io.MousePos.x, io.MousePos.y);

        if (done || frames < 40) return;
        Pixels image{renderer.readRGBPixels(), renderer.outputSize().width(), renderer.outputSize().height()};
        report.check(image.valid() && image.width == kWidth && image.height == kHeight, "readback is valid");
        if (image.valid()) {
            const Rgb clear{0xd0, 0xe0, 0xf0};
            const auto body = image.at(60, 170);
            const auto title = image.at(200, 48);
            const auto outside = image.at(400, 280);
            report.check(difference(body, clear) > 60, "the window body " + body.str() + " covers the clear colour");
            report.check(difference(title, clear) > 60, "the title bar " + title.str() + " covers the clear colour");
            report.check(difference(outside, clear) == 0, "outside the window the clear colour stays: " + outside.str());
            int changed = 0;
            for (int y = 40; y < 200; ++y) {
                for (int x = 40; x < 280; ++x) changed += difference(image.at(x, y), clear) > 20 ? 1 : 0;
            }
            report.check(changed > 240 * 160 * 9 / 10, "the window's rectangle is drawn: " + std::to_string(changed) +
                                                                " of " + std::to_string(240 * 160) + " pixels changed");
        }
        report.check(sawCreate, "the font atlas was created through ImTextureStatus_WantCreate");
        report.check(sawUpdate, "a larger font size asked for atlas updates (ImTextureStatus_WantUpdates)");
        report.check(settledAfterUpdate, "the backend applied them: every texture is OK with a texture id");
        report.note(std::string("backend: ") + (ImGui::GetIO().BackendRendererName ? ImGui::GetIO().BackendRendererName : "?"));
        report.note("status: " + renderer.statusMessage());
        done = true;
        report.publish();
    });
}
