
#ifndef THREEPP_IMGUI_HELPER_HPP
#define THREEPP_IMGUI_HELPER_HPP

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#ifdef THREEPP_WITH_VULKAN
#include <imgui_impl_vulkan.h>
#include <threepp/renderers/VulkanRenderer.hpp>
#endif

#ifdef THREEPP_WITH_WEBGPU
#include <imgui_impl_wgpu.h>
#include <threepp/renderers/WebGPURenderer.hpp>
#endif

#include <functional>

#include <threepp/canvas/Canvas.hpp>
#include <threepp/renderers/Renderer.hpp>

class ImguiContext {

public:
    explicit ImguiContext(void* window, bool useOpenGL = true) {
        ImGui::CreateContext();
        if (useOpenGL) {
            ImGui_ImplGlfw_InitForOpenGL(static_cast<GLFWwindow*>(window), true);
#ifdef __EMSCRIPTEN__
            ImGui_ImplOpenGL3_Init("#version 300 es");
#else
            ImGui_ImplOpenGL3_Init("#version 330 core");
#endif
            glInitialized_ = true;
        } else {
            ImGui_ImplGlfw_InitForOther(static_cast<GLFWwindow*>(window), true);
        }

        // Retina uses framebuffer scaling; only scale logical UI coordinates
        // on platforms where the GLFW backend requires it.
        setFontScale(ImGui_ImplGlfw_GetContentScaleForWindow(static_cast<GLFWwindow*>(window)));
    }

    explicit ImguiContext(const threepp::Canvas& canvas)
        : ImguiContext(canvas.windowPtr(), canvas.graphicsApi() == threepp::GraphicsAPI::OpenGL) {
        canvas.onMonitorChange([this, window = static_cast<GLFWwindow*>(canvas.windowPtr())](int) {
            setFontScale(ImGui_ImplGlfw_GetContentScaleForWindow(window));
        });
    }

    ImguiContext(const threepp::Canvas& canvas, threepp::Renderer& renderer)
        : ImguiContext(canvas.windowPtr(), false) {

#ifdef THREEPP_WITH_VULKAN
        if (canvas.graphicsApi() == threepp::GraphicsAPI::Vulkan) {
            vulkanRenderer_ = dynamic_cast<threepp::VulkanRenderer*>(&renderer);
            if (vulkanRenderer_) {
                auto device = static_cast<VkDevice>(vulkanRenderer_->nativeDevice());

                // Small dedicated pool: a single combined-image-sampler is
                // enough for the font atlas; ImGui_ImplVulkan_AddTexture grows
                // it lazily for user textures.
                VkDescriptorPoolSize poolSize{};
                poolSize.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                poolSize.descriptorCount = 16;

                VkDescriptorPoolCreateInfo poolInfo{};
                poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
                poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
                poolInfo.maxSets = 16;
                poolInfo.poolSizeCount = 1;
                poolInfo.pPoolSizes = &poolSize;
                vkCreateDescriptorPool(device, &poolInfo, nullptr, &vulkanDescriptorPool_);

                VkFormat colorFormat = static_cast<VkFormat>(
                        vulkanRenderer_->nativeSwapchainFormat());

                VkPipelineRenderingCreateInfoKHR prCi{};
                prCi.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR;
                prCi.colorAttachmentCount = 1;
                prCi.pColorAttachmentFormats = &colorFormat;

                ImGui_ImplVulkan_InitInfo initInfo{};
                initInfo.ApiVersion = VK_API_VERSION_1_3;
                initInfo.Instance = static_cast<VkInstance>(vulkanRenderer_->nativeInstance());
                initInfo.PhysicalDevice = static_cast<VkPhysicalDevice>(vulkanRenderer_->nativePhysicalDevice());
                initInfo.Device = device;
                initInfo.QueueFamily = vulkanRenderer_->graphicsQueueFamily();
                initInfo.Queue = static_cast<VkQueue>(vulkanRenderer_->nativeGraphicsQueue());
                initInfo.DescriptorPool = vulkanDescriptorPool_;
                initInfo.MinImageCount = 2;
                initInfo.ImageCount = vulkanRenderer_->imageCount();
                initInfo.UseDynamicRendering = true;
                initInfo.PipelineInfoMain.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
                initInfo.PipelineInfoMain.PipelineRenderingCreateInfo = prCi;

                ImGui_ImplVulkan_Init(&initInfo);

                vulkanRenderer_->setOverlayCallback([this](void* commandBuffer) {
                    if (pendingDrawData_) {
                        ImGui_ImplVulkan_RenderDrawData(
                                pendingDrawData_,
                                static_cast<VkCommandBuffer>(commandBuffer));
                    }
                });

                vulkanInitialized_ = true;
            }
        } else
#endif
#ifdef THREEPP_WITH_WEBGPU
        if (canvas.graphicsApi() == threepp::GraphicsAPI::WebGPU) {
            // GLFW stays initialised "for other" (the delegated constructor);
            // ImGui draws at the end of the renderer's output pass, over the
            // tone-mapped image at output resolution.
            webgpuRenderer_ = dynamic_cast<threepp::WebGPURenderer*>(&renderer);
            if (webgpuRenderer_) {
                initWebGpuBackend();
                webgpuRenderer_->setOverlayCallback([this](void* renderPassEncoder) {
                    if (!pendingDrawData_ || !webgpuInitialized_ ||
                        webgpuRenderer_->nativeDevice() != webgpuDevice_) {
                        return;
                    }
                    // The pass covers the output image; map ImGui's display to
                    // exactly that, whatever GLFW reported as framebuffer scale.
                    const auto output = webgpuRenderer_->outputSize();
                    if (pendingDrawData_->DisplaySize.x > 0 && pendingDrawData_->DisplaySize.y > 0) {
                        pendingDrawData_->FramebufferScale =
                                ImVec2(static_cast<float>(output.width()) / pendingDrawData_->DisplaySize.x,
                                       static_cast<float>(output.height()) / pendingDrawData_->DisplaySize.y);
                    }
                    ImGui_ImplWGPU_RenderDrawData(pendingDrawData_,
                                                  static_cast<WGPURenderPassEncoder>(renderPassEncoder));
                });
            }
        } else
#endif
        {
            // GL path — reinitialize for OpenGL (undo the InitForOther from delegated ctor)
            ImGui_ImplGlfw_Shutdown();
            ImGui_ImplGlfw_InitForOpenGL(static_cast<GLFWwindow*>(canvas.windowPtr()), true);
#ifdef __EMSCRIPTEN__
            ImGui_ImplOpenGL3_Init("#version 300 es");
#else
            ImGui_ImplOpenGL3_Init("#version 330 core");
#endif
            glInitialized_ = true;
        }

        canvas.onMonitorChange([this, window = static_cast<GLFWwindow*>(canvas.windowPtr())](int) {
            setFontScale(ImGui_ImplGlfw_GetContentScaleForWindow(window));
        });
    }

    ImguiContext(ImguiContext&&) = delete;
    ImguiContext(const ImguiContext&) = delete;
    ImguiContext& operator=(const ImguiContext&) = delete;

    void render() {
        if (!glInitialized_ && !vulkanInitialized_ && !webgpuInitialized_) return;

        if (!dpiAwareIsConfigured_) {

            ImGuiStyle& style = ImGui::GetStyle();
            style = ImGuiStyle();
            style.FontScaleDpi = dpiScale_;
            style.ScaleAllSizes(dpiScale_);

            dpiAwareIsConfigured_ = true;
        }

        if (glInitialized_) ImGui_ImplOpenGL3_NewFrame();
#ifdef THREEPP_WITH_VULKAN
        if (vulkanInitialized_) ImGui_ImplVulkan_NewFrame();
#endif
#ifdef THREEPP_WITH_WEBGPU
        if (webgpuInitialized_) {
            // After a device loss the renderer works on a new device: the
            // backend's pipeline and textures belong to the old one.
            if (webgpuRenderer_->nativeDevice() != webgpuDevice_) {
                pendingDrawData_ = nullptr;
                ImGui_ImplWGPU_Shutdown();
                webgpuInitialized_ = false;
                initWebGpuBackend();
            }
            if (webgpuInitialized_) ImGui_ImplWGPU_NewFrame();
        }
#endif
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        onRender();

        ImGui::Render();

        if (glInitialized_) {
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        }
#ifdef THREEPP_WITH_VULKAN
        if (vulkanInitialized_) {
            pendingDrawData_ = ImGui::GetDrawData();
        }
#endif
#ifdef THREEPP_WITH_WEBGPU
        if (webgpuInitialized_) {
            pendingDrawData_ = ImGui::GetDrawData();
        }
#endif
    }

    virtual ~ImguiContext() {
        if (glInitialized_) ImGui_ImplOpenGL3_Shutdown();
#ifdef THREEPP_WITH_VULKAN
        if (vulkanInitialized_) {
            if (vulkanRenderer_) vulkanRenderer_->setOverlayCallback(nullptr);
            // Drain any pending GPU work before tearing down ImGui's
            // descriptor sets / pipelines.
            vkDeviceWaitIdle(static_cast<VkDevice>(vulkanRenderer_->nativeDevice()));
            ImGui_ImplVulkan_Shutdown();
            if (vulkanDescriptorPool_) {
                vkDestroyDescriptorPool(
                        static_cast<VkDevice>(vulkanRenderer_->nativeDevice()),
                        vulkanDescriptorPool_, nullptr);
            }
        }
#endif
#ifdef THREEPP_WITH_WEBGPU
        if (webgpuRenderer_) webgpuRenderer_->setOverlayCallback(nullptr);
        // WebGPU objects are reference counted: work already submitted keeps
        // what it uses alive, so no wait is needed here.
        if (webgpuInitialized_) ImGui_ImplWGPU_Shutdown();
#endif
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
    }

    void setFontScale(float scale) {
        dpiAwareIsConfigured_ = false;
        dpiScale_ = scale;
    }

    [[nodiscard]] float dpiScale() const {
        return dpiScale_;
    }

protected:
    virtual void onRender() = 0;

private:
    bool glInitialized_ = false;
    bool vulkanInitialized_ = false;
    bool webgpuInitialized_ = false;
    bool dpiAwareIsConfigured_ = true;
    float dpiScale_ = 1.f;
    ImDrawData* pendingDrawData_ = nullptr;
#ifdef THREEPP_WITH_VULKAN
    threepp::VulkanRenderer* vulkanRenderer_ = nullptr;
    VkDescriptorPool vulkanDescriptorPool_ = VK_NULL_HANDLE;
#endif
#ifdef THREEPP_WITH_WEBGPU
    threepp::WebGPURenderer* webgpuRenderer_ = nullptr;
    void* webgpuDevice_ = nullptr;// the device the backend was initialised on

    void initWebGpuBackend() {
        auto* device = static_cast<WGPUDevice>(webgpuRenderer_->nativeDevice());
        if (!device) return;
        ImGui_ImplWGPU_InitInfo info;
        info.Device = device;
        info.RenderTargetFormat = static_cast<WGPUTextureFormat>(webgpuRenderer_->outputFormat());
        info.DepthStencilFormat = WGPUTextureFormat_Undefined;
        ImGui_ImplWGPU_Init(&info);
        webgpuDevice_ = device;
        webgpuInitialized_ = true;
    }
#endif
};

class ImguiFunctionalContext: public ImguiContext {

public:
    explicit ImguiFunctionalContext(void* window, std::function<void()> f)
        : ImguiContext(window),
          f_(std::move(f)) {}

    explicit ImguiFunctionalContext(const threepp::Canvas& canvas, std::function<void()> f)
        : ImguiContext(canvas),
          f_(std::move(f)) {}

    ImguiFunctionalContext(const threepp::Canvas& canvas, threepp::Renderer& renderer, std::function<void()> f)
        : ImguiContext(canvas, renderer),
          f_(std::move(f)) {}

protected:
    void onRender() override {
        f_();
    }

private:
    std::function<void()> f_;
};

#endif//THREEPP_IMGUI_HELPER_HPP
