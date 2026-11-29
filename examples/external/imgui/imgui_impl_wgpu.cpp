// dear imgui: Renderer for WebGPU, written for threepp against Emdawnwebgpu
// and the ImGui 1.92 texture protocol (ImGuiBackendFlags_RendererHasTextures).
// See imgui_impl_wgpu.h for the interface.
//
// Notes on WebGPU specifics:
// - Queue writes (WriteBuffer, WriteTexture) are ordered with the queue's
//   submissions, so one vertex and one index buffer serve every frame: a frame
//   in flight keeps reading what was written before it was submitted.
// - A texture ImGui no longer wants is released, not destroyed: a command
//   buffer recorded but not yet submitted may still reference it, and the
//   browser frees it once nothing does.
// - Index data is uploaded padded to 4 bytes, as WriteBuffer requires.

#include "imgui.h"
#ifndef IMGUI_DISABLE
#include "imgui_impl_wgpu.h"

#include <webgpu/webgpu_cpp.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace {

    const char* kShaderSource = R"WGSL(
struct Uniforms {
    mvp: mat4x4f,
    gamma: f32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var fontSampler: sampler;
@group(1) @binding(0) var fontTexture: texture_2d<f32>;

struct VertexInput {
    @location(0) position: vec2f,
    @location(1) uv: vec2f,
    @location(2) color: vec4f,
};

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) color: vec4f,
    @location(1) uv: vec2f,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.position = uniforms.mvp * vec4f(in.position, 0.0, 1.0);
    out.color = in.color;
    out.uv = in.uv;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    let color = in.color * textureSample(fontTexture, fontSampler, in.uv);
    let corrected = pow(color.rgb, vec3f(uniforms.gamma));
    return vec4f(corrected, color.a);
}
)WGSL";

    struct Uniforms {
        float mvp[4][4];
        float gamma;
        float padding[3];
    };
    static_assert(sizeof(Uniforms) == 80);

    struct BackendTexture {
        wgpu::Texture texture;
        wgpu::TextureView view;
    };

    struct BackendData {
        ImGui_ImplWGPU_InitInfo initInfo;
        wgpu::Device device;
        wgpu::Queue queue;
        wgpu::TextureFormat renderTargetFormat = wgpu::TextureFormat::Undefined;
        wgpu::TextureFormat depthStencilFormat = wgpu::TextureFormat::Undefined;
        wgpu::RenderPipeline pipeline;
        wgpu::BindGroupLayout commonLayout;
        wgpu::BindGroupLayout imageLayout;
        wgpu::Buffer uniforms;
        wgpu::Sampler sampler;
        wgpu::BindGroup commonBindGroup;
        wgpu::Buffer vertexBuffer;
        wgpu::Buffer indexBuffer;
        std::uint64_t vertexBufferSize = 0;
        std::uint64_t indexBufferSize = 0;
        std::vector<ImDrawVert> vertices;
        std::vector<ImDrawIdx> indices;
        // One bind group per texture view (font atlas or user texture).
        std::unordered_map<WGPUTextureView, wgpu::BindGroup> imageBindGroups;
    };

    // Backend data stored in io.BackendRendererUserData to allow support for multiple Dear ImGui contexts.
    BackendData* backendData() {
        return ImGui::GetCurrentContext() ? static_cast<BackendData*>(ImGui::GetIO().BackendRendererUserData) : nullptr;
    }

    bool isSrgb(wgpu::TextureFormat format) {
        switch (format) {
            case wgpu::TextureFormat::RGBA8UnormSrgb:
            case wgpu::TextureFormat::BGRA8UnormSrgb:
                return true;
            default:
                return false;
        }
    }

    wgpu::BindGroup imageBindGroup(BackendData& bd, WGPUTextureView view) {
        if (auto it = bd.imageBindGroups.find(view); it != bd.imageBindGroups.end()) return it->second;
        wgpu::BindGroupEntry entry{};
        entry.binding = 0;
        entry.textureView = wgpu::TextureView(view);
        wgpu::BindGroupDescriptor descriptor{};
        descriptor.label = "imgui image bind group";
        descriptor.layout = bd.imageLayout;
        descriptor.entryCount = 1;
        descriptor.entries = &entry;
        auto group = bd.device.CreateBindGroup(&descriptor);
        bd.imageBindGroups.emplace(view, group);
        return group;
    }

    void setupRenderState(BackendData& bd, ImDrawData* drawData, wgpu::RenderPassEncoder& pass, int fbWidth,
                          int fbHeight) {
        // Orthographic projection from DisplayPos (top-left) to DisplayPos + DisplaySize.
        const float L = drawData->DisplayPos.x;
        const float R = drawData->DisplayPos.x + drawData->DisplaySize.x;
        const float T = drawData->DisplayPos.y;
        const float B = drawData->DisplayPos.y + drawData->DisplaySize.y;
        Uniforms uniforms{{{2.0f / (R - L), 0.0f, 0.0f, 0.0f},
                           {0.0f, 2.0f / (T - B), 0.0f, 0.0f},
                           {0.0f, 0.0f, 0.5f, 0.0f},
                           {(R + L) / (L - R), (T + B) / (B - T), 0.5f, 1.0f}},
                          isSrgb(bd.renderTargetFormat) ? 2.2f : 1.0f,
                          {}};
        bd.queue.WriteBuffer(bd.uniforms, 0, &uniforms, sizeof(uniforms));

        pass.SetViewport(0, 0, static_cast<float>(fbWidth), static_cast<float>(fbHeight), 0, 1);
        pass.SetVertexBuffer(0, bd.vertexBuffer, 0, bd.vertexBufferSize);
        pass.SetIndexBuffer(bd.indexBuffer, sizeof(ImDrawIdx) == 2 ? wgpu::IndexFormat::Uint16 : wgpu::IndexFormat::Uint32,
                            0, bd.indexBufferSize);
        pass.SetPipeline(bd.pipeline);
        pass.SetBindGroup(0, bd.commonBindGroup);
        const wgpu::Color blend{0, 0, 0, 0};
        pass.SetBlendConstant(&blend);
    }

    void destroyTexture(ImTextureData* tex) {
        if (auto* backend = static_cast<BackendTexture*>(tex->BackendUserData)) {
            if (auto* bd = backendData()) bd->imageBindGroups.erase(backend->view.Get());
            IM_DELETE(backend);
        }
        // Clear identifiers and mark as destroyed (in order to allow e.g. calling InvalidateDeviceObjects while running)
        tex->SetTexID(ImTextureID_Invalid);
        tex->BackendUserData = nullptr;
        tex->SetStatus(ImTextureStatus_Destroyed);
    }

    void uploadRect(BackendData& bd, ImTextureData* tex, const BackendTexture& backend, int x, int y, int w, int h) {
        if (w <= 0 || h <= 0) return;
        wgpu::TexelCopyTextureInfo destination{};
        destination.texture = backend.texture;
        destination.origin = {static_cast<std::uint32_t>(x), static_cast<std::uint32_t>(y), 0};
        wgpu::TexelCopyBufferLayout layout{};
        layout.offset = 0;
        layout.bytesPerRow = static_cast<std::uint32_t>(tex->GetPitch());
        layout.rowsPerImage = static_cast<std::uint32_t>(h);
        const wgpu::Extent3D extent{static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(h), 1};
        const auto bytes = static_cast<std::size_t>(tex->GetPitch()) * static_cast<std::size_t>(h - 1) +
                           static_cast<std::size_t>(w) * static_cast<std::size_t>(tex->BytesPerPixel);
        bd.queue.WriteTexture(&destination, tex->GetPixelsAt(x, y), bytes, &layout, &extent);
    }

}// namespace

void ImGui_ImplWGPU_UpdateTexture(ImTextureData* tex)
{
    BackendData* bd = backendData();
    if (!bd) return;
    if (tex->Status == ImTextureStatus_WantCreate)
    {
        // Create and upload new texture to graphics system
        IM_ASSERT(tex->TexID == ImTextureID_Invalid && tex->BackendUserData == nullptr);
        IM_ASSERT(tex->Format == ImTextureFormat_RGBA32);
        auto* backend = IM_NEW(BackendTexture)();
        wgpu::TextureDescriptor descriptor{};
        descriptor.label = "imgui texture";
        descriptor.dimension = wgpu::TextureDimension::e2D;
        descriptor.size = {static_cast<std::uint32_t>(tex->Width), static_cast<std::uint32_t>(tex->Height), 1};
        descriptor.format = wgpu::TextureFormat::RGBA8Unorm;
        descriptor.mipLevelCount = 1;
        descriptor.sampleCount = 1;
        descriptor.usage = wgpu::TextureUsage::CopyDst | wgpu::TextureUsage::TextureBinding;
        backend->texture = bd->device.CreateTexture(&descriptor);
        backend->view = backend->texture.CreateView();
        uploadRect(*bd, tex, *backend, 0, 0, tex->Width, tex->Height);

        // Store identifiers
        tex->SetTexID(static_cast<ImTextureID>(reinterpret_cast<intptr_t>(backend->view.Get())));
        tex->BackendUserData = backend;
        tex->SetStatus(ImTextureStatus_OK);
    }
    else if (tex->Status == ImTextureStatus_WantUpdates)
    {
        // Update selected blocks. We only ever write to textures regions which have never been used before!
        auto* backend = static_cast<BackendTexture*>(tex->BackendUserData);
        IM_ASSERT(backend != nullptr);
        for (const ImTextureRect& r : tex->Updates)
            uploadRect(*bd, tex, *backend, r.x, r.y, r.w, r.h);
        tex->SetStatus(ImTextureStatus_OK);
    }
    else if (tex->Status == ImTextureStatus_WantDestroy && tex->UnusedFrames > 0)
    {
        destroyTexture(tex);
    }
}

void ImGui_ImplWGPU_RenderDrawData(ImDrawData* draw_data, WGPURenderPassEncoder pass_encoder)
{
    // Avoid rendering when minimized, scale coordinates for retina displays (screen coordinates != framebuffer coordinates)
    const int fb_width = static_cast<int>(draw_data->DisplaySize.x * draw_data->FramebufferScale.x);
    const int fb_height = static_cast<int>(draw_data->DisplaySize.y * draw_data->FramebufferScale.y);
    if (fb_width <= 0 || fb_height <= 0)
        return;

    BackendData* bd = backendData();
    if (!bd || !bd->pipeline)
        return;

    // Catch up with texture updates. Most of the times, the list will have 1 element with an OK status, aka nothing to do.
    // (This almost always points to ImGui::GetPlatformIO().Textures[] but is part of ImDrawData to allow overriding or disabling texture updates).
    if (draw_data->Textures != nullptr)
        for (ImTextureData* tex : *draw_data->Textures)
            if (tex->Status != ImTextureStatus_OK)
                ImGui_ImplWGPU_UpdateTexture(tex);

    if (draw_data->CmdLists.Size == 0 || draw_data->TotalVtxCount <= 0 || draw_data->TotalIdxCount <= 0)
        return;

    // Gather every list into one vertex and one index upload.
    bd->vertices.clear();
    bd->indices.clear();
    for (const ImDrawList* draw_list : draw_data->CmdLists)
    {
        bd->vertices.insert(bd->vertices.end(), draw_list->VtxBuffer.Data, draw_list->VtxBuffer.Data + draw_list->VtxBuffer.Size);
        bd->indices.insert(bd->indices.end(), draw_list->IdxBuffer.Data, draw_list->IdxBuffer.Data + draw_list->IdxBuffer.Size);
    }
    const std::uint64_t vertexBytes = bd->vertices.size() * sizeof(ImDrawVert);
    const std::uint64_t indexBytes = (bd->indices.size() * sizeof(ImDrawIdx) + 3u) & ~std::uint64_t{3};
    bd->indices.resize((indexBytes + sizeof(ImDrawIdx) - 1u) / sizeof(ImDrawIdx), 0);

    // Grow the buffers with headroom, as the other backends do.
    if (!bd->vertexBuffer || bd->vertexBufferSize < vertexBytes)
    {
        bd->vertexBufferSize = (vertexBytes + 5000 * sizeof(ImDrawVert) + 3u) & ~std::uint64_t{3};
        wgpu::BufferDescriptor descriptor{};
        descriptor.label = "imgui vertex buffer";
        descriptor.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::Vertex;
        descriptor.size = bd->vertexBufferSize;
        bd->vertexBuffer = bd->device.CreateBuffer(&descriptor);
    }
    if (!bd->indexBuffer || bd->indexBufferSize < indexBytes)
    {
        bd->indexBufferSize = (indexBytes + 10000 * sizeof(ImDrawIdx) + 3u) & ~std::uint64_t{3};
        wgpu::BufferDescriptor descriptor{};
        descriptor.label = "imgui index buffer";
        descriptor.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::Index;
        descriptor.size = bd->indexBufferSize;
        bd->indexBuffer = bd->device.CreateBuffer(&descriptor);
    }
    bd->queue.WriteBuffer(bd->vertexBuffer, 0, bd->vertices.data(), vertexBytes);
    bd->queue.WriteBuffer(bd->indexBuffer, 0, bd->indices.data(), indexBytes);

    wgpu::RenderPassEncoder pass(pass_encoder);
    setupRenderState(*bd, draw_data, pass, fb_width, fb_height);

    // Setup render state structure (for callbacks and custom texture bindings)
    ImGuiPlatformIO& platform_io = ImGui::GetPlatformIO();
    ImGui_ImplWGPU_RenderState render_state;
    render_state.Device = bd->device.Get();
    render_state.RenderPassEncoder = pass_encoder;
    platform_io.Renderer_RenderState = &render_state;

    // Render command lists
    // (Because we merged all buffers into a single one, we maintain our own offset into them)
    int global_vtx_offset = 0;
    int global_idx_offset = 0;
    const ImVec2 clip_scale = draw_data->FramebufferScale;
    const ImVec2 clip_off = draw_data->DisplayPos;
    for (const ImDrawList* draw_list : draw_data->CmdLists)
    {
        for (int cmd_i = 0; cmd_i < draw_list->CmdBuffer.Size; cmd_i++)
        {
            const ImDrawCmd* pcmd = &draw_list->CmdBuffer[cmd_i];
            if (pcmd->UserCallback != nullptr)
            {
                // User callback, registered via ImDrawList::AddCallback()
                // (ImDrawCallback_ResetRenderState is a special callback value used by the user to request the renderer to reset render state.)
                if (pcmd->UserCallback == ImDrawCallback_ResetRenderState)
                    setupRenderState(*bd, draw_data, pass, fb_width, fb_height);
                else
                    pcmd->UserCallback(draw_list, pcmd);
                continue;
            }
            const ImTextureID tex_id = pcmd->GetTexID();
            if (tex_id == ImTextureID_Invalid)
                continue;
            pass.SetBindGroup(1, imageBindGroup(*bd, reinterpret_cast<WGPUTextureView>(static_cast<intptr_t>(tex_id))));

            // Project scissor/clipping rectangles into framebuffer space, clamped to it
            const float min_x = std::max((pcmd->ClipRect.x - clip_off.x) * clip_scale.x, 0.0f);
            const float min_y = std::max((pcmd->ClipRect.y - clip_off.y) * clip_scale.y, 0.0f);
            const float max_x = std::min((pcmd->ClipRect.z - clip_off.x) * clip_scale.x, static_cast<float>(fb_width));
            const float max_y = std::min((pcmd->ClipRect.w - clip_off.y) * clip_scale.y, static_cast<float>(fb_height));
            if (max_x <= min_x || max_y <= min_y)
                continue;
            pass.SetScissorRect(static_cast<std::uint32_t>(min_x), static_cast<std::uint32_t>(min_y),
                                static_cast<std::uint32_t>(max_x - min_x), static_cast<std::uint32_t>(max_y - min_y));
            pass.DrawIndexed(pcmd->ElemCount, 1, pcmd->IdxOffset + global_idx_offset,
                             static_cast<std::int32_t>(pcmd->VtxOffset) + global_vtx_offset, 0);
        }
        global_idx_offset += draw_list->IdxBuffer.Size;
        global_vtx_offset += draw_list->VtxBuffer.Size;
    }
    // The pass outlives this call (the renderer ends it): leave the scissor
    // covering the whole target for whatever it records next.
    pass.SetScissorRect(0, 0, static_cast<std::uint32_t>(fb_width), static_cast<std::uint32_t>(fb_height));
    platform_io.Renderer_RenderState = nullptr;
}

bool ImGui_ImplWGPU_CreateDeviceObjects()
{
    BackendData* bd = backendData();
    if (!bd || !bd->device)
        return false;
    if (bd->pipeline)
        ImGui_ImplWGPU_InvalidateDeviceObjects();

    wgpu::ShaderSourceWGSL wgsl{};
    wgsl.code = kShaderSource;
    wgpu::ShaderModuleDescriptor moduleDescriptor{};
    moduleDescriptor.label = "imgui shader";
    moduleDescriptor.nextInChain = &wgsl;
    wgpu::ShaderModule module = bd->device.CreateShaderModule(&moduleDescriptor);

    std::array<wgpu::BindGroupLayoutEntry, 2> commonEntries{};
    commonEntries[0].binding = 0;
    commonEntries[0].visibility = wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Fragment;
    commonEntries[0].buffer.type = wgpu::BufferBindingType::Uniform;
    commonEntries[0].buffer.minBindingSize = sizeof(Uniforms);
    commonEntries[1].binding = 1;
    commonEntries[1].visibility = wgpu::ShaderStage::Fragment;
    commonEntries[1].sampler.type = wgpu::SamplerBindingType::Filtering;
    wgpu::BindGroupLayoutDescriptor commonLayout{};
    commonLayout.label = "imgui common layout";
    commonLayout.entryCount = commonEntries.size();
    commonLayout.entries = commonEntries.data();
    bd->commonLayout = bd->device.CreateBindGroupLayout(&commonLayout);

    wgpu::BindGroupLayoutEntry imageEntry{};
    imageEntry.binding = 0;
    imageEntry.visibility = wgpu::ShaderStage::Fragment;
    imageEntry.texture.sampleType = wgpu::TextureSampleType::Float;
    imageEntry.texture.viewDimension = wgpu::TextureViewDimension::e2D;
    wgpu::BindGroupLayoutDescriptor imageLayout{};
    imageLayout.label = "imgui image layout";
    imageLayout.entryCount = 1;
    imageLayout.entries = &imageEntry;
    bd->imageLayout = bd->device.CreateBindGroupLayout(&imageLayout);

    const std::array<wgpu::BindGroupLayout, 2> layouts{bd->commonLayout, bd->imageLayout};
    wgpu::PipelineLayoutDescriptor pipelineLayout{};
    pipelineLayout.label = "imgui pipeline layout";
    pipelineLayout.bindGroupLayoutCount = layouts.size();
    pipelineLayout.bindGroupLayouts = layouts.data();

    std::array<wgpu::VertexAttribute, 3> attributes{{
            {nullptr, wgpu::VertexFormat::Float32x2, offsetof(ImDrawVert, pos), 0},
            {nullptr, wgpu::VertexFormat::Float32x2, offsetof(ImDrawVert, uv), 1},
            {nullptr, wgpu::VertexFormat::Unorm8x4, offsetof(ImDrawVert, col), 2},
    }};
    wgpu::VertexBufferLayout vertexLayout{};
    vertexLayout.arrayStride = sizeof(ImDrawVert);
    vertexLayout.stepMode = wgpu::VertexStepMode::Vertex;
    vertexLayout.attributeCount = attributes.size();
    vertexLayout.attributes = attributes.data();

    // Straight alpha over the target: colour src * a + dst * (1 - a), alpha
    // a + dst alpha * (1 - a). Over a premultiplied target that is exactly
    // premultiplied "over", so a see-through canvas composites correctly.
    wgpu::BlendState blend{};
    blend.color.operation = wgpu::BlendOperation::Add;
    blend.color.srcFactor = wgpu::BlendFactor::SrcAlpha;
    blend.color.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;
    blend.alpha.operation = wgpu::BlendOperation::Add;
    blend.alpha.srcFactor = wgpu::BlendFactor::One;
    blend.alpha.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;
    wgpu::ColorTargetState target{};
    target.format = bd->renderTargetFormat;
    target.blend = &blend;
    target.writeMask = wgpu::ColorWriteMask::All;
    wgpu::FragmentState fragment{};
    fragment.module = module;
    fragment.entryPoint = "fs_main";
    fragment.targetCount = 1;
    fragment.targets = &target;

    wgpu::DepthStencilState depth{};
    depth.format = bd->depthStencilFormat;
    depth.depthWriteEnabled = wgpu::OptionalBool::False;
    depth.depthCompare = wgpu::CompareFunction::Always;

    wgpu::RenderPipelineDescriptor descriptor{};
    descriptor.label = "imgui pipeline";
    descriptor.layout = bd->device.CreatePipelineLayout(&pipelineLayout);
    descriptor.vertex.module = module;
    descriptor.vertex.entryPoint = "vs_main";
    descriptor.vertex.bufferCount = 1;
    descriptor.vertex.buffers = &vertexLayout;
    descriptor.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
    descriptor.primitive.frontFace = wgpu::FrontFace::CW;
    descriptor.primitive.cullMode = wgpu::CullMode::None;
    descriptor.multisample.count = bd->initInfo.PipelineMultisampleState.count;
    descriptor.multisample.mask = bd->initInfo.PipelineMultisampleState.mask;
    descriptor.multisample.alphaToCoverageEnabled = bd->initInfo.PipelineMultisampleState.alphaToCoverageEnabled != 0;
    descriptor.depthStencil = bd->depthStencilFormat == wgpu::TextureFormat::Undefined ? nullptr : &depth;
    descriptor.fragment = &fragment;
    bd->pipeline = bd->device.CreateRenderPipeline(&descriptor);

    wgpu::BufferDescriptor uniforms{};
    uniforms.label = "imgui uniforms";
    uniforms.usage = wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::Uniform;
    uniforms.size = sizeof(Uniforms);
    bd->uniforms = bd->device.CreateBuffer(&uniforms);

    // Bilinear sampling is required by default. Set 'io.Fonts->Flags |= ImFontAtlasFlags_NoBakedLines' or 'style.AntiAliasedLinesUseTex = false' to allow point/nearest sampling.
    wgpu::SamplerDescriptor sampler{};
    sampler.label = "imgui sampler";
    sampler.minFilter = wgpu::FilterMode::Linear;
    sampler.magFilter = wgpu::FilterMode::Linear;
    sampler.mipmapFilter = wgpu::MipmapFilterMode::Linear;
    sampler.addressModeU = wgpu::AddressMode::ClampToEdge;
    sampler.addressModeV = wgpu::AddressMode::ClampToEdge;
    sampler.addressModeW = wgpu::AddressMode::ClampToEdge;
    sampler.maxAnisotropy = 1;
    bd->sampler = bd->device.CreateSampler(&sampler);

    std::array<wgpu::BindGroupEntry, 2> entries{};
    entries[0].binding = 0;
    entries[0].buffer = bd->uniforms;
    entries[0].size = sizeof(Uniforms);
    entries[1].binding = 1;
    entries[1].sampler = bd->sampler;
    wgpu::BindGroupDescriptor group{};
    group.label = "imgui common bind group";
    group.layout = bd->commonLayout;
    group.entryCount = entries.size();
    group.entries = entries.data();
    bd->commonBindGroup = bd->device.CreateBindGroup(&group);
    return true;
}

void ImGui_ImplWGPU_InvalidateDeviceObjects()
{
    BackendData* bd = backendData();
    if (!bd)
        return;

    // Destroy all textures
    for (ImTextureData* tex : ImGui::GetPlatformIO().Textures)
        if (tex->RefCount == 1)
            destroyTexture(tex);

    bd->imageBindGroups.clear();
    bd->pipeline = nullptr;
    bd->commonBindGroup = nullptr;
    bd->commonLayout = nullptr;
    bd->imageLayout = nullptr;
    bd->uniforms = nullptr;
    bd->sampler = nullptr;
    bd->vertexBuffer = nullptr;
    bd->indexBuffer = nullptr;
    bd->vertexBufferSize = bd->indexBufferSize = 0;
}

bool ImGui_ImplWGPU_Init(ImGui_ImplWGPU_InitInfo* init_info)
{
    ImGuiIO& io = ImGui::GetIO();
    IMGUI_CHECKVERSION();
    IM_ASSERT(io.BackendRendererUserData == nullptr && "Already initialized a renderer backend!");
    IM_ASSERT(init_info && init_info->Device && "ImGui_ImplWGPU_Init needs a device");

    // Setup backend capabilities flags
    auto* bd = IM_NEW(BackendData)();
    io.BackendRendererUserData = static_cast<void*>(bd);
    io.BackendRendererName = "imgui_impl_webgpu";
    io.BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset;  // We can honor the ImDrawCmd::VtxOffset field, allowing for large meshes.
    io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;   // We can honor ImGuiPlatformIO::Textures[] requests during render.

    bd->initInfo = *init_info;
    bd->device = wgpu::Device(init_info->Device);
    bd->queue = bd->device.GetQueue();
    bd->renderTargetFormat = static_cast<wgpu::TextureFormat>(init_info->RenderTargetFormat);
    bd->depthStencilFormat = static_cast<wgpu::TextureFormat>(init_info->DepthStencilFormat);

    wgpu::Limits limits{};
    bd->device.GetLimits(&limits);
    ImGuiPlatformIO& platform_io = ImGui::GetPlatformIO();
    platform_io.Renderer_TextureMaxWidth = platform_io.Renderer_TextureMaxHeight =
            static_cast<int>(std::max<std::uint32_t>(limits.maxTextureDimension2D, 2048u));
    return true;
}

void ImGui_ImplWGPU_Shutdown()
{
    BackendData* bd = backendData();
    IM_ASSERT(bd != nullptr && "No renderer backend to shutdown, or already shutdown?");
    ImGuiIO& io = ImGui::GetIO();
    ImGuiPlatformIO& platform_io = ImGui::GetPlatformIO();

    ImGui_ImplWGPU_InvalidateDeviceObjects();
    io.BackendRendererName = nullptr;
    io.BackendRendererUserData = nullptr;
    io.BackendFlags &= ~(ImGuiBackendFlags_RendererHasVtxOffset | ImGuiBackendFlags_RendererHasTextures);
    platform_io.ClearRendererHandlers();
    IM_DELETE(bd);
}

void ImGui_ImplWGPU_NewFrame()
{
    BackendData* bd = backendData();
    IM_ASSERT(bd != nullptr && "Context or backend not initialized! Did you call ImGui_ImplWGPU_Init()?");
    if (!bd->pipeline)
        ImGui_ImplWGPU_CreateDeviceObjects();
}

#endif // #ifndef IMGUI_DISABLE
