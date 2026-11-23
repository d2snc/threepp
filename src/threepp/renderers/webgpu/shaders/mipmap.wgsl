// One mip level from the one above it: a bilinear tap at the centre of each
// 2x2 footprint is the box filter. sRGB textures are read and written through
// -srgb views, so the average is taken in linear light. Prefixed with
// common.wgsl.

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var sourceSampler: sampler;

@vertex
fn vsMain(@builtin(vertex_index) index: u32) -> FullscreenOut {
    return fullscreenVertex(index);
}

@fragment
fn fsMain(in: FullscreenOut) -> @location(0) vec4f {
    return textureSampleLevel(source, sourceSampler, in.uv, 0.0);
}
