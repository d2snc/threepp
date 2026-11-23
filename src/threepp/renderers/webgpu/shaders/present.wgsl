// Resolves the HDR scene target into the output image: exposure, tone mapping
// and the output colour space encode. Prefixed with common.wgsl.
//
// The scene target is cleared with alpha 0 and surfaces write coverage into
// alpha. Uncovered pixels show the clear colour encoded but not tone-mapped,
// which is what three.js does when it clears the screen; partly covered pixels
// (blended over the clear colour) are separated back into surface and clear
// colour and blended after tone mapping, as three.js blends in output space.
// The canvas is premultiplied: a clear alpha below 1 leaves uncovered pixels
// see-through, as setClearColor(color, alpha) does with WebGLRenderer.

struct Present {
    clearColor: vec4f,// linear rgb, a: clear alpha
    mode: vec4u,// x: tone mapping code, y: 1 for sRGB output
    params: vec4f,// x: exposure
};

@group(0) @binding(0) var sceneColor: texture_2d<f32>;
@group(0) @binding(1) var sceneSampler: sampler;
@group(0) @binding(2) var<uniform> present: Present;

@vertex
fn vsMain(@builtin(vertex_index) index: u32) -> FullscreenOut {
    return fullscreenVertex(index);
}

fn encodeOutput(c: vec3f) -> vec3f {
    return select(c, linearToSrgb(c), present.mode.y != 0u);
}

@fragment
fn fsMain(in: FullscreenOut) -> @location(0) vec4f {
    let c = textureSampleLevel(sceneColor, sceneSampler, in.uv, 0.0);
    let clearEncoded = encodeOutput(present.clearColor.rgb);
    let clearAlpha = present.clearColor.a;
    let coverage = saturate(c.a);
    if (coverage <= 0.0) {
        return vec4f(clearEncoded * clearAlpha, clearAlpha);
    }
    let surface = max((c.rgb - present.clearColor.rgb * (1.0 - coverage)) / coverage, vec3f(0.0));
    let shaded = encodeOutput(toneMap(surface, present.mode.x, present.params.x));
    let background = clearAlpha * (1.0 - coverage);
    return vec4f(shaded * coverage + clearEncoded * background, coverage + background);
}
