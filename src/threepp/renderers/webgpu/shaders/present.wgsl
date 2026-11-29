// Resolves the HDR image into the output image: contrast-adaptive sharpening,
// exposure, tone mapping and the output colour space encode. The source is the
// temporal resolve's history at output resolution, or the scene target itself
// when the resolve is off (sampled bilinearly when the sizes differ).
// Prefixed with common.wgsl.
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
    params: vec4f,// x: exposure, y: sharpness (0: off)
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

// Luminance through a reversible tone curve, so a bright highlight does not
// set the sharpening of everything around it.
fn casLuma(c: vec4f) -> f32 {
    let l = dot(c.rgb, vec3f(0.2126, 0.7152, 0.0722));
    return l / (1.0 + l);
}

// AMD FidelityFX CAS on the cross of the four neighbours, with one weight for
// all channels: a linear combination keeps colour and coverage consistent with
// each other, which the coverage separation below relies on.
fn sharpen(uv: vec2f, centre: vec4f, sharpness: f32) -> vec4f {
    let texel = 1.0 / vec2f(textureDimensions(sceneColor));
    let north = textureSampleLevel(sceneColor, sceneSampler, uv + vec2f(0.0, -texel.y), 0.0);
    let south = textureSampleLevel(sceneColor, sceneSampler, uv + vec2f(0.0, texel.y), 0.0);
    let west = textureSampleLevel(sceneColor, sceneSampler, uv + vec2f(-texel.x, 0.0), 0.0);
    let east = textureSampleLevel(sceneColor, sceneSampler, uv + vec2f(texel.x, 0.0), 0.0);
    let lc = casLuma(centre);
    let ln = casLuma(north);
    let ls = casLuma(south);
    let lw = casLuma(west);
    let le = casLuma(east);
    let mn = min(lc, min(min(ln, ls), min(lw, le)));
    let mx = max(lc, max(max(ln, ls), max(lw, le)));
    let amplitude = sqrt(saturate(min(mn, 1.0 - mx) / max(mx, 1e-5)));
    let weight = amplitude * (-1.0 / mix(8.0, 5.0, saturate(sharpness)));
    let sharpened = (centre + (north + south + west + east) * weight) / (1.0 + 4.0 * weight);
    return vec4f(max(sharpened.rgb, vec3f(0.0)), saturate(sharpened.a));
}

@fragment
fn fsMain(in: FullscreenOut) -> @location(0) vec4f {
    var c = textureSampleLevel(sceneColor, sceneSampler, in.uv, 0.0);
    if (present.params.y > 0.0) {
        c = sharpen(in.uv, c, present.params.y);
    }
    let clearEncoded = encodeOutput(present.clearColor.rgb);
    let clearAlpha = present.clearColor.a;
    let coverage = saturate(c.a);
    if (coverage <= 1e-5) {
        return vec4f(clearEncoded * clearAlpha, clearAlpha);
    }
    let surface = max((c.rgb - present.clearColor.rgb * (1.0 - coverage)) / coverage, vec3f(0.0));
    let shaded = encodeOutput(toneMap(surface, present.mode.x, present.params.x));
    let background = clearAlpha * (1.0 - coverage);
    return vec4f(shaded * coverage + clearEncoded * background, coverage + background);
}
