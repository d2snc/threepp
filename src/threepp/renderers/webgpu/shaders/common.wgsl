// Helpers shared by the threepp WebGPU shaders. WGSL has no #include, so the
// renderer prepends this file to every module that needs it (see
// WebGPUContext::createShader, which maps error lines back to each file).
//
// The colour formulas are the three.js ones the GL backend uses
// (src/shaders/ShaderChunk/encodings_pars_fragment.glsl and
// tonemapping_pars_fragment.glsl), so a scene tone-maps the same on both.

const PI: f32 = 3.141592653589793;
const RECIPROCAL_PI: f32 = 0.3183098861837907;
const EPSILON: f32 = 1e-6;

// ToneMapping codes, as WebGPURenderer.cpp packs them.
const TONE_NONE: u32 = 0u;
const TONE_LINEAR: u32 = 1u;
const TONE_REINHARD: u32 = 2u;
const TONE_CINEON: u32 = 3u;
const TONE_ACES: u32 = 4u;
const TONE_NEUTRAL: u32 = 6u;
const TONE_AGX: u32 = 7u;

fn srgbToLinear(c: vec3f) -> vec3f {
    let x = max(c, vec3f(0.0));
    return select(pow(x * 0.9478672986 + vec3f(0.0521327014), vec3f(2.4)), x * 0.0773993808,
                  x <= vec3f(0.04045));
}

fn linearToSrgb(c: vec3f) -> vec3f {
    let x = max(c, vec3f(0.0));
    return select(pow(x, vec3f(0.41666)) * 1.055 - vec3f(0.055), x * 12.92, x <= vec3f(0.0031308));
}

fn rrtAndOdtFit(v: vec3f) -> vec3f {
    let a = v * (v + 0.0245786) - 0.000090537;
    let b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return a / b;
}

// three.js ACESFilmicToneMapping, including its 1/0.6 exposure scale.
fn acesFilmicToneMapping(colorIn: vec3f, exposure: f32) -> vec3f {
    // Columns, as in the GLSL source (mat3 constructors take columns there too).
    let inputMat = mat3x3f(vec3f(0.59719, 0.07600, 0.02840),
                           vec3f(0.35458, 0.90834, 0.13383),
                           vec3f(0.04823, 0.01566, 0.83777));
    let outputMat = mat3x3f(vec3f(1.60475, -0.10208, -0.00327),
                            vec3f(-0.53108, 1.10813, -0.07276),
                            vec3f(-0.07367, -0.00605, 1.07602));
    var color = colorIn * (exposure / 0.6);
    color = inputMat * color;
    color = rrtAndOdtFit(color);
    color = outputMat * color;
    return saturate(color);
}

fn neutralToneMapping(colorIn: vec3f, exposure: f32) -> vec3f {
    let startCompression = 0.8 - 0.04;
    let desaturation = 0.15;
    var color = colorIn * exposure;
    let x = min(color.r, min(color.g, color.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    color = color - vec3f(offset);
    let peak = max(color.r, max(color.g, color.b));
    if (peak < startCompression) {
        return color;
    }
    let d = 1.0 - startCompression;
    let newPeak = 1.0 - d * d / (peak + d - startCompression);
    color = color * (newPeak / peak);
    let g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return mix(color, vec3f(newPeak), g);
}

fn agxContrast(x: vec3f) -> vec3f {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x
           - vec3f(0.00232);
}

fn agxToneMapping(colorIn: vec3f, exposure: f32) -> vec3f {
    let insetMat = mat3x3f(vec3f(0.856627153315983, 0.137318972929847, 0.11189821299995),
                           vec3f(0.0951212405381588, 0.761241990602591, 0.0767994186031903),
                           vec3f(0.0482516061458583, 0.101439036467562, 0.811302368396859));
    let outsetMat = mat3x3f(vec3f(1.1271005818144368, -0.1413297634984383, -0.14132976349843826),
                            vec3f(-0.11060664309660323, 1.157823702216272, -0.11060664309660294),
                            vec3f(-0.016493938717834573, -0.016493938717834257, 1.2519364065950405));
    let toRec2020 = mat3x3f(vec3f(0.6274, 0.0691, 0.0164),
                            vec3f(0.3293, 0.9195, 0.0880),
                            vec3f(0.0433, 0.0113, 0.8956));
    let fromRec2020 = mat3x3f(vec3f(1.6605, -0.1246, -0.0182),
                              vec3f(-0.5876, 1.1329, -0.1006),
                              vec3f(-0.0728, -0.0083, 1.1187));
    let minEv = -12.47393;
    let maxEv = 4.026069;
    var color = colorIn * exposure;
    color = toRec2020 * color;
    color = insetMat * color;
    color = log2(max(color, vec3f(1e-10)));
    color = clamp((color - vec3f(minEv)) / (maxEv - minEv), vec3f(0.0), vec3f(1.0));
    color = agxContrast(color);
    color = outsetMat * color;
    color = pow(max(vec3f(0.0), color), vec3f(2.2));
    color = fromRec2020 * color;
    return clamp(color, vec3f(0.0), vec3f(1.0));
}

fn toneMap(color: vec3f, mode: u32, exposure: f32) -> vec3f {
    switch mode {
        case 1u: {
            return saturate(exposure * color);
        }
        case 2u: {
            let c = color * exposure;
            return saturate(c / (vec3f(1.0) + c));
        }
        case 3u: {
            let c = max(vec3f(0.0), color * exposure - vec3f(0.004));
            return pow((c * (6.2 * c + 0.5)) / (c * (6.2 * c + 1.7) + 0.06), vec3f(2.2));
        }
        case 4u: {
            return acesFilmicToneMapping(color, exposure);
        }
        case 6u: {
            return neutralToneMapping(color, exposure);
        }
        case 7u: {
            return agxToneMapping(color, exposure);
        }
        default: {
            return color;
        }
    }
}

// three.js equirectUv(): u follows atan2(z, x), v the latitude with v = 0 at the
// nadir. Texture row 0 is sampled at v = 0 in WebGPU as in GL, so an image the
// GL backend shows upright shows upright here too.
fn equirectUv(dir: vec3f) -> vec2f {
    let u = atan2(dir.z, dir.x) * (0.5 * RECIPROCAL_PI) + 0.5;
    let v = asin(clamp(dir.y, -1.0, 1.0)) * RECIPROCAL_PI + 0.5;
    return vec2f(u, v);
}

fn equirectDirection(uv: vec2f) -> vec3f {
    let phi = (uv.x - 0.5) * 2.0 * PI;
    let theta = (uv.y - 0.5) * PI;
    let c = cos(theta);
    return vec3f(c * cos(phi), sin(theta), c * sin(phi));
}

// A triangle that covers the viewport; uv (0, 0) is the top-left texel, as
// WebGPU framebuffers and textures both put row 0 at the top.
struct FullscreenOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

fn fullscreenVertex(index: u32) -> FullscreenOut {
    var positions = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    var uvs = array<vec2f, 3>(vec2f(0.0, 1.0), vec2f(2.0, 1.0), vec2f(0.0, -1.0));
    var out: FullscreenOut;
    out.position = vec4f(positions[index], 0.0, 1.0);
    out.uv = uvs[index];
    return out;
}

// Van der Corput radical inverse, for the Hammersley sample sets of the
// environment prefilter and the BRDF table.
fn radicalInverse(bitsIn: u32) -> f32 {
    var bits = (bitsIn << 16u) | (bitsIn >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

fn hammersley(i: u32, count: u32) -> vec2f {
    return vec2f(f32(i) / f32(count), radicalInverse(i));
}

// GGX half vector around +Z for alpha = roughness^2 (the three.js convention).
fn importanceSampleGgx(xi: vec2f, alpha: f32) -> vec3f {
    let phi = 2.0 * PI * xi.x;
    let cosTheta = sqrt((1.0 - xi.y) / (1.0 + (alpha * alpha - 1.0) * xi.y));
    let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    return vec3f(sinTheta * cos(phi), sinTheta * sin(phi), cosTheta);
}

fn tangentBasis(n: vec3f) -> mat3x3f {
    let up = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(n.z) < 0.999);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat3x3f(t, b, n);
}

fn dGgx(alpha: f32, dotNH: f32) -> f32 {
    let a2 = alpha * alpha;
    let denom = dotNH * dotNH * (a2 - 1.0) + 1.0;
    return RECIPROCAL_PI * a2 / (denom * denom);
}

// Moving Frostbite to PBR 3.0, listing 2: height-correlated Smith visibility.
fn vGgxSmithCorrelated(alpha: f32, dotNL: f32, dotNV: f32) -> f32 {
    let a2 = alpha * alpha;
    let gv = dotNL * sqrt(a2 + (1.0 - a2) * dotNV * dotNV);
    let gl = dotNV * sqrt(a2 + (1.0 - a2) * dotNL * dotNL);
    return 0.5 / max(gv + gl, EPSILON);
}
