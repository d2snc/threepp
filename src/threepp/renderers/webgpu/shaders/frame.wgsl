// Per-frame data shared by mesh.wgsl, sprite.wgsl, sky.wgsl and the rain
// shaders (bind group 0). The layout matches FrameUniforms in
// WebGPUUniforms.hpp member for member.

struct DirectionalLight {
    direction: vec4f,// towards the light, world space
    color: vec4f,// color * intensity
};

struct Frame {
    // Jittered by the temporal resolve's sub-pixel offset while it runs: these
    // are what rasterises. motionViewProjection and previousViewProjection are
    // the same camera without the jitter, this frame and the previous one, so
    // motion vectors carry the scene's motion and not the jitter.
    viewProjection: mat4x4f,
    view: mat4x4f,
    projection: mat4x4f,
    inverseViewProjection: mat4x4f,
    envRotation: mat4x4f,
    backgroundRotation: mat4x4f,
    motionViewProjection: mat4x4f,
    previousViewProjection: mat4x4f,
    cameraMatrix: mat4x4f,// view space to world
    shadowMatrices: array<mat4x4f, 4>,// world to (u, v, depth) of each cascade
    cameraPosition: vec4f,// w: 1 for an orthographic camera
    viewport: vec4f,// internal width, height, 1/width, 1/height
    ambient: vec4f,// rgb: ambient irradiance, w: directional light count
    hemiSky: vec4f,// rgb: sky colour * intensity, w: 1 when a hemisphere light exists
    hemiGround: vec4f,
    hemiDirection: vec4f,
    directional: array<DirectionalLight, 4>,
    fogColor: vec4f,// rgb: fog colour, w: 0 none, 1 Fog, 2 FogExp2
    fogParams: vec4f,// near, far, density
    env: vec4f,// x: 1 with an environment, y: radiance mip count - 1, z: environmentIntensity
    background: vec4f,// x: 1 with a sky texture, y: blurriness, z: intensity, w: sky mip count - 1
    shadowSplits: vec4f,// view depth at which each cascade ends
    shadowTexels: vec4f,// world size of one texel of each cascade
    shadowBiases: vec4f,// depth added to a receiver before the compare, per cascade
    shadow: vec4f,// x: 1 + index of the shadowed light (0: none), y: cascades, z: PCF radius (texels), w: 1 / map size
    shadowExtra: vec4f,// x: blended fraction of a cascade, y: shadow intensity, z: normal offset (m, 0: 1.5 texels)
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var envRadiance: texture_2d<f32>;
@group(0) @binding(2) var envSampler: sampler;
@group(0) @binding(3) var brdfLut: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> envSh: array<vec4f, 9>;
@group(0) @binding(5) var shadowMap: texture_depth_2d_array;
@group(0) @binding(6) var shadowSampler: sampler_comparison;

fn envDirection(dir: vec3f) -> vec3f {
    return (frame.envRotation * vec4f(dir, 0.0)).xyz;
}

fn shIrradiance(n: vec3f) -> vec3f {
    // Irradiance from the order-2 SH projection of the environment radiance
    // (Ramamoorthi & Hanrahan), in the basis env_sh.wgsl projects onto.
    let x = n.x;
    let y = n.y;
    let z = n.z;
    var e = envSh[0].rgb * (PI * 0.282095);
    let a1 = 2.0 * PI / 3.0 * 0.488603;
    e += envSh[1].rgb * (a1 * y) + envSh[2].rgb * (a1 * z) + envSh[3].rgb * (a1 * x);
    let a2 = PI / 4.0;
    e += envSh[4].rgb * (a2 * 1.092548 * x * y);
    e += envSh[5].rgb * (a2 * 1.092548 * y * z);
    e += envSh[6].rgb * (a2 * 0.315392 * (3.0 * z * z - 1.0));
    e += envSh[7].rgb * (a2 * 1.092548 * x * z);
    e += envSh[8].rgb * (a2 * 0.546274 * (x * x - y * y));
    return max(e, vec3f(0.0));
}

// The sky's radiance averaged over every direction: what an isotropic
// scatterer (a rain column, a raindrop) sees besides the sun. Irradiance from
// above and below, each over a hemisphere, from the environment and the
// ambient and hemisphere lights.
fn averageSkyRadiance() -> vec3f {
    var irradiance = frame.ambient.rgb * 2.0;
    if (frame.hemiSky.w > 0.5) {
        irradiance += frame.hemiSky.rgb + frame.hemiGround.rgb;
    }
    if (frame.env.x > 0.5) {
        irradiance += (shIrradiance(envDirection(vec3f(0.0, 1.0, 0.0))) +
                       shIrradiance(envDirection(vec3f(0.0, -1.0, 0.0)))) * frame.env.z;
    }
    return irradiance * (0.5 * RECIPROCAL_PI);
}

// Screen motion between two clip positions as a uv offset (current minus
// previous, v down), what the temporal resolve reprojects with.
fn motionVector(current: vec4f, previous: vec4f) -> vec2f {
    let c = current.xy / max(current.w, 1e-6);
    let p = previous.xy / max(previous.w, 1e-6);
    return (c - p) * vec2f(0.5, -0.5);
}

// View-space distance along the camera axis of a depth-buffer value, for the
// current camera (projection already remapped to [0, 1] depth).
fn linearDepth(depth: f32) -> f32 {
    let p10 = frame.projection[2][2];
    let p14 = frame.projection[3][2];
    if (frame.cameraPosition.w > 0.5) {
        return (p14 - depth) / p10;
    }
    return p14 / (depth + p10);
}
