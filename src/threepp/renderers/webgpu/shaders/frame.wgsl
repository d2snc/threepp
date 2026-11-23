// Per-frame data shared by mesh.wgsl, sprite.wgsl and sky.wgsl (bind group 0).
// The layout matches FrameUniforms in WebGPUFrame.hpp member for member.

struct DirectionalLight {
    direction: vec4f,// towards the light, world space
    color: vec4f,// color * intensity
};

struct Frame {
    viewProjection: mat4x4f,
    view: mat4x4f,
    projection: mat4x4f,
    inverseViewProjection: mat4x4f,
    envRotation: mat4x4f,
    backgroundRotation: mat4x4f,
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
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var envRadiance: texture_2d<f32>;
@group(0) @binding(2) var envSampler: sampler;
@group(0) @binding(3) var brdfLut: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> envSh: array<vec4f, 9>;
