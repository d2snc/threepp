// scene.background as an equirectangular texture, drawn at the far plane after
// the opaque pass so only uncovered pixels pay for it. The sky is infinitely
// far, so its motion is the camera's rotation alone. Prefixed with common.wgsl
// and frame.wgsl.

@group(1) @binding(0) var skyTexture: texture_2d<f32>;
@group(1) @binding(1) var skySampler: sampler;

struct SkyOut {
    @location(0) color: vec4f,
    @location(1) motion: vec2f,
};

@vertex
fn vsMain(@builtin(vertex_index) index: u32) -> FullscreenOut {
    var out = fullscreenVertex(index);
    // Depth 1 passes a LessEqual test only where nothing was drawn.
    out.position = vec4f(out.position.xy, 1.0, 1.0);
    return out;
}

@fragment
fn fsMain(in: FullscreenOut) -> SkyOut {
    let ndc = vec2f(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let point = frame.inverseViewProjection * vec4f(ndc, 0.5, 1.0);
    var dir = normalize(point.xyz / point.w - frame.cameraPosition.xyz);
    let orthographic = frame.cameraPosition.w > 0.5;
    if (orthographic) {
        dir = -normalize(vec3f(frame.view[0].z, frame.view[1].z, frame.view[2].z));
    }
    var out: SkyOut;
    out.motion = vec2f(0.0);
    if (!orthographic) {
        out.motion = motionVector(frame.motionViewProjection * vec4f(dir, 0.0),
                                  frame.previousViewProjection * vec4f(dir, 0.0));
    }
    let rotated = (frame.backgroundRotation * vec4f(dir, 0.0)).xyz;
    let lod = frame.background.y * frame.background.w;
    let color = textureSampleLevel(skyTexture, skySampler, equirectUv(rotated), lod).rgb * frame.background.z;
    out.color = vec4f(color, 1.0);
    return out;
}
