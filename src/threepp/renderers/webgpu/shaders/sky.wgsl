// scene.background as an equirectangular texture, drawn at the far plane after
// the opaque pass so only uncovered pixels pay for it. Prefixed with
// common.wgsl and frame.wgsl.

@group(1) @binding(0) var skyTexture: texture_2d<f32>;
@group(1) @binding(1) var skySampler: sampler;

@vertex
fn vsMain(@builtin(vertex_index) index: u32) -> FullscreenOut {
    var out = fullscreenVertex(index);
    // Depth 1 passes a LessEqual test only where nothing was drawn.
    out.position = vec4f(out.position.xy, 1.0, 1.0);
    return out;
}

@fragment
fn fsMain(in: FullscreenOut) -> @location(0) vec4f {
    let ndc = vec2f(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let point = frame.inverseViewProjection * vec4f(ndc, 0.5, 1.0);
    var dir = normalize(point.xyz / point.w - frame.cameraPosition.xyz);
    if (frame.cameraPosition.w > 0.5) {
        dir = -normalize(vec3f(frame.view[0].z, frame.view[1].z, frame.view[2].z));
    }
    dir = (frame.backgroundRotation * vec4f(dir, 0.0)).xyz;
    let lod = frame.background.y * frame.background.w;
    let color = textureSampleLevel(skyTexture, skySampler, equirectUv(dir), lod).rgb * frame.background.z;
    return vec4f(color, 1.0);
}
