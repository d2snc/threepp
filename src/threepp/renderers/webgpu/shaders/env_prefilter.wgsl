// GGX prefilter of an equirectangular environment, one output mip per
// roughness step (level i holds roughness i / (levels - 1), which is how
// mesh.wgsl picks its level). Filtered importance sampling: each sample reads
// the source mip whose texel matches the sample's solid angle, which keeps a
// modest sample count free of fireflies. Prefixed with common.wgsl.

struct Prefilter {
    params: vec4f,// x: roughness, y: lod for the roughness-0 copy, z: source max lod, w: texel solid angle at lod 0
    counts: vec4u,// x: sample count
};

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var sourceSampler: sampler;
@group(0) @binding(2) var<uniform> prefilter: Prefilter;

@vertex
fn vsMain(@builtin(vertex_index) index: u32) -> FullscreenOut {
    return fullscreenVertex(index);
}

@fragment
fn fsMain(in: FullscreenOut) -> @location(0) vec4f {
    let roughness = prefilter.params.x;
    if (roughness < 1e-3) {
        return vec4f(textureSampleLevel(source, sourceSampler, in.uv, prefilter.params.y).rgb, 1.0);
    }
    let n = equirectDirection(in.uv);
    let basis = tangentBasis(n);
    let alpha = roughness * roughness;
    let count = prefilter.counts.x;
    var sum = vec3f(0.0);
    var weight = 0.0;
    for (var i = 0u; i < count; i++) {
        let h = basis * importanceSampleGgx(hammersley(i, count), alpha);
        let l = normalize(2.0 * dot(n, h) * h - n);
        let dotNL = dot(n, l);
        if (dotNL > 0.0) {
            let dotNH = saturate(dot(n, h));
            // With N = V the GGX pdf of L is D / 4.
            let pdf = dGgx(alpha, dotNH) * 0.25;
            let sampleSolidAngle = 1.0 / (f32(count) * pdf + 1e-4);
            let lod = clamp(0.5 * log2(sampleSolidAngle / prefilter.params.w) + 1.0, 0.0, prefilter.params.z);
            sum += textureSampleLevel(source, sourceSampler, equirectUv(l), lod).rgb * dotNL;
            weight += dotNL;
        }
    }
    return vec4f(sum / max(weight, 1e-4), 1.0);
}
