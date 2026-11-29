// Split-sum DFG table, computed once per device: x = dot(N, V), y = roughness,
// texel (i, j) holds the value at (i / 63, j / 63). The red channel scales F0
// and the green one is the F90 bias, the convention of three.js DFGApprox and
// computeMultiscattering(). Prefixed with common.wgsl.

@vertex
fn vsMain(@builtin(vertex_index) index: u32) -> FullscreenOut {
    return fullscreenVertex(index);
}

@fragment
fn fsMain(in: FullscreenOut) -> @location(0) vec4f {
    let coords = (in.uv * 64.0 - vec2f(0.5)) / 63.0;
    let dotNV = clamp(coords.x, 1e-4, 1.0);
    let roughness = clamp(coords.y, 0.0, 1.0);
    let alpha = roughness * roughness;
    let v = vec3f(sqrt(1.0 - dotNV * dotNV), 0.0, dotNV);
    let count = 256u;
    var a = 0.0;
    var b = 0.0;
    for (var i = 0u; i < count; i++) {
        let h = importanceSampleGgx(hammersley(i, count), alpha);
        let l = 2.0 * dot(v, h) * h - v;
        let dotNL = saturate(l.z);
        let dotNH = saturate(h.z);
        let dotVH = saturate(dot(v, h));
        if (dotNL > 0.0) {
            let visibility = vGgxSmithCorrelated(alpha, dotNL, dotNV);
            let weighted = visibility * 4.0 * dotNL * dotVH / max(dotNH, 1e-6);
            let fc = pow(1.0 - dotVH, 5.0);
            a += (1.0 - fc) * weighted;
            b += fc * weighted;
        }
    }
    return vec4f(a / f32(count), b / f32(count), 0.0, 1.0);
}
