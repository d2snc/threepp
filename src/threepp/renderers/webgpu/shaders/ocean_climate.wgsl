// DisplacedMesh::waveClimateGain, shared by the visible and traced seas.
// The unfilterable float texture uses explicit bilinear interpolation so a
// device does not have to expose float32-filterable.
fn climateAt(field: texture_2d<f32>, domain: vec4f, world: vec2f) -> vec3f {
    if (domain.z <= 0.0 || domain.w <= 0.0) { return vec3f(1.0); }
    let dim = vec2i(textureDimensions(field));
    let p = clamp((world - domain.xy) / domain.zw * vec2f(dim) - 0.5,
                  vec2f(0.0), vec2f(dim - 1));
    let lo = vec2i(p);
    let hi = min(lo + 1, dim - 1);
    let f = fract(p);
    let a = textureLoad(field, lo, 0).rgb;
    let b = textureLoad(field, vec2i(hi.x, lo.y), 0).rgb;
    let c = textureLoad(field, vec2i(lo.x, hi.y), 0).rgb;
    let d = textureLoad(field, hi, 0).rgb;
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
