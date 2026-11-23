// Order-2 spherical-harmonic projection of an equirectangular environment, for
// the diffuse irradiance mesh.wgsl evaluates. One workgroup walks a small mip
// of the source, weighting each texel by its solid angle, and reduces the nine
// coefficients in workgroup memory. Prefixed with common.wgsl.

struct ShInfo {
    level: u32,
    width: u32,
    height: u32,
    pad: u32,
};

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> coefficients: array<vec4f, 9>;
@group(0) @binding(2) var<uniform> info: ShInfo;

var<workgroup> partial: array<array<vec3f, 9>, 64>;

fn shBasis(d: vec3f) -> array<f32, 9> {
    return array<f32, 9>(
        0.282095,
        0.488603 * d.y,
        0.488603 * d.z,
        0.488603 * d.x,
        1.092548 * d.x * d.y,
        1.092548 * d.y * d.z,
        0.315392 * (3.0 * d.z * d.z - 1.0),
        1.092548 * d.x * d.z,
        0.546274 * (d.x * d.x - d.y * d.y));
}

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) local: u32) {
    var sum: array<vec3f, 9>;
    for (var k = 0u; k < 9u; k++) {
        sum[k] = vec3f(0.0);
    }
    let w = info.width;
    let h = info.height;
    let texels = w * h;
    for (var i = local; i < texels; i += 64u) {
        let x = i % w;
        let y = i / w;
        let uv = (vec2f(f32(x), f32(y)) + vec2f(0.5)) / vec2f(f32(w), f32(h));
        let d = equirectDirection(uv);
        let latitude = (uv.y - 0.5) * PI;
        let solidAngle = (2.0 * PI / f32(w)) * (PI / f32(h)) * cos(latitude);
        let radiance = textureLoad(source, vec2i(i32(x), i32(y)), i32(info.level)).rgb * solidAngle;
        let basis = shBasis(d);
        for (var k = 0u; k < 9u; k++) {
            sum[k] += radiance * basis[k];
        }
    }
    for (var k = 0u; k < 9u; k++) {
        partial[local][k] = sum[k];
    }
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride = stride >> 1u) {
        if (local < stride) {
            for (var k = 0u; k < 9u; k++) {
                partial[local][k] += partial[local + stride][k];
            }
        }
        workgroupBarrier();
    }
    if (local == 0u) {
        for (var k = 0u; k < 9u; k++) {
            coefficients[k] = vec4f(partial[0][k], 0.0);
        }
    }
}
