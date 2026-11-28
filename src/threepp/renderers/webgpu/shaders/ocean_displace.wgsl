// Turns the three spatial FFT fields into the vertex and normal buffers used
// by the ordinary forward and shadow pipelines. Ocean::create's bounded patch
// topology is reconstructed from vertex_index, so previous-frame displaced
// positions never become the next frame's rest positions.

struct Params {
    counts: vec4u, // vertex count, slots, dim0, dim1
    moreCounts: vec4u, // dim2, active mask, grid width, grid depth
    extent: vec4f, // half x, half z, centre x, centre z
    waves: vec4f, // tile0, tile1, tile2, wave scale
    shape: vec4f, // choppiness, normal step, hull count, warp coefficient (-1 = off)
    hull0: vec4f, // centre x/z, half length/beam
    hull1: vec4f, // sin yaw, cos yaw, centre y, stern beam
    hull2: vec4f, // pitch, roll, contact switch, reserved
    fieldOffsets: vec4u, // first vec4 of FFT cascades 0..2
    wakeCounts: vec4u, // resolution, layers, live mask, reserved
    wakeLook: vec4f, // albedo, lace, reserved
    wakePatches: array<vec4f, 8>, // origin x/z, size, texel
    climate: vec4f,
};

struct WakeCell {
    a: vec4f, // ripple height, vertical speed, foam, aeration
    b: vec4f, // turbulence, lane, flow x/z
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> surface: array<vec4f>;
@group(0) @binding(2) var<storage, read> wakeField: array<WakeCell>;
@group(0) @binding(3) var<storage, read_write> positions: array<f32>;
@group(0) @binding(4) var<storage, read_write> normals: array<f32>;
@group(0) @binding(5) var<storage, read_write> colors: array<f32>;
@group(0) @binding(6) var climateMap: texture_2d<f32>;

fn wrapIndex(value: i32, n: u32) -> u32 {
    let m = value % i32(n);
    return u32(select(m + i32(n), m, m >= 0));
}

fn bilinear(offset: u32, n: u32, uv: vec2f) -> vec4f {
    let p = fract(uv) * f32(n) - vec2f(0.5);
    let base = vec2i(floor(p));
    let f = fract(p);
    let x0 = wrapIndex(base.x, n);
    let y0 = wrapIndex(base.y, n);
    let x1 = (x0 + 1u) & (n - 1u);
    let y1 = (y0 + 1u) & (n - 1u);
    let a = surface[offset + y0 * n + x0];
    let b = surface[offset + y0 * n + x1];
    let c = surface[offset + y1 * n + x0];
    let d = surface[offset + y1 * n + x1];
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

fn splineWeights(t: f32) -> vec4f {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4f((-t3 + 3.0 * t2 - 3.0 * t + 1.0) / 6.0,
                 (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
                 (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
                 t3 / 6.0);
}

// C1 cubic B-spline reconstruction, matching DisplacedMesh::sampleHeight
// and Vulkan's sampleBicubicRG. Storage buffers do not have a texture
// sampler, so evaluate the 4x4 kernel explicitly.
fn bicubic(offset: u32, n: u32, uv: vec2f) -> vec4f {
    let p = fract(uv) * f32(n) - vec2f(0.5);
    let base = vec2i(floor(p));
    let wx = splineWeights(fract(p.x));
    let wy = splineWeights(fract(p.y));
    var result = vec4f(0.0);
    for (var y = 0; y < 4; y++) {
        for (var x = 0; x < 4; x++) {
            let index = wrapIndex(base.x + x - 1, n) + wrapIndex(base.y + y - 1, n) * n;
            result += surface[offset + index] * wx[x] * wy[y];
        }
    }
    return result;
}

fn cascadeDomain(index: u32, p: vec2f) -> vec2f {
    if (index != 1u) { return p; }
    return vec2f(0.894427191 * p.x - 0.447213595 * p.y,
                 0.447213595 * p.x + 0.894427191 * p.y);
}

fn sampleSurface(p: vec2f) -> vec3f {
    var result = vec3f(0.0);
    let gain = climateAt(climateMap, params.climate, p);
    if ((params.moreCounts.y & 1u) != 0u) {
        let q = cascadeDomain(0u, p) / params.waves.x;
        let field = bicubic(params.fieldOffsets.x, params.counts.z, q);
        let h = field.x / params.waves.x;
        let d = field.zw / params.waves.x;
        result += gain.x * vec3f(d.x * params.shape.x, h * params.waves.w, d.y * params.shape.x);
    }
    if ((params.moreCounts.y & 2u) != 0u) {
        let q = cascadeDomain(1u, p) / params.waves.y;
        let field = bicubic(params.fieldOffsets.y, params.counts.w, q);
        let h = field.x / params.waves.y;
        let domainD = field.zw / params.waves.y;
        let d = vec2f(0.894427191 * domainD.x + 0.447213595 * domainD.y,
                    -0.447213595 * domainD.x + 0.894427191 * domainD.y);
        result += gain.y * vec3f(d.x * params.shape.x, h * params.waves.w, d.y * params.shape.x);
    }
    if ((params.moreCounts.y & 4u) != 0u) {
        let q = cascadeDomain(2u, p) / params.waves.z;
        let field = bilinear(params.fieldOffsets.z, params.moreCounts.x, q);
        let h = field.x / params.waves.z;
        let d = field.zw / params.waves.z;
        result += gain.z * vec3f(d.x * params.shape.x, h * params.waves.w, d.y * params.shape.x);
    }
    return result;
}

fn sampleSmoothHeight(p: vec2f) -> f32 {
    var height = 0.0;
    let gain = climateAt(climateMap, params.climate, p);
    if ((params.moreCounts.y & 1u) != 0u) {
        height += gain.x * bicubic(params.fieldOffsets.x, params.counts.z, p / params.waves.x).x / params.waves.x;
    }
    if ((params.moreCounts.y & 2u) != 0u) {
        let q = cascadeDomain(1u, p) / params.waves.y;
        height += gain.y * bicubic(params.fieldOffsets.y, params.counts.w, q).x / params.waves.y;
    }
    return height * params.waves.w + sampleWake(p).x;
}

fn wakeAt(layer: u32, uv: vec2f) -> WakeCell {
    let n = params.wakeCounts.x;
    let p = clamp(uv * f32(n) - vec2f(0.5), vec2f(0.0), vec2f(f32(n - 1u)));
    let lo = vec2u(floor(p));
    let hi = min(lo + vec2u(1u), vec2u(n - 1u));
    let f = fract(p);
    let base = layer * n * n;
    let c00 = wakeField[base + lo.y * n + lo.x];
    let c10 = wakeField[base + lo.y * n + hi.x];
    let c01 = wakeField[base + hi.y * n + lo.x];
    let c11 = wakeField[base + hi.y * n + hi.x];
    let a = mix(mix(c00.a, c10.a, f.x), mix(c01.a, c11.a, f.x), f.y);
    let b = mix(mix(c00.b, c10.b, f.x), mix(c01.b, c11.b, f.x), f.y);
    return WakeCell(a, b);
}

// height, foam, aeration and damped-wind-wave lane at a world point.
fn sampleWake(p: vec2f) -> vec4f {
    var result = vec4f(0.0);
    if (params.wakeCounts.x == 0u) { return result; }
    for (var layer = 0u; layer < 8u; layer++) {
        if (layer >= params.wakeCounts.y || (params.wakeCounts.z & (1u << layer)) == 0u) { continue; }
        let layerInfo = params.wakePatches[layer];
        let uv = (p - layerInfo.xy) / layerInfo.z;
        if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { continue; }
        let state = wakeAt(layer, uv);
        result.x += state.a.x;
        result.y = max(result.y, state.a.z);
        result.z = max(result.z, state.a.w);
        result.w = max(result.w, state.b.y);
    }
    return result;
}

fn hullFade(p: vec2f) -> vec2f {
    if (params.shape.z < 0.5 || params.hull0.z <= 0.0 || params.hull0.w <= 0.0) {
        return vec2f(1.0, 0.0);
    }
    let delta = p - params.hull0.xy;
    let localX = params.hull1.y * delta.x - params.hull1.x * delta.y;
    let localZ = params.hull1.x * delta.x + params.hull1.y * delta.y;
    let u = clamp(-localZ / params.hull0.z, -1.0, 1.0);
    let beam = select(params.hull0.w * (1.0 - (1.0 - params.hull1.w) * u * u),
                      params.hull0.w * pow(max(1.0 - u * u, 0.0), 0.6), u <= 0.0);
    let edge = max(abs(localX) - beam, abs(localZ) - params.hull0.z);
    let margin = select(min(2.0, 0.6 * params.hull0.w), clamp(0.2 * params.hull0.w, 0.15, 0.6),
                        params.hull2.z > 0.5);
    let fade = smoothstep(0.0, max(margin, 1e-3), edge);
    let plane = params.hull1.z + tan(clamp(params.hull2.x, -1.0, 1.0)) * localZ +
                tan(clamp(params.hull2.y, -1.0, 1.0)) * localX;
    return vec2f(fade, plane);
}

@compute @workgroup_size(64)
fn displace(@builtin(global_invocation_id) gid: vec3u) {
    let vertex = gid.x;
    if (vertex >= params.counts.x) { return; }
    var rest: vec2f;
    if (params.counts.y > 0u) {
        let side = 17u;
        let perPatch = side * side;
        let patchIndex = vertex / perPatch;
        let local = vertex - patchIndex * perPatch;
        let across = u32(ceil(sqrt(f32(params.counts.y))));
        let size = 2.0 * params.extent.xy;
        let centre = params.extent.zw;
        let patchCentre = centre - params.extent.xy + size *
                          (vec2f(f32(patchIndex % across), f32(patchIndex / across)) + vec2f(0.5)) / f32(across);
        let cell = size / (f32(across) * 16.0);
        rest = vec2f(patchCentre.x + (f32(local % side) - 8.0) * cell.x,
                     patchCentre.y - (f32(local / side) - 8.0) * cell.y);
        rest = clamp(rest, centre - params.extent.xy, centre + params.extent.xy);
    } else {
        let x = vertex % params.moreCounts.z;
        let z = vertex / params.moreCounts.z;
        rest = params.extent.zw - params.extent.xy + 2.0 * params.extent.xy *
               vec2f(f32(x) / f32(max(params.moreCounts.z - 1u, 1u)),
                     f32(z) / f32(max(params.moreCounts.w - 1u, 1u)));
    }

    if (params.shape.w >= 0.0) {
        let centre = params.extent.zw;
        let unwarped = clamp((rest - centre) / params.extent.xy, vec2f(-1.0), vec2f(1.0));
        let cubic = unwarped * unwarped * unwarped;
        rest = centre + params.extent.xy * mix(cubic, unwarped, params.shape.w);
    }

    let displacement = sampleSurface(rest);
    let wake = sampleWake(rest);
    let hf = hullFade(rest);
    let position = vec3f(rest.x + displacement.x * hf.x,
                         mix(hf.y, displacement.y + wake.x, hf.x),
                         rest.y + displacement.z * hf.x);
    let step = max(params.shape.y, 0.02);
    // Cascade 2 is finer than the mesh and must not alias into its vertex
    // normal. Geometry still gets its height, while the finite-difference
    // normal uses the C1-reconstructed long and middle cascades.
    let hx = sampleSmoothHeight(rest + vec2f(step, 0.0)) - sampleSmoothHeight(rest - vec2f(step, 0.0));
    let hz = sampleSmoothHeight(rest + vec2f(0.0, step)) - sampleSmoothHeight(rest - vec2f(0.0, step));
    let normal = normalize(vec3f(-hx, 2.0 * step, -hz));
    let base = vertex * 3u;
    positions[base] = position.x;
    positions[base + 1u] = position.y;
    positions[base + 2u] = position.z;
    normals[base] = normal.x;
    normals[base + 1u] = normal.y;
    normals[base + 2u] = normal.z;
    let foam = clamp(max(wake.y, wake.z * params.wakeLook.y), 0.0, 1.0) * params.wakeLook.x;
    let colourBase = vertex * 4u;
    colors[colourBase] = 1.0 + 3.0 * foam;
    colors[colourBase + 1u] = 1.0 + 4.0 * foam;
    colors[colourBase + 2u] = 1.0 + 5.0 * foam;
    colors[colourBase + 3u] = 1.0;
}
