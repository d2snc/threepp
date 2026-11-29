// The rain cells as a participating medium: each view ray is marched through
// the columns it crosses, up to the scene depth, integrating the extinction
// sigma = A * R^B (1/m) of a rain rate R (mm/h) that falls off with a Gaussian
// across the cell, is cut below the radar's threshold, stands from the sea to
// the cell's top and fades over the top part. The light scattered toward the
// camera is the sun through a Henyey-Greenstein lobe plus the average sky,
// times the drops' albedo. The pass blends premultiplied over the scene
// target: rgb += in-scattered light, everything behind times the transmittance,
// and alpha (coverage) grows the same way, so the column also darkens the
// clear colour behind it. Prefixed with common.wgsl and frame.wgsl.

struct MediumCell {
    shape: vec4f,// x, z of the centre, Gaussian radius, top (world y)
    rate: vec4f,// x: rain rate at the centre (mm/h), y: radius out to which it is marched
};

struct Medium {
    params: vec4f,// x: sigma A (1/m), y: exponent B, z: rate cut (mm/h), w: faded fraction of the top
    albedo: vec4f,// rgb, w: Henyey-Greenstein anisotropy
    counts: vec4f,// x: cells, y: steps per cell, z: frame index, w: march length where nothing is drawn
    cells: array<MediumCell, 8>,
};

@group(1) @binding(0) var sceneDepth: texture_depth_2d;
@group(1) @binding(1) var<uniform> medium: Medium;

@vertex
fn vsMain(@builtin(vertex_index) index: u32) -> FullscreenOut {
    return fullscreenVertex(index);
}

fn henyeyGreenstein(cosTheta: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4), 1.5));
}

fn cellSigma(cell: MediumCell, p: vec3f) -> f32 {
    let d = p.xz - cell.shape.xy;
    let radius = cell.shape.z;
    let rate = cell.rate.x * exp(-dot(d, d) / (2.0 * radius * radius));
    if (rate < medium.params.z || p.y < 0.0 || p.y > cell.shape.w) {
        return 0.0;
    }
    let top = cell.shape.w;
    let f = saturate((top - p.y) / max(medium.params.w * top, 1e-3));
    return medium.params.x * pow(rate, medium.params.y) * f * f * (3.0 - 2.0 * f);
}

// Entry and exit distances of a ray through the cell's vertical cylinder,
// between the sea and the top; empty when t1 <= t0.
fn cellInterval(cell: MediumCell, origin: vec3f, dir: vec3f, limit: f32) -> vec2f {
    let o = origin.xz - cell.shape.xy;
    let d = dir.xz;
    let r = cell.rate.y;
    let a = dot(d, d);
    let b = dot(o, d);
    let c = dot(o, o) - r * r;
    var t0 = 0.0;
    var t1 = limit;
    if (a < 1e-10) {
        if (c > 0.0) {
            return vec2f(1.0, 0.0);
        }
    } else {
        let disc = b * b - a * c;
        if (disc <= 0.0) {
            return vec2f(1.0, 0.0);
        }
        let s = sqrt(disc);
        t0 = max(t0, (-b - s) / a);
        t1 = min(t1, (-b + s) / a);
    }
    // Between y = 0 and the top.
    if (abs(dir.y) > 1e-6) {
        let ya = (0.0 - origin.y) / dir.y;
        let yb = (cell.shape.w - origin.y) / dir.y;
        t0 = max(t0, min(ya, yb));
        t1 = min(t1, max(ya, yb));
    } else if (origin.y < 0.0 || origin.y > cell.shape.w) {
        return vec2f(1.0, 0.0);
    }
    return vec2f(t0, t1);
}

fn hash12(p: vec2f) -> f32 {
    var p3 = fract(vec3f(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

@fragment
fn fsMain(in: FullscreenOut) -> @location(0) vec4f {
    let pixel = vec2i(in.position.xy);
    let depth = textureLoad(sceneDepth, pixel, 0);
    let ndc = vec2f(in.position.x * frame.viewport.z * 2.0 - 1.0, 1.0 - in.position.y * frame.viewport.w * 2.0);
    let far = frame.inverseViewProjection * vec4f(ndc, select(depth, 1.0, depth >= 1.0), 1.0);
    let nearPoint = frame.inverseViewProjection * vec4f(ndc, 0.0, 1.0);
    let endPoint = far.xyz / far.w;
    var origin = nearPoint.xyz / nearPoint.w;
    if (frame.cameraPosition.w < 0.5) {
        origin = frame.cameraPosition.xyz;
    }
    let toEnd = endPoint - origin;
    let dir = normalize(toEnd);
    let limit = select(length(toEnd), medium.counts.w, depth >= 1.0);

    let count = u32(medium.counts.x);
    let steps = max(u32(medium.counts.y), 1u);
    let sunDirection = frame.directional[0].direction.xyz;
    let sun = select(vec3f(0.0), frame.directional[0].color.rgb, frame.ambient.w > 0.5);
    let sunPhase = henyeyGreenstein(dot(dir, sunDirection), medium.albedo.w);
    let source = (sun * sunPhase + averageSkyRadiance()) * medium.albedo.rgb;
    // One dither per pixel and frame: the temporal resolve averages the
    // banding of a few steps away.
    let jitter = hash12(in.position.xy + vec2f(medium.counts.z * 7.13, medium.counts.z * 3.71));

    // Cells front to back, so the light of a far one is dimmed by a near one.
    var intervals: array<vec2f, 8>;
    for (var i = 0u; i < count; i++) {
        intervals[i] = cellInterval(medium.cells[i], origin, dir, limit);
    }
    var transmittance = 1.0;
    var light = vec3f(0.0);
    var done = 0u;
    for (var n = 0u; n < count; n++) {
        var best = 8u;
        var bestStart = 1e30;
        for (var i = 0u; i < count; i++) {
            if (((done >> i) & 1u) == 0u && intervals[i].y > intervals[i].x && intervals[i].x < bestStart) {
                best = i;
                bestStart = intervals[i].x;
            }
        }
        if (best >= 8u) {
            break;
        }
        done = done | (1u << best);
        let span = intervals[best];
        let dt = (span.y - span.x) / f32(steps);
        for (var s = 0u; s < steps; s++) {
            let t = span.x + (f32(s) + jitter) * dt;
            let sigma = cellSigma(medium.cells[best], origin + dir * t);
            let stepTransmittance = exp(-sigma * dt);
            light += transmittance * (1.0 - stepTransmittance) * source;
            transmittance *= stepTransmittance;
        }
    }
    return vec4f(light, 1.0 - transmittance);
}
