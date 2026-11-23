// Persistent producer-wake field for the WebGPU ocean.  A layer follows each
// live WakePatch, but its contents remain in world coordinates: when a patch
// moves, the previous field is sampled through its old snapped origin.  The
// two vec4s per cell hold
//   a = ripple height, vertical speed, foam, aeration
//   b = turbulence, wind-wave lane, mean flow x, mean flow z.

const MAX_PATCHES: u32 = 8u;
const PI: f32 = 3.14159265358979323846;

struct Patch {
    current: vec4f,  // origin x/z, size, texel
    previous: vec4f, // origin x/z, previous size, history present
    ripple: vec4f,   // ripple origin x/z, size, eddy size
};

struct Params {
    counts: vec4u, // resolution, layers, source count, live mask
    time: vec4f,   // dt, elapsed, ripple life, ripple gain
    lives0: vec4f, // foam, aeration, turbulence, lane lives
    lives1: vec4f, // velocity life, spread, foam thinning, reserved
    patches: array<Patch, 8>,
};

// Explicit vec4 packing avoids a C++/WGSL array-stride mismatch: WakeSource
// itself is 68 bytes, whereas a WGSL structure containing vec2s rounds to 72.
struct Source {
    path: vec4f,       // x0, z0, x1, z1
    motion: vec4f,     // vx, vz, radius, foam
    contents: vec4f,   // aeration, turbulence, lane, push
    shape: vec4f,      // axis x/z, patch bits as f32, taper
    depth: vec4f,      // draft, reserved
};

struct Cell {
    a: vec4f,
    b: vec4f,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> sources: array<Source>;
@group(0) @binding(2) var<storage, read> previousField: array<Cell>;
@group(0) @binding(3) var<storage, read_write> nextField: array<Cell>;

fn zeroCell() -> Cell {
    return Cell(vec4f(0.0), vec4f(0.0));
}

fn indexOf(layer: u32, x: u32, y: u32) -> u32 {
    let n = params.counts.x;
    return layer * n * n + y * n + x;
}

fn mixCell(a: Cell, b: Cell, t: f32) -> Cell {
    return Cell(mix(a.a, b.a, t), mix(a.b, b.b, t));
}

fn previousAt(layer: u32, world: vec2f) -> Cell {
    let layerInfo = params.patches[layer];
    if (layerInfo.previous.w < 0.5 || layerInfo.previous.z <= 0.0) { return zeroCell(); }
    let uv = (world - layerInfo.previous.xy) / layerInfo.previous.z;
    if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return zeroCell(); }
    let n = params.counts.x;
    let p = clamp(uv * f32(n) - vec2f(0.5), vec2f(0.0), vec2f(f32(n - 1u)));
    let lo = vec2u(floor(p));
    let hi = min(lo + vec2u(1u), vec2u(n - 1u));
    let f = fract(p);
    let c00 = previousField[indexOf(layer, lo.x, lo.y)];
    let c10 = previousField[indexOf(layer, hi.x, lo.y)];
    let c01 = previousField[indexOf(layer, lo.x, hi.y)];
    let c11 = previousField[indexOf(layer, hi.x, hi.y)];
    return mixCell(mixCell(c00, c10, f.x), mixCell(c01, c11, f.x), f.y);
}

fn segmentDistance(point: vec2f, a: vec2f, b: vec2f) -> f32 {
    let ab = b - a;
    let d2 = max(dot(ab, ab), 1e-8);
    let t = clamp(dot(point - a, ab) / d2, 0.0, 1.0);
    return distance(point, a + t * ab);
}

fn decay(value: f32, dt: f32, life: f32) -> f32 {
    return value * exp(-dt / max(life, 1e-3));
}

@compute @workgroup_size(8, 8, 1)
fn step(@builtin(global_invocation_id) gid: vec3u) {
    let n = params.counts.x;
    let layer = gid.z;
    if (gid.x >= n || gid.y >= n || layer >= params.counts.y) { return; }
    let outputIndex = indexOf(layer, gid.x, gid.y);
    if ((params.counts.w & (1u << layer)) == 0u) {
        nextField[outputIndex] = zeroCell();
        return;
    }

    let layerInfo = params.patches[layer];
    let cell = layerInfo.current.w;
    let world = layerInfo.current.xy + (vec2f(gid.xy) + vec2f(0.5)) * cell;
    let waveSpeed = sqrt(9.81 * max(2.0 * cell, 0.25));
    // Explicit 2-D wave step: keep c*dt/dx below its conservative CFL bound.
    let dt = min(clamp(params.time.x, 0.0, 0.1), 0.45 * cell / waveSpeed);

    // Wave equation in world space.  Its speed follows the grid scale so the
    // explicit step remains stable while retaining metre-scale transverse
    // waves.  An absorbing rim prevents the periodic return seen in a simple
    // wrapped field.
    var state = previousAt(layer, world);
    let transported = previousAt(layer, world - state.b.zw * dt);
    state.a.zw = transported.a.zw;
    state.b = transported.b;
    let left = previousAt(layer, world - vec2f(cell, 0.0)).a.x;
    let right = previousAt(layer, world + vec2f(cell, 0.0)).a.x;
    let down = previousAt(layer, world - vec2f(0.0, cell)).a.x;
    let up = previousAt(layer, world + vec2f(0.0, cell)).a.x;
    let laplacian = (left + right + down + up - 4.0 * state.a.x) / max(cell * cell, 1e-4);
    state.a.y += waveSpeed * waveSpeed * laplacian * dt;
    state.a.y = decay(state.a.y, dt, params.time.z);
    state.a.x += state.a.y * dt;

    state.a.z *= exp(-dt * mix(params.lives1.z, 1.0, clamp(state.a.z, 0.0, 1.0)) /
                     max(params.lives0.x, 1e-3));
    state.a.w = decay(state.a.w, dt, params.lives0.y);
    state.b.x = decay(state.b.x, dt, params.lives0.z);
    state.b.y = decay(state.b.y, dt, params.lives0.w);
    state.b.z = decay(state.b.z, dt, params.lives1.x);
    state.b.w = decay(state.b.w, dt, params.lives1.x);

    for (var i = 0u; i < params.counts.z; i++) {
        let source = sources[i];
        let radius = max(source.motion.z, 0.5 * cell);
        let d = segmentDistance(world, source.path.xy, source.path.zw);
        let amount = exp(-0.5 * d * d / (radius * radius));
        if (amount > 1e-4) {
            let deposit = 1.0 - exp(-4.0 * dt * amount);
            state.a.z = 1.0 - (1.0 - clamp(state.a.z, 0.0, 1.0)) *
                                (1.0 - clamp(source.motion.w * deposit, 0.0, 1.0));
            state.a.w = 1.0 - (1.0 - clamp(state.a.w, 0.0, 1.0)) *
                                (1.0 - clamp(source.contents.x * deposit, 0.0, 1.0));
            state.b.x = max(state.b.x, source.contents.y * amount);
            state.b.y = max(state.b.y, source.contents.z * amount);
            state.b.zw = mix(state.b.zw, source.motion.xy, deposit);
        }

        let owner = i32(round(source.shape.z));
        if (source.contents.w != 0.0 && owner == i32(layer)) {
            let axisA = source.path.zw - source.shape.xy;
            let axisB = source.path.zw + source.shape.xy;
            let pushDistance = segmentDistance(world, axisA, axisB);
            let pressure = exp(-0.5 * pushDistance * pushDistance / (radius * radius));
            let speed = distance(source.path.xy, source.path.zw) / max(params.time.x, 1e-3);
            let moving = smoothstep(0.05, 0.6, speed);
            let depthLoss = 1.0 / (1.0 + max(source.depth.x, 0.0) / radius);
            let accel = -0.06 * source.contents.w * pressure * moving * depthLoss /
                        (1025.0 * PI * radius * radius * max(radius, cell));
            state.a.y += accel * dt * params.time.w;
        }
    }

    // A little eddy diffusion tears a solid deposit into a soft trail without
    // blurring the gravity-wave height itself.
    let neighbour = 0.25 * (previousAt(layer, world - vec2f(cell, 0.0)).a.zw +
                            previousAt(layer, world + vec2f(cell, 0.0)).a.zw +
                            previousAt(layer, world - vec2f(0.0, cell)).a.zw +
                            previousAt(layer, world + vec2f(0.0, cell)).a.zw);
    let spread = clamp(params.lives1.y * max(state.b.x, 0.0) * dt / max(cell, 1e-3), 0.0, 0.25);
    state.a.zw = mix(state.a.zw, neighbour, spread);

    let uv = (world - layerInfo.current.xy) / layerInfo.current.z;
    let rim = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
    let absorb = smoothstep(0.0, 0.08, rim);
    state.a.xy *= absorb;
    nextField[outputIndex] = state;
}
