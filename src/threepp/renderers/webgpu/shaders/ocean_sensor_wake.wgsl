// Extracts the ripple height from the producer-wake state into the ocean's
// already-bound sensor height buffer. Radar/sonar therefore need no ninth
// storage binding beyond WebGPU's guaranteed per-stage limit.

struct Params {
    counts: vec4u, // resolution, layers, destination vec2 offset, reserved
};

struct Cell {
    a: vec4f,
    b: vec4f,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> wakeField: array<Cell>;
@group(0) @binding(2) var<storage, read_write> sensorHeights: array<vec2f>;

@compute @workgroup_size(64)
fn pack(@builtin(global_invocation_id) gid: vec3u) {
    let count = params.counts.x * params.counts.x * params.counts.y;
    if (gid.x >= count) { return; }
    sensorHeights[params.counts.z + gid.x] = vec2f(wakeField[gid.x].a.x, 0.0);
}

@compute @workgroup_size(8, 8)
fn reduceBounds(@builtin(global_invocation_id) gid: vec3u) {
    let n = params.counts.x;
    let size = (n + 1u) / 2u;
    if (gid.x >= size || gid.y >= size || gid.z >= params.counts.y) { return; }
    let leaf = (params.counts.w & 0x80000000u) != 0u;
    let src = (params.counts.w & 0x7fffffffu) + gid.z * n * n;
    let p = gid.xy * 2u;
    let hi = min(p + 1u, vec2u(n - 1u));
    let a = sensorHeights[src + p.y * n + p.x];
    let b = sensorHeights[src + p.y * n + hi.x];
    let c = sensorHeights[src + hi.y * n + p.x];
    let d = sensorHeights[src + hi.y * n + hi.x];
    let lo = min(min(a.x, b.x), min(c.x, d.x));
    let hiHeight = select(max(max(a.y, b.y), max(c.y, d.y)), max(max(a.x, b.x), max(c.x, d.x)), leaf);
    sensorHeights[params.counts.z + gid.z * size * size + gid.y * size + gid.x] = vec2f(lo, hiHeight);
}
