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
