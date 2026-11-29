// Packs one FFT cascade's separate height and horizontal-displacement fields
// into the common surface buffer consumed by ocean_displace.wgsl.  Packing
// keeps the displacement pipeline comfortably below WebGPU's guaranteed
// eight storage-buffer limit while leaving the FFT kernels unchanged.

struct Params {
    count: u32,
    destination: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> heights: array<vec2f>;
@group(0) @binding(2) var<storage, read> displacements: array<vec2f>;
@group(0) @binding(3) var<storage, read_write> surface: array<vec4f>;

@compute @workgroup_size(64)
fn pack(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= params.count) { return; }
    surface[params.destination + gid.x] = vec4f(heights[gid.x], displacements[gid.x]);
}
