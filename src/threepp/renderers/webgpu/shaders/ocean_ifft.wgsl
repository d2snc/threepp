// In-place, unnormalised two-dimensional inverse FFT. C++ substitutes the
// literal size/log-size below and creates one pair of pipelines per cascade.
// Height and packed horizontal displacement travel together in vec4 workgroup
// memory, so a cascade needs one row and one column dispatch.

const N: u32 = __N__u;
const H: u32 = __HALF_N__u;
const LOG_N: u32 = __LOG_N__u;
const PI: f32 = 3.14159265358979323846;

@group(0) @binding(0) var<storage, read_write> heightField: array<vec2f>;
@group(0) @binding(1) var<storage, read_write> displacementField: array<vec2f>;
var<workgroup> lineBuffer: array<vec4f, __DOUBLE_N__>;

fn complexMul(a: vec2f, b: vec2f) -> vec2f {
    return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn transform(vertical: bool, line: u32, thread: u32) {
    var e = thread;
    while (e < N) {
        let index = select(line * N + e, e * N + line, vertical);
        lineBuffer[e] = vec4f(heightField[index], displacementField[index]);
        e += 256u;
    }
    workgroupBarrier();

    var source = 0u;
    for (var stage = 0u; stage < LOG_N; stage++) {
        if (thread < H) {
            let b = N >> (stage + 1u);
            let q = thread / b;
            let i = 2u * b * q + (thread - q * b);
            let angle = 2.0 * PI * f32(q * b) / f32(N);
            let w = vec2f(cos(angle), sin(angle));
            let a = lineBuffer[source + i];
            let c = lineBuffer[source + i + b];
            let hc = complexMul(w, c.xy);
            let dc = complexMul(w, c.zw);
            let destination = N - source;
            lineBuffer[destination + thread] = vec4f(a.xy + hc, a.zw + dc);
            lineBuffer[destination + thread + H] = vec4f(a.xy - hc, a.zw - dc);
        }
        source = N - source;
        workgroupBarrier();
    }

    e = thread;
    while (e < N) {
        let index = select(line * N + e, e * N + line, vertical);
        var value = lineBuffer[source + e];
        if (vertical && ((line + e) & 1u) != 0u) { value = -value; }
        heightField[index] = value.xy;
        displacementField[index] = value.zw;
        e += 256u;
    }
}

@compute @workgroup_size(256)
fn horizontal(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) thread: u32) {
    transform(false, group.x, thread);
}

@compute @workgroup_size(256)
fn vertical(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) thread: u32) {
    transform(true, group.x, thread);
}
