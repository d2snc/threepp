// Stackless BVH traversal for the radar and sonar rays (SensorRayTracer): a
// TLAS over instance bounds, then each instance's BLAS in its object space.
// Nodes carry escape indices (where to continue when a box is missed or a leaf
// is done), so no stack is needed; src/threepp/renderers/common/SensorBvh.cpp
// builds both levels and is the CPU reference for this kernel.
//
// BLAS node indices, escape links and triangle indices are relative to the
// instance's nodeOffset and triangleOffset. That lets WebGPUSensors move a
// geometry's block inside the shared arena with a buffer copy, without the CPU
// copy of the BVH that rewriting absolute indices would need.

struct Node {
    minBounds: vec3<f32>, first: u32,
    maxBounds: vec3<f32>, count: u32,
    escape: u32, pad0: u32, pad1: u32, pad2: u32,
};
struct Triangle {
    a: vec3<f32>, ignoredInstance: u32,
    e1: vec3<f32>, materialIndex: u32,
    e2: vec3<f32>, primitiveIndex: u32,
};
struct Instance {
    model: mat4x4<f32>,
    inverseModel: mat4x4<f32>,
    nodeOffset: u32, nodeCount: u32, triangleOffset: u32, instanceId: i32,
};
struct Ray {
    origin: vec3<f32>, minDistance: f32,
    direction: vec3<f32>, maxDistance: f32,
};
struct Hit {
    position: vec3<f32>, distance: f32,
    normal: vec3<f32>, instanceId: i32,
    returnNo: i32, returnKind: i32, pad0: u32, pad1: u32,
};
struct ScanInfo { rayCount: u32, pad0: u32, pad1: u32, pad2: u32 };

@group(0) @binding(0) var<storage, read> tlasNodes: array<Node>;
@group(0) @binding(1) var<storage, read> instanceRefs: array<u32>;
@group(0) @binding(2) var<storage, read> instances: array<Instance>;
@group(0) @binding(3) var<storage, read> blasNodes: array<Node>;
@group(0) @binding(4) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(5) var<storage, read> rays: array<Ray>;
@group(0) @binding(6) var<storage, read_write> hits: array<Hit>;
@group(0) @binding(7) var<uniform> scan: ScanInfo;

fn boxHit(node: Node, origin: vec3<f32>, direction: vec3<f32>, minT: f32, maxT: f32) -> bool {
    var lo = minT;
    var hi = maxT;
    for (var axis = 0u; axis < 3u; axis++) {
        let o = origin[axis];
        let d = direction[axis];
        if (abs(d) < 1.0e-20) {
            if (o < node.minBounds[axis] || o > node.maxBounds[axis]) { return false; }
        } else {
            let inv = 1.0 / d;
            let a = (node.minBounds[axis] - o) * inv;
            let b = (node.maxBounds[axis] - o) * inv;
            lo = max(lo, min(a, b));
            hi = min(hi, max(a, b));
            if (lo > hi) { return false; }
        }
    }
    return true;
}

fn triangleHit(tri: Triangle, origin: vec3<f32>, direction: vec3<f32>, minT: f32, maxT: f32) -> f32 {
    let p = cross(direction, tri.e2);
    let det = dot(tri.e1, p);
    if (abs(det) < 1.0e-9) { return -1.0; }
    let inv = 1.0 / det;
    let s = origin - tri.a;
    let u = dot(s, p) * inv;
    if (u < 0.0 || u > 1.0) { return -1.0; }
    let q = cross(s, tri.e1);
    let v = dot(direction, q) * inv;
    if (v < 0.0 || u + v > 1.0) { return -1.0; }
    let t = dot(tri.e2, q) * inv;
    return select(-1.0, t, t >= minT && t <= maxT);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let rayIndex = invocation.x;
    if (rayIndex >= scan.rayCount) { return; }
    let ray = rays[rayIndex];
    var best = ray.maxDistance;
    var bestNormal = vec3<f32>(0.0);
    var bestId = -1;
    var tlasIndex = 0u;
    while (tlasIndex < arrayLength(&tlasNodes)) {
        let top = tlasNodes[tlasIndex];
        if (!boxHit(top, ray.origin, ray.direction, ray.minDistance, best)) {
            tlasIndex = top.escape;
            continue;
        }
        if (top.count == 0u) {
            tlasIndex++;
            continue;
        }
        for (var leafIndex = 0u; leafIndex < top.count; leafIndex++) {
            let instance = instances[instanceRefs[top.first + leafIndex]];
            let localOrigin = (instance.inverseModel * vec4<f32>(ray.origin, 1.0)).xyz;
            let localDirection = (instance.inverseModel * vec4<f32>(ray.direction, 0.0)).xyz;
            var nodeIndex = 0u;
            while (nodeIndex < instance.nodeCount) {
                let node = blasNodes[instance.nodeOffset + nodeIndex];
                if (!boxHit(node, localOrigin, localDirection, ray.minDistance, best)) {
                    nodeIndex = node.escape;
                    continue;
                }
                if (node.count == 0u) {
                    nodeIndex++;
                    continue;
                }
                for (var i = 0u; i < node.count; i++) {
                    let tri = triangles[instance.triangleOffset + node.first + i];
                    let distance = triangleHit(tri, localOrigin, localDirection, ray.minDistance, best);
                    if (distance >= 0.0 && distance < best) {
                        best = distance;
                        var normal = normalize((instance.model * vec4<f32>(cross(tri.e1, tri.e2), 0.0)).xyz);
                        if (dot(normal, ray.direction) > 0.0) { normal = -normal; }
                        bestNormal = normal;
                        bestId = instance.instanceId;
                    }
                }
                nodeIndex++;
            }
        }
        tlasIndex++;
    }
    var out: Hit;
    if (bestId >= 0) {
        out.position = ray.origin + best * ray.direction;
        out.distance = best;
        out.normal = bestNormal;
        out.instanceId = bestId;
        out.returnNo = 1;
        out.returnKind = 0;
    } else {
        out.position = vec3<f32>(0.0);
        out.distance = 0.0;
        out.normal = vec3<f32>(0.0);
        out.instanceId = -1;
        out.returnNo = 0;
        out.returnKind = 0;
    }
    out.pad0 = 0u;
    out.pad1 = 0u;
    hits[rayIndex] = out;
}
