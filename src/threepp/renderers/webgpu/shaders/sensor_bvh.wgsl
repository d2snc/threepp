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
struct ScanInfo { rayCount: u32, tlasCount: u32, pad1: u32, pad2: u32 };
struct OceanInfo {
    counts: vec4u, // cascade dimensions, active mask
    offsets: vec4u, // vec2 offsets in the packed height field
    tiles: vec4f,  // three tile sizes, wave scale
    extent: vec4f, // half x/z, centre x/z
    shape: vec4f,  // base y, normal step, active, reserved
    ids: vec4i,    // stable instance id in x
    wake: vec4u,   // resolution, layers, live mask, vec2 offset
    wakePatches: array<vec4f, 8>, // origin x/z, size, texel
    climate: vec4f,
    boundsOffsets: vec4u,
    minGain: vec4f,
    maxGain: vec4f,
};

@group(0) @binding(0) var<storage, read> tlasNodes: array<Node>;
@group(0) @binding(1) var<storage, read> instanceRefs: array<u32>;
@group(0) @binding(2) var<storage, read> instances: array<Instance>;
@group(0) @binding(3) var<storage, read> blasNodes: array<Node>;
@group(0) @binding(4) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(5) var<storage, read> rays: array<Ray>;
@group(0) @binding(6) var<storage, read_write> hits: array<Hit>;
@group(0) @binding(7) var<uniform> scan: ScanInfo;
@group(0) @binding(8) var<uniform> ocean: OceanInfo;
@group(0) @binding(9) var<storage, read> oceanHeights: array<vec2f>;
@group(0) @binding(10) var oceanClimateMap: texture_2d<f32>;

fn wrapOceanIndex(value: i32, n: u32) -> u32 {
    let m = value % i32(n);
    return u32(select(m + i32(n), m, m >= 0));
}

fn oceanSplineWeights(t: f32) -> vec4f {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4f((-t3 + 3.0 * t2 - 3.0 * t + 1.0) / 6.0,
                 (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
                 (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
                 t3 / 6.0);
}

fn oceanBilinear(offset: u32, n: u32, uv: vec2f) -> f32 {
    let p = fract(uv) * f32(n) - vec2f(0.5);
    let base = vec2i(floor(p));
    let f = fract(p);
    let x0 = wrapOceanIndex(base.x, n);
    let y0 = wrapOceanIndex(base.y, n);
    let x1 = (x0 + 1u) & (n - 1u);
    let y1 = (y0 + 1u) & (n - 1u);
    let a = oceanHeights[offset + y0 * n + x0].x;
    let b = oceanHeights[offset + y0 * n + x1].x;
    let c = oceanHeights[offset + y1 * n + x0].x;
    let d = oceanHeights[offset + y1 * n + x1].x;
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

fn oceanBicubic(offset: u32, n: u32, uv: vec2f) -> f32 {
    let p = fract(uv) * f32(n) - vec2f(0.5);
    let base = vec2i(floor(p));
    let wx = oceanSplineWeights(fract(p.x));
    let wy = oceanSplineWeights(fract(p.y));
    var result = 0.0;
    for (var y = 0; y < 4; y++) {
        for (var x = 0; x < 4; x++) {
            let index = wrapOceanIndex(base.x + x - 1, n) + wrapOceanIndex(base.y + y - 1, n) * n;
            result += oceanHeights[offset + index].x * wx[x] * wy[y];
        }
    }
    return result;
}

fn rotateCascade(p: vec2f) -> vec2f {
    return vec2f(0.894427191 * p.x - 0.447213595 * p.y,
                 0.447213595 * p.x + 0.894427191 * p.y);
}

fn oceanHeightAt(p: vec2f) -> f32 {
    var height = 0.0;
    var wakeHeight = 0.0;
    let gain = climateAt(oceanClimateMap, ocean.climate, p);
    if ((ocean.counts.w & 1u) != 0u) {
        height += gain.x * oceanBicubic(ocean.offsets.x, ocean.counts.x, p / ocean.tiles.x) / ocean.tiles.x;
    }
    if ((ocean.counts.w & 2u) != 0u) {
        let q = rotateCascade(p) / ocean.tiles.y;
        height += gain.y * oceanBicubic(ocean.offsets.y, ocean.counts.y, q) / ocean.tiles.y;
    }
    if ((ocean.counts.w & 4u) != 0u) {
        height += gain.z * oceanBilinear(ocean.offsets.z, ocean.counts.z, p / ocean.tiles.z) / ocean.tiles.z;
    }
    if (ocean.wake.x > 0u) {
        let n = ocean.wake.x;
        for (var layer = 0u; layer < 8u; layer++) {
            if (layer >= ocean.wake.y || (ocean.wake.z & (1u << layer)) == 0u) { continue; }
            let layerInfo = ocean.wakePatches[layer];
            let uv = (p - layerInfo.xy) / layerInfo.z;
            if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { continue; }
            let at = ocean.wake.w + layer * n * n;
            let q = clamp(uv * f32(n) - vec2f(0.5), vec2f(0.0), vec2f(f32(n - 1u)));
            let lo = vec2u(floor(q));
            let hi = min(lo + vec2u(1u), vec2u(n - 1u));
            let f = fract(q);
            let a = oceanHeights[at + lo.y * n + lo.x].x;
            let b = oceanHeights[at + lo.y * n + hi.x].x;
            let c = oceanHeights[at + hi.y * n + lo.x].x;
            let d = oceanHeights[at + hi.y * n + hi.x].x;
            wakeHeight += mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
        }
    }
    return ocean.shape.x + height * ocean.tiles.w + wakeHeight;
}

// Each pyramid texel bounds descendants in a 2x2 block. Select a level
// with at most four covered texels. The input rectangle includes the full
// interpolation stencil, whose positive weights keep the result in range.
fn fieldBounds(firstLevel: u32, field: u32, n: u32, layers: u32, layer: u32,
               lower: vec2f, upper: vec2f, periodic: bool) -> vec2f {
    if (n == 1u) { return vec2f(oceanHeights[field + layer].x); }
    var lo = lower;
    var hi = upper;
    if (!periodic) {
        lo = clamp(lo, vec2f(0.0), vec2f(f32(n - 1u)));
        hi = clamp(hi, vec2f(0.0), vec2f(f32(n - 1u)));
    }
    var width = (n + 1u) / 2u;
    var offset = firstLevel;
    lo = floor(lo * 0.5);
    hi = floor(hi * 0.5);
    while (width > 1u && any(hi - lo > vec2f(1.0))) {
        offset += width * width * layers;
        width = (width + 1u) / 2u;
        lo = floor(lo * 0.5);
        hi = floor(hi * 0.5);
    }
    let base = offset + layer * width * width;
    if (width == 1u) { return oceanHeights[base]; }
    let x0 = wrapOceanIndex(i32(lo.x), width);
    let y0 = wrapOceanIndex(i32(lo.y), width);
    let x1 = wrapOceanIndex(i32(hi.x), width);
    let y1 = wrapOceanIndex(i32(hi.y), width);
    let a = oceanHeights[base + y0 * width + x0];
    let b = oceanHeights[base + y0 * width + x1];
    let c = oceanHeights[base + y1 * width + x0];
    let d = oceanHeights[base + y1 * width + x1];
    return vec2f(min(min(a.x, b.x), min(c.x, d.x)), max(max(a.y, b.y), max(c.y, d.y)));
}

fn surfaceBounds(start: vec2f, end: vec2f) -> vec2f {
    var height = vec2f(ocean.shape.x);
    for (var i = 0u; i < 3u; i++) {
        if ((ocean.counts.w & (1u << i)) == 0u) { continue; }
        let n = ocean.counts[i];
        let scale = f32(n) / ocean.tiles[i];
        let a = select(start, rotateCascade(start), i == 1u) * scale - 0.5;
        let b = select(end, rotateCascade(end), i == 1u) * scale - 0.5;
        let apron = select(1.0, 0.0, i == 2u);
        let bounds = fieldBounds(ocean.boundsOffsets[i], ocean.offsets[i], n, 1u, 0u,
                                 floor(min(a, b)) - apron, floor(max(a, b)) + (1.0 + apron), true);
        let gains = vec2f(ocean.minGain[i], ocean.maxGain[i]) * (ocean.tiles.w / ocean.tiles[i]);
        let p = bounds.x * gains;
        let q = bounds.y * gains;
        height += vec2f(min(min(p.x, p.y), min(q.x, q.y)), max(max(p.x, p.y), max(q.x, q.y)));
    }
    let n = ocean.wake.x;
    if (n > 0u) {
        for (var layer = 0u; layer < ocean.wake.y; layer++) {
            if ((ocean.wake.z & (1u << layer)) == 0u) { continue; }
            let region = ocean.wakePatches[layer];
            let lo = (min(start, end) - region.xy) / region.z;
            let hi = (max(start, end) - region.xy) / region.z;
            if (any(lo > vec2f(1.0)) || any(hi < vec2f(0.0))) { continue; }
            let bounds = fieldBounds(ocean.boundsOffsets.w, ocean.wake.w, n, ocean.wake.y, layer,
                                     floor(lo * f32(n) - 0.5), floor(hi * f32(n) - 0.5) + 1.0, false);
            // Outside the wake patch the contribution is zero.
            height += vec2f(min(bounds.x, 0.0), max(bounds.y, 0.0));
        }
    }
    return height + vec2f(-1e-4, 1e-4);
}

fn surfaceResidual(ray: Ray, t: f32) -> f32 {
    let p = ray.origin + t * ray.direction;
    return p.y - oceanHeightAt(p.xz);
}

fn refineOceanHit(ray: Ray, start: f32, end: f32, positive: bool) -> f32 {
    var lo = start;
    var hi = end;
    for (var i = 0u; i < 17u && hi - lo > 2e-5; i++) {
        let mid = (lo + hi) * 0.5;
        if (mid == lo || mid == hi) { break; }
        if ((surfaceResidual(ray, mid) > 0.0) == positive) { lo = mid; }
        else { hi = mid; }
    }
    return (lo + hi) * 0.5;
}

fn oceanNormalAt(ray: Ray, t: f32) -> vec4f {
    let p = ray.origin.xz + t * ray.direction.xz;
    let e = max(ocean.shape.y, 0.05);
    let x = oceanHeightAt(p + vec2f(e, 0.0)) - oceanHeightAt(p - vec2f(e, 0.0));
    let z = oceanHeightAt(p + vec2f(0.0, e)) - oceanHeightAt(p - vec2f(0.0, e));
    return vec4f(t, x / (2.0 * e), z / (2.0 * e), 1.0);
}

// Clip to the water's footprint and the nearest mesh hit. The hierarchy
// rejects intervals whose whole height range lies clear of the ray. Visit
// the near half first, so a ray grazing several crests picks the first one.
fn oceanHit(ray: Ray, maximum: f32) -> vec4f {
    let miss = vec4f(-1.0);
    if (ocean.shape.z < 0.5 || ocean.counts.w == 0u) { return miss; }
    var lo = ray.minDistance;
    var hi = maximum;
    let local = ray.origin.xz - ocean.extent.zw;
    let horizontal = ray.direction.xz;
    for (var axis = 0u; axis < 2u; axis++) {
        let halfExtent = ocean.extent[axis];
        if (abs(horizontal[axis]) < 1e-20) {
            if (abs(local[axis]) > halfExtent) { return miss; }
        } else {
            let a = (-halfExtent - local[axis]) / horizontal[axis];
            let b = ( halfExtent - local[axis]) / horizontal[axis];
            lo = max(lo, min(a, b));
            hi = min(hi, max(a, b));
            if (lo > hi) { return miss; }
        }
    }
    let speed = length(horizontal);
    if (speed < 1e-6 && abs(ray.direction.y) > 1e-6) {
        let t = (oceanHeightAt(ray.origin.xz) - ray.origin.y) / ray.direction.y;
        if (t >= lo && t <= hi) { return oceanNormalAt(ray, t); }
        return miss;
    }
    let coastal = surfaceBounds(ray.origin.xz + lo * horizontal, ray.origin.xz + hi * horizontal);
    if (abs(ray.direction.y) > 1e-6) {
        let a = (coastal.x - ray.origin.y) / ray.direction.y;
        let b = (coastal.y - ray.origin.y) / ray.direction.y;
        lo = max(lo, min(a, b));
        hi = min(hi, max(a, b));
    } else if (min(ray.origin.y + lo * ray.direction.y, ray.origin.y + hi * ray.direction.y) > coastal.y ||
               max(ray.origin.y + lo * ray.direction.y, ray.origin.y + hi * ray.direction.y) < coastal.x) {
        return miss;
    }
    if (hi < lo) { return miss; }
    var leaf = 0.25;
    for (var i = 0u; i < 3u; i++) {
        if ((ocean.counts.w & (1u << i)) != 0u) {
            leaf = min(leaf, 0.5 * ocean.tiles[i] / f32(ocean.counts[i]));
        }
    }
    leaf = max(leaf, 0.02);
    var remaining: array<vec2f, 24>;
    var count = 1u;
    remaining[0] = vec2f(lo, hi);
    for (var i = 0u; i < 192u && count > 0u; i++) {
        count--;
        let segment = remaining[count];
        let a = ray.origin + segment.x * ray.direction;
        let b = ray.origin + segment.y * ray.direction;
        let bounds = surfaceBounds(a.xz, b.xz);
        if (min(a.y, b.y) > bounds.y || max(a.y, b.y) < bounds.x) { continue; }
        let mid = (segment.x + segment.y) * 0.5;
        if ((segment.y - segment.x) * speed <= leaf || count >= 23u || mid == segment.x || mid == segment.y) {
            let fa = a.y - oceanHeightAt(a.xz);
            let fm = surfaceResidual(ray, mid);
            let fb = b.y - oceanHeightAt(b.xz);
            if (abs(fa) < 1e-5) { return oceanNormalAt(ray, segment.x); }
            if ((fa > 0.0) != (fm > 0.0)) { return oceanNormalAt(ray, refineOceanHit(ray, segment.x, mid, fa > 0.0)); }
            if ((fm > 0.0) != (fb > 0.0)) { return oceanNormalAt(ray, refineOceanHit(ray, mid, segment.y, fm > 0.0)); }
            if (abs(fb) < 1e-5) { return oceanNormalAt(ray, segment.y); }
        } else {
            remaining[count] = vec2f(mid, segment.y);
            remaining[count + 1u] = vec2f(segment.x, mid);
            count += 2u;
        }
    }
    // Long grazing paths may use the subdivision budget before reaching a
    // crossing. If the remaining intervals still contain a sign change,
    // preserve a water return instead of exposing geometry below the sea.
    while (count > 0u) {
        count--;
        let segment = remaining[count];
        let a = surfaceResidual(ray, segment.x) > 0.0;
        if (a != (surfaceResidual(ray, segment.y) > 0.0)) {
            return oceanNormalAt(ray, refineOceanHit(ray, segment.x, segment.y, a));
        }
    }
    return miss;
}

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
    while (tlasIndex < scan.tlasCount) {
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
                        let inv = instance.inverseModel;
                        let normalMatrix = transpose(mat3x3f(inv[0].xyz, inv[1].xyz, inv[2].xyz));
                        var normal = normalize(normalMatrix * cross(tri.e1, tri.e2));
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
    let sea = oceanHit(ray, best);
    if (sea.w > 0.5) {
        best = sea.x;
        bestNormal = normalize(vec3f(-sea.y, 1.0, -sea.z));
        if (dot(bestNormal, ray.direction) > 0.0) { bestNormal = -bestNormal; }
        bestId = ocean.ids.x;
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
