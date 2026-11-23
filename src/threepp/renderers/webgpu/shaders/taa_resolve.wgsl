// Temporal resolve and upscale: the jittered scene image at the internal
// resolution is accumulated into a history at the output resolution. Each
// output pixel
//   - reconstructs the current frame where its content landed under this
//     frame's jitter (a bilinear sample at the jitter-compensated position),
//   - follows the motion vector of the nearest surface in its 3 x 3
//     neighbourhood back into the previous history (Catmull-Rom, five taps),
//   - drops the history where the depth there does not belong to the same
//     surface (disocclusion) or the reprojection left the screen,
//   - clips what remains to the current neighbourhood's colour box in YCoCg,
//     and blends it with the current frame in a reversibly tone-mapped space,
//     so a single bright sample does not flicker.
// Alpha (coverage, see present.wgsl) is resolved with the colour.
// Prefixed with common.wgsl.

struct Temporal {
    inverseViewProjection: mat4x4f,// jittered, this frame
    previousViewProjection: mat4x4f,// unjittered, the previous frame
    jitter: vec4f,// xy: shift of this frame's image in internal pixels (x right, y down)
    sizes: vec4f,// xy: internal size, zw: output size
    params: vec4f,// x: weight of the current frame, y: 1 when the history restarts, z: relative depth tolerance
    depth: vec4f,// previous projection: x = P[10], y = P[14], z = 1 for a perspective camera
};

@group(0) @binding(0) var currentColor: texture_2d<f32>;
@group(0) @binding(1) var currentDepth: texture_depth_2d;
@group(0) @binding(2) var motionTexture: texture_2d<f32>;
@group(0) @binding(3) var historyColor: texture_2d<f32>;
@group(0) @binding(4) var previousDepth: texture_depth_2d;
@group(0) @binding(5) var linearSampler: sampler;
@group(0) @binding(6) var<uniform> temporal: Temporal;

@vertex
fn vsMain(@builtin(vertex_index) index: u32) -> FullscreenOut {
    return fullscreenVertex(index);
}

fn toYCoCg(c: vec3f) -> vec3f {
    return vec3f(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}

fn fromYCoCg(c: vec3f) -> vec3f {
    return vec3f(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

// Reversible tone curve (Karis): blending in this space keeps a lone bright
// sample from dominating the history.
fn compress(c: vec3f) -> vec3f {
    return c / (1.0 + max(c.r, max(c.g, c.b)));
}

fn expand(c: vec3f) -> vec3f {
    return c / max(1.0 - max(c.r, max(c.g, c.b)), 1e-4);
}

// Catmull-Rom through bilinear taps, the four corner taps dropped (Jimenez,
// Filmic SMAA): sharp enough that the history does not blur over frames.
fn sampleHistory(uv: vec2f) -> vec4f {
    let size = temporal.sizes.zw;
    let position = uv * size;
    let centre = floor(position - 0.5) + 0.5;
    let f = position - centre;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let p0 = (centre - 1.0) / size;
    let p3 = (centre + 2.0) / size;
    let p12 = (centre + w2 / w12) / size;
    var result = textureSampleLevel(historyColor, linearSampler, vec2f(p12.x, p0.y), 0.0) * (w12.x * w0.y);
    result += textureSampleLevel(historyColor, linearSampler, vec2f(p0.x, p12.y), 0.0) * (w0.x * w12.y);
    result += textureSampleLevel(historyColor, linearSampler, p12, 0.0) * (w12.x * w12.y);
    result += textureSampleLevel(historyColor, linearSampler, vec2f(p3.x, p12.y), 0.0) * (w3.x * w12.y);
    result += textureSampleLevel(historyColor, linearSampler, vec2f(p12.x, p3.y), 0.0) * (w12.x * w3.y);
    let weight = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max(result / weight, vec4f(0.0));
}

fn previousLinearDepth(depth: f32) -> f32 {
    if (temporal.depth.z > 0.5) {
        return temporal.depth.y / (depth + temporal.depth.x);
    }
    return (temporal.depth.y - depth) / temporal.depth.x;
}

@fragment
fn fsMain(in: FullscreenOut) -> @location(0) vec4f {
    let inSize = temporal.sizes.xy;
    let outSize = temporal.sizes.zw;
    let maxPixel = vec2i(inSize) - vec2i(1);
    let uv = in.position.xy / outSize;
    // Where this output pixel's content landed in the jittered image.
    let sampleUv = uv + temporal.jitter.xy / inSize;
    let centrePixel = clamp(vec2i(floor(sampleUv * inSize)), vec2i(0), maxPixel);

    // The neighbourhood's colour box and its nearest surface.
    var low = vec4f(1e30);
    var high = vec4f(-1e30);
    var nearestDepth = 2.0;
    var nearestPixel = centrePixel;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let p = clamp(centrePixel + vec2i(dx, dy), vec2i(0), maxPixel);
            let c = textureLoad(currentColor, p, 0);
            let v = vec4f(toYCoCg(compress(max(c.rgb, vec3f(0.0)))), c.a);
            low = min(low, v);
            high = max(high, v);
            let d = textureLoad(currentDepth, p, 0);
            if (d < nearestDepth) {
                nearestDepth = d;
                nearestPixel = p;
            }
        }
    }
    let current = textureSampleLevel(currentColor, linearSampler, sampleUv, 0.0);
    if (temporal.params.y > 0.5) {
        return current;
    }

    let velocity = textureLoad(motionTexture, nearestPixel, 0).xy;
    let previousUv = uv - velocity;
    if (any(previousUv < vec2f(0.0)) || any(previousUv > vec2f(1.0))) {
        return current;
    }

    // The nearest surface reprojected into the previous frame: the depth it
    // had there (static assumption) against the depth the previous frame
    // stored where the motion vector points. A different surface there means
    // this pixel was hidden last frame and its history belongs to something
    // else.
    let pixelUv = (vec2f(nearestPixel) + 0.5) / inSize;
    let ndc = vec2f(pixelUv.x * 2.0 - 1.0, 1.0 - pixelUv.y * 2.0);
    let worldH = temporal.inverseViewProjection * vec4f(ndc, nearestDepth, 1.0);
    let world = worldH.xyz / worldH.w;
    let previousClip = temporal.previousViewProjection * vec4f(world, 1.0);
    let expectedDepth = previousLinearDepth(saturate(previousClip.z / max(previousClip.w, 1e-6)));
    let previousPixel = clamp(vec2i(floor(previousUv * inSize)), vec2i(0), maxPixel);
    // A jittered silhouette can move by one internal pixel even when the
    // scene is completely static. Comparing only the centre texel then
    // rejects valid history on alternating frames and makes thin edges
    // shimmer. Dilate the previous-depth test by one texel and accept the
    // closest matching surface. Real disocclusions still fail because the
    // newly exposed region has no matching depth in this neighbourhood.
    var closestStoredDepth = previousLinearDepth(textureLoad(previousDepth, previousPixel, 0));
    var depthError = abs(expectedDepth - closestStoredDepth);
    for (var previousDy = -1; previousDy <= 1; previousDy++) {
        for (var previousDx = -1; previousDx <= 1; previousDx++) {
            let p = clamp(previousPixel + vec2i(previousDx, previousDy), vec2i(0), maxPixel);
            let candidateDepth = previousLinearDepth(textureLoad(previousDepth, p, 0));
            let candidateError = abs(expectedDepth - candidateDepth);
            if (candidateError < depthError) {
                depthError = candidateError;
                closestStoredDepth = candidateDepth;
            }
        }
    }
    let tolerance = temporal.params.z * max(expectedDepth, closestStoredDepth) + 0.01;
    if (depthError > tolerance) {
        return current;
    }

    let history = sampleHistory(previousUv);
    var h = vec4f(toYCoCg(compress(history.rgb)), history.a);
    // Clip toward the box centre rather than clamping each channel: keeps the
    // history's hue where only its brightness is out of the box.
    let centre = 0.5 * (high + low);
    let extent = 0.5 * (high - low) + vec4f(1e-5);
    let offset = h - centre;
    let ratio = abs(offset.xyz / extent.xyz);
    let excess = max(ratio.x, max(ratio.y, ratio.z));
    if (excess > 1.0) {
        h = vec4f(centre.xyz + offset.xyz / excess, h.a);
    }
    h.a = clamp(h.a, low.a, high.a);

    let weight = temporal.params.x;
    let c = vec4f(toYCoCg(compress(max(current.rgb, vec3f(0.0)))), current.a);
    let blended = mix(h, c, weight);
    return vec4f(max(expand(max(fromYCoCg(blended.xyz), vec3f(0.0))), vec3f(0.0)), blended.a);
}
