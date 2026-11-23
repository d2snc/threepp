// Rain streaks around the camera, generated in the vertex shader from the
// instance index alone: every drop has a hashed place and speed, falls with
// the wind through a slab that follows the camera and wraps around it, so the
// CPU does no per-drop work. Each drop is a camera-facing quad stretched along
// its screen-space motion over a short exposure (capped to a fraction of the
// screen), faded in near the lens, at the slab's sides and against the scene
// depth. Drawn after the transparent objects, premultiplied over the scene
// target, with a read-only depth test. Prefixed with common.wgsl and frame.wgsl.

struct Streaks {
    slabMin: vec4f,// xyz: slab corner, w: time (s)
    slabSize: vec4f,// xyz, w: seed
    velocity: vec4f,// xyz: wind x, -fall speed, wind z; w: speed spread
    colorA: vec4f,// rgb, a: opacity
    colorB: vec4f,// rgb, a: brightness
    params: vec4f,// x: half width (m), y: stretch (s), z: stretch cap (fraction of the screen height), w: near fade (m)
    params2: vec4f,// x: depth fade (m), y: slab edge fade (m)
};

@group(1) @binding(0) var sceneDepth: texture_depth_2d;
@group(1) @binding(1) var<uniform> streaks: Streaks;

struct StreakOut {
    @builtin(position) position: vec4f,
    @location(0) color: vec4f,// premultiplied by the drop's own fades
    @location(1) across: f32,// -1 .. 1 over the width
    @location(2) viewDepth: f32,
};

fn pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn unit(v: u32) -> f32 {
    return f32(v >> 8u) * (1.0 / 16777216.0);
}

@vertex
fn vsMain(@builtin(vertex_index) vertexIndex: u32, @builtin(instance_index) instanceIndex: u32) -> StreakOut {
    var out: StreakOut;
    let seed = u32(streaks.slabSize.w);
    let h0 = pcg(instanceIndex ^ (seed * 0x9E3779B9u));
    let h1 = pcg(h0);
    let h2 = pcg(h1);
    let h3 = pcg(h2);
    let h4 = pcg(h3);
    let speed = 1.0 + streaks.velocity.w * (2.0 * unit(h3) - 1.0);
    let velocity = vec3f(streaks.velocity.x, streaks.velocity.y * speed, streaks.velocity.z);
    let size = streaks.slabSize.xyz;
    // A fixed place in the world, moved by the drop's own velocity and
    // wrapped into the slab: drops do not swim when the camera moves.
    let start = vec3f(unit(h0), unit(h1), unit(h2)) * size;
    let moved = start + velocity * streaks.slabMin.w - streaks.slabMin.xyz;
    let wrapped = moved - floor(moved / size) * size;
    let head = streaks.slabMin.xyz + wrapped;
    let tail = head - velocity * streaks.params.y;

    // Fade toward the slab's sides and ends, where drops wrap around.
    let edge = min(wrapped, size - wrapped);
    let edgeFade = saturate(min(edge.x, min(edge.y, edge.z)) / max(streaks.params2.y, 1e-3));

    let headClip = frame.viewProjection * vec4f(head, 1.0);
    let tailClip = frame.viewProjection * vec4f(tail, 1.0);
    let near = 0.05;
    if (headClip.w < near || tailClip.w < near) {
        out.position = vec4f(2.0, 2.0, 2.0, 1.0);// outside the clip volume: culled
        return out;
    }
    let viewportSize = frame.viewport.xy;
    let headPixel = headClip.xy / headClip.w * 0.5 * viewportSize;
    var tailPixel = tailClip.xy / tailClip.w * 0.5 * viewportSize;
    var along = headPixel - tailPixel;
    var streakLength = sqrt(dot(along, along));
    let cap = streaks.params.z * viewportSize.y;
    if (streakLength > cap) {
        along = along * (cap / streakLength);
        tailPixel = headPixel - along;
        streakLength = cap;
    }
    let direction = select(vec2f(0.0, 1.0), along / max(streakLength, 1e-6), streakLength > 1e-3);
    let side = vec2f(-direction.y, direction.x);
    // Width in pixels at the drop's distance; under a pixel the quad keeps a
    // pixel and the drop thins out through its alpha instead.
    let pixelsPerMetre = frame.projection[1][1] * 0.5 * viewportSize.y / headClip.w;
    let width = streaks.params.x * pixelsPerMetre;
    let drawnWidth = max(width, 0.75);
    let coverage = saturate(width / drawnWidth);

    // Two triangles: corners 0..3 = tail-left, tail-right, head-right, head-left.
    var corners = array<u32, 6>(0u, 1u, 2u, 0u, 2u, 3u);
    let corner = corners[vertexIndex];
    let atHead = corner >= 2u;
    let across = select(-1.0, 1.0, corner == 1u || corner == 2u);
    let basePixel = select(tailPixel, headPixel, atHead);
    let clip = select(tailClip, headClip, atHead);
    let pixel = basePixel + side * (across * drawnWidth) + select(-direction, direction, atHead) * drawnWidth;
    let ndc = pixel / (0.5 * viewportSize);
    out.position = vec4f(ndc * clip.w, clip.z, clip.w);
    out.across = across;
    out.viewDepth = clip.w;

    let mixed = mix(streaks.colorA.rgb, streaks.colorB.rgb, unit(h4));
    let brightness = streaks.colorB.a * (0.45 + 0.55 * unit(pcg(h4)));
    let radiance = mixed * brightness * (averageSkyRadiance() + frame.directional[0].color.rgb *
                   select(0.0, 0.05, frame.ambient.w > 0.5));
    let alpha = streaks.colorA.a * coverage * edgeFade;
    out.color = vec4f(radiance * alpha, alpha);
    return out;
}

@fragment
fn fsMain(in: StreakOut) -> @location(0) vec4f {
    // Soft against the surfaces behind the drop and near the lens.
    let sceneLinear = linearDepth(textureLoad(sceneDepth, vec2i(in.position.xy), 0));
    let soft = saturate((sceneLinear - in.viewDepth) / max(streaks.params2.x, 1e-3));
    let nearFade = saturate(in.viewDepth / max(streaks.params.w, 1e-3));
    let profile = 1.0 - in.across * in.across;
    return in.color * (soft * nearFade * profile);
}
