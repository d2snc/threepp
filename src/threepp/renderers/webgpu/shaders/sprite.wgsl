// Sprites: world-space billboards into the HDR scene target (lit by nothing,
// fogged like three.js's sprite shader, with the camera's motion in the motion
// target), and screen-space sprites (HUD panels, TextSprite labels) into the
// tone-mapped output after the present pass. Prefixed with common.wgsl and
// frame.wgsl.

struct Sprite {
    // World sprites: xyz is the sprite origin in view space. Screen sprites: xy
    // is the anchored pixel position, y counted up from the bottom as the GL
    // backend and SpriteInteractor count it.
    center: vec4f,
    scaleRotation: vec4f,// xy: scale (world units, or pixels), z: rotation, w: 1 with sizeAttenuation
    pivot: vec4f,// xy: Sprite::center, zw: output size in pixels
    color: vec4f,// rgb: linear colour, a: opacity
    params: vec4f,// x: alphaTest, y: 1 with a map, z: 1 when fogged, w: 1 in screen space
    output: vec4f,// x: tone mapping code, y: 1 for sRGB output, z: 1 when tone mapped, w: exposure
    transform: array<vec4f, 2>,
};

@group(1) @binding(0) var spriteMap: texture_2d<f32>;
@group(1) @binding(1) var spriteSampler: sampler;
@group(2) @binding(0) var<uniform> sprite: Sprite;

struct SpriteOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) viewDepth: f32,
    @location(2) currentClip: vec4f,
    @location(3) previousClip: vec4f,
};

struct SpriteFragmentOut {
    @location(0) color: vec4f,
    @location(1) motion: vec2f,
};

@vertex
fn vsMain(@builtin(vertex_index) index: u32) -> SpriteOut {
    var corners = array<vec2f, 6>(vec2f(-0.5, -0.5), vec2f(0.5, -0.5), vec2f(0.5, 0.5),
                                  vec2f(-0.5, -0.5), vec2f(0.5, 0.5), vec2f(-0.5, 0.5));
    let corner = corners[index];
    let screen = sprite.params.w > 0.5;
    var scale = sprite.scaleRotation.xy;
    // three.js: without sizeAttenuation a perspective sprite keeps its size
    // on screen, which it does by growing with its view depth.
    if (!screen && sprite.scaleRotation.w < 0.5 && frame.cameraPosition.w < 0.5) {
        scale = scale * -sprite.center.z;
    }
    let aligned = (corner - (sprite.pivot.xy - vec2f(0.5))) * scale;
    let c = cos(sprite.scaleRotation.z);
    let s = sin(sprite.scaleRotation.z);
    let rotated = vec2f(c * aligned.x - s * aligned.y, s * aligned.x + c * aligned.y);

    var out: SpriteOut;
    if (screen) {
        let pixel = sprite.center.xy + rotated;
        out.position = vec4f(pixel / sprite.pivot.zw * 2.0 - vec2f(1.0), 0.0, 1.0);
        out.viewDepth = 0.0;
        out.currentClip = vec4f(0.0, 0.0, 0.0, 1.0);
        out.previousClip = vec4f(0.0, 0.0, 0.0, 1.0);
    } else {
        let mv = vec4f(sprite.center.xy + rotated, sprite.center.z, 1.0);
        out.position = frame.projection * mv;
        out.viewDepth = -mv.z;
        // A billboard turns with the camera; its motion is the camera's
        // around the point it covers.
        let world = frame.cameraMatrix * mv;
        out.currentClip = frame.motionViewProjection * world;
        out.previousClip = frame.previousViewProjection * world;
    }
    let uv = corner + vec2f(0.5);
    out.uv = vec2f(dot(sprite.transform[0].xyz, vec3f(uv, 1.0)), dot(sprite.transform[1].xyz, vec3f(uv, 1.0)));
    return out;
}

fn spriteColor(in: SpriteOut) -> vec4f {
    var texel = vec4f(1.0);
    if (sprite.params.y > 0.5) {
        texel = textureSample(spriteMap, spriteSampler, in.uv);
    }
    let color = sprite.color * texel;
    if (color.a < sprite.params.x) {
        discard;
    }
    return color;
}

@fragment
fn fsMain(in: SpriteOut) -> SpriteFragmentOut {
    var color = spriteColor(in);
    if (sprite.params.z > 0.5) {
        let mode = u32(frame.fogColor.w);
        var fogFactor = 0.0;
        if (mode == 1u) {
            fogFactor = smoothstep(frame.fogParams.x, frame.fogParams.y, in.viewDepth);
        } else if (mode == 2u) {
            let density = frame.fogParams.z;
            fogFactor = 1.0 - exp(-density * density * in.viewDepth * in.viewDepth);
        }
        color = vec4f(mix(color.rgb, frame.fogColor.rgb, fogFactor), color.a);
    }
    var out: SpriteFragmentOut;
    out.color = color;
    out.motion = motionVector(in.currentClip, in.previousClip);
    return out;
}

// Composited over the tone-mapped output: encode here, as the GL backend's
// sprite program does when it draws to the screen.
@fragment
fn fsScreen(in: SpriteOut) -> @location(0) vec4f {
    let color = spriteColor(in);
    var rgb = color.rgb;
    if (sprite.output.z > 0.5) {
        rgb = toneMap(rgb, u32(sprite.output.x), sprite.output.w);
    }
    if (sprite.output.y > 0.5) {
        rgb = linearToSrgb(rgb);
    }
    return vec4f(rgb, color.a);
}
