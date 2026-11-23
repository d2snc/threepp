// Forward HDR shading of meshes: MeshStandardMaterial / MeshPhysicalMaterial
// with the three.js metallic-roughness BRDF, and MeshBasicMaterial unlit.
// Output is linear radiance into the RGBA16Float scene target, plus the
// screen motion of the surface into the RG16Float motion target for the
// temporal resolve; tone mapping and the sRGB encode happen in present.wgsl.
// The sun's cascaded shadow map is sampled here too, and vsShadow / fsShadow
// draw the casters into it. Prefixed with common.wgsl and frame.wgsl.
//
// Alpha carries coverage for the present pass: the target is cleared with
// alpha 0, opaque surfaces write 1 and blended ones accumulate, so present.wgsl
// can leave the clear colour untouched by tone mapping, as three.js does.

struct Object {
    model: mat4x4f,
    normalMatrix: mat4x4f,
    previousModel: mat4x4f,// the previous render()'s model matrix
    params: vec4f,// x: 1 when the object receives shadows
};

// The shadow pass's camera: one block per cascade, at a dynamic offset.
struct ShadowPass {
    viewProjection: mat4x4f,
    params: vec4f,
};
@group(0) @binding(7) var<uniform> shadowPass: ShadowPass;

// flags.y: which maps are bound; flags.z: shading switches; flags.w: bit i set
// when map i reads the second UV set.
const MAP_COLOR: u32 = 1u;
const MAP_NORMAL: u32 = 2u;
const MAP_ROUGHNESS: u32 = 4u;
const MAP_METALNESS: u32 = 8u;
const MAP_EMISSIVE: u32 = 16u;
const MAP_AO: u32 = 32u;

const USE_VERTEX_COLORS: u32 = 1u;
const USE_FOG: u32 = 2u;
const USE_TRANSPARENT: u32 = 4u;
const USE_FLAT: u32 = 8u;
const USE_TANGENTS: u32 = 16u;
const USE_LEGACY_LIGHTS: u32 = 32u;

const KIND_STANDARD: u32 = 0u;
const KIND_BASIC: u32 = 1u;
const KIND_PHYSICAL: u32 = 2u;

struct Material {
    color: vec4f,// rgb: linear colour, a: opacity
    emissive: vec4f,// rgb: emissive * emissiveIntensity
    pbr: vec4f,// x: roughness, y: metalness, z: alphaTest, w: aoMapIntensity
    extra: vec4f,// xy: normalScale, z: envMapIntensity, w: dielectric F0
    flags: vec4u,// x: kind, y: maps, z: switches, w: uv sets
    physical: vec4f,// x: ior, y: transmission, z: thickness, w: attenuation distance
    attenuation: vec4f,// rgb: Beer-Lambert colour, w: scatter distance
    scatter: vec4f,// rgb: single-scattering colour
    // Per map (colour, normal, roughness, metalness, emissive, ao): the two rows
    // of the texture's uv transform, three.js Texture.matrix.
    transforms: array<vec4f, 12>,
};

@group(1) @binding(0) var colorMap: texture_2d<f32>;
@group(1) @binding(1) var normalMap: texture_2d<f32>;
@group(1) @binding(2) var roughnessMap: texture_2d<f32>;
@group(1) @binding(3) var metalnessMap: texture_2d<f32>;
@group(1) @binding(4) var emissiveMap: texture_2d<f32>;
@group(1) @binding(5) var aoMap: texture_2d<f32>;
@group(1) @binding(6) var colorSampler: sampler;
@group(1) @binding(7) var normalSampler: sampler;
@group(1) @binding(8) var roughnessSampler: sampler;
@group(1) @binding(9) var metalnessSampler: sampler;
@group(1) @binding(10) var emissiveSampler: sampler;
@group(1) @binding(11) var aoSampler: sampler;

@group(2) @binding(0) var<uniform> object: Object;
@group(2) @binding(1) var<uniform> material: Material;

// The opaque frame copied just before transmissive physical materials draw.
// Keeping it separate from the render attachments is required by WebGPU and
// also gives refraction a stable source when several water triangles overlap.
@group(3) @binding(0) var opaqueColor: texture_2d<f32>;
@group(3) @binding(1) var opaqueDepth: texture_depth_2d;
@group(3) @binding(2) var opaqueSampler: sampler;

struct VertexIn {
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) uv2: vec2f,
    @location(4) color: vec4f,
    @location(5) tangent: vec4f,
    @location(6) instance0: vec4f,
    @location(7) instance1: vec4f,
    @location(8) instance2: vec4f,
    @location(9) instance3: vec4f,
    @location(10) instanceColor: vec3f,
    // The instance matrix of the previous render(), interleaved with the
    // current one in the same instance buffer.
    @location(11) previousInstance0: vec4f,
    @location(12) previousInstance1: vec4f,
    @location(13) previousInstance2: vec4f,
    @location(14) previousInstance3: vec4f,
};

struct VertexOut {
    @builtin(position) position: vec4f,
    @location(0) worldPosition: vec3f,
    @location(1) normal: vec3f,
    @location(2) uv: vec2f,
    @location(3) uv2: vec2f,
    @location(4) color: vec4f,
    @location(5) tangent: vec4f,
    @location(6) viewDepth: f32,
    @location(7) currentClip: vec4f,
    @location(8) previousClip: vec4f,
};

struct FragmentOut {
    @location(0) color: vec4f,
    @location(1) motion: vec2f,
};

@vertex
fn vsMain(v: VertexIn) -> VertexOut {
    // Missing attributes and the non-instanced case read a constant through a
    // zero-stride buffer: identity instance matrices, white colours, zero normal.
    let instanceMatrix = mat4x4f(v.instance0, v.instance1, v.instance2, v.instance3);
    let world = object.model * instanceMatrix * vec4f(v.position, 1.0);
    let previousInstance = mat4x4f(v.previousInstance0, v.previousInstance1, v.previousInstance2,
                                   v.previousInstance3);
    let previousWorld = object.previousModel * previousInstance * vec4f(v.position, 1.0);

    // three.js instancing: divide by the squared column lengths so a
    // non-uniformly scaled instance still gets a perpendicular normal.
    let im = mat3x3f(instanceMatrix[0].xyz, instanceMatrix[1].xyz, instanceMatrix[2].xyz);
    let lengths = vec3f(dot(im[0], im[0]), dot(im[1], im[1]), dot(im[2], im[2]));
    let objectNormal = im * (v.normal / max(lengths, vec3f(1e-12)));
    let normalMatrix = mat3x3f(object.normalMatrix[0].xyz, object.normalMatrix[1].xyz,
                               object.normalMatrix[2].xyz);
    let model3 = mat3x3f(object.model[0].xyz, object.model[1].xyz, object.model[2].xyz);

    var out: VertexOut;
    out.position = frame.viewProjection * world;
    out.worldPosition = world.xyz;
    out.normal = normalMatrix * objectNormal;
    out.uv = v.uv;
    out.uv2 = v.uv2;
    let vertexColor = select(vec4f(1.0), v.color, (material.flags.z & USE_VERTEX_COLORS) != 0u);
    out.color = vertexColor * vec4f(v.instanceColor, 1.0);
    out.tangent = vec4f(model3 * (im * v.tangent.xyz), v.tangent.w);
    out.viewDepth = -(frame.view * world).z;
    out.currentClip = frame.motionViewProjection * world;
    out.previousClip = frame.previousViewProjection * previousWorld;
    return out;
}

fn mapUv(index: u32, uv: vec2f, uv2: vec2f) -> vec2f {
    let source = select(uv, uv2, ((material.flags.w >> index) & 1u) != 0u);
    let r0 = material.transforms[index * 2u];
    let r1 = material.transforms[index * 2u + 1u];
    return vec2f(dot(r0.xyz, vec3f(source, 1.0)), dot(r1.xyz, vec3f(source, 1.0)));
}

fn hasMap(bit: u32) -> bool {
    return (material.flags.y & bit) != 0u;
}

// Visibility of the sun from one cascade: the receiver moved along its normal
// by about a texel (less acne on slopes facing away from the light), then a
// 3 x 3 grid of comparison taps, each of them bilinear (PCF).
fn cascadeShadow(cascade: u32, worldPosition: vec3f, normal: vec3f) -> f32 {
    let texel = frame.shadowTexels[cascade];
    let offset = select(1.5 * texel, frame.shadowExtra.z, frame.shadowExtra.z > 0.0);
    let p = frame.shadowMatrices[cascade] * vec4f(worldPosition + normal * offset, 1.0);
    let depth = p.z + frame.shadowBiases[cascade];
    if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 || depth >= 1.0) {
        return 1.0;
    }
    let tapStep = frame.shadow.z * frame.shadow.w;
    var lit = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let uv = p.xy + vec2f(f32(x), f32(y)) * tapStep;
            lit += textureSampleCompareLevel(shadowMap, shadowSampler, uv, i32(cascade), depth);
        }
    }
    return lit / 9.0;
}

// The cascade covering this view depth, blended into the next one over the
// last part of its range, and faded out toward the end of the last one so the
// shadow distance shows no edge.
fn sunShadow(worldPosition: vec3f, normal: vec3f, viewDepth: f32) -> f32 {
    let count = u32(frame.shadow.y);
    var cascade = count;
    for (var c = 0u; c < count; c++) {
        if (viewDepth < frame.shadowSplits[c]) {
            cascade = c;
            break;
        }
    }
    if (cascade >= count) {
        return 1.0;
    }
    var visibility = cascadeShadow(cascade, worldPosition, normal);
    let start = select(0.0, frame.shadowSplits[max(cascade, 1u) - 1u], cascade > 0u);
    let end = frame.shadowSplits[cascade];
    let range = max((end - start) * frame.shadowExtra.x, 1e-4);
    let f = saturate((viewDepth - (end - range)) / range);
    if (f > 0.0) {
        var next = 1.0;
        if (cascade + 1u < count) {
            next = cascadeShadow(cascade + 1u, worldPosition, normal);
        }
        visibility = mix(visibility, next, f);
    }
    return mix(1.0, visibility, frame.shadowExtra.y);
}

@fragment
fn fsMain(in: VertexOut, @builtin(front_facing) frontFacing: bool) -> FragmentOut {
    let kind = material.flags.x;
    let switches = material.flags.z;

    // Every texture fetch and derivative happens here, before anything can
    // discard, and only behind uniform-buffer conditions, which keeps WGSL's
    // uniformity analysis satisfied.
    let colorUv = mapUv(0u, in.uv, in.uv2);
    let normalUv = mapUv(1u, in.uv, in.uv2);
    var colorTexel = vec4f(1.0);
    if (hasMap(MAP_COLOR)) {
        colorTexel = textureSample(colorMap, colorSampler, colorUv);
    }
    var normalTexel = vec3f(0.5, 0.5, 1.0);
    if (hasMap(MAP_NORMAL)) {
        normalTexel = textureSample(normalMap, normalSampler, normalUv).xyz;
    }
    var roughnessTexel = 1.0;
    if (hasMap(MAP_ROUGHNESS)) {
        roughnessTexel = textureSample(roughnessMap, roughnessSampler, mapUv(2u, in.uv, in.uv2)).g;
    }
    var metalnessTexel = 1.0;
    if (hasMap(MAP_METALNESS)) {
        metalnessTexel = textureSample(metalnessMap, metalnessSampler, mapUv(3u, in.uv, in.uv2)).b;
    }
    var emissiveTexel = vec3f(1.0);
    if (hasMap(MAP_EMISSIVE)) {
        emissiveTexel = textureSample(emissiveMap, emissiveSampler, mapUv(4u, in.uv, in.uv2)).rgb;
    }
    var aoTexel = 1.0;
    if (hasMap(MAP_AO)) {
        aoTexel = textureSample(aoMap, aoSampler, mapUv(5u, in.uv, in.uv2)).r;
    }
    // GL's dFdy runs up the window and WebGPU's dpdy down the framebuffer, so
    // the y derivatives are negated to keep three.js's tangent-frame algebra.
    let q0 = dpdx(in.worldPosition);
    let q1 = -dpdy(in.worldPosition);
    let st0 = dpdx(normalUv);
    let st1 = -dpdy(normalUv);
    let normalDx = dpdx(in.normal);
    let normalDy = dpdy(in.normal);

    var diffuseColor = vec4f(material.color.rgb, material.color.a) * colorTexel * in.color;
    if (diffuseColor.a < material.pbr.z) {
        discard;
    }
    let transparent = (switches & USE_TRANSPARENT) != 0u;
    let alpha = select(1.0, diffuseColor.a, transparent);

    var outgoing: vec3f;
    if (kind == KIND_BASIC) {
        let ao = (aoTexel - 1.0) * material.pbr.w + 1.0;
        outgoing = diffuseColor.rgb * ao;
    } else {
        // An orthographic camera looks along its own axis everywhere; that axis
        // in world space is the third row of the view matrix.
        let viewDir = select(normalize(frame.cameraPosition.xyz - in.worldPosition),
                             normalize(vec3f(frame.view[0].z, frame.view[1].z, frame.view[2].z)),
                             frame.cameraPosition.w > 0.5);
        // Geometry normal: the interpolated vertex normal, or the face normal
        // when the mesh has none (or asks for flat shading).
        let faceDirection = select(-1.0, 1.0, frontFacing);
        var faceNormal = normalize(cross(q0, q1));
        if (dot(faceNormal, viewDir) < 0.0) {
            faceNormal = -faceNormal;
        }
        let vertexNormalLength = length(in.normal);
        var geometryNormal = faceNormal;
        if (vertexNormalLength > 1e-6 && (switches & USE_FLAT) == 0u) {
            geometryNormal = (in.normal / vertexNormalLength) * faceDirection;
        }
        var n = geometryNormal;
        if (hasMap(MAP_NORMAL)) {
            var mapN = normalTexel * 2.0 - vec3f(1.0);
            mapN = vec3f(mapN.xy * material.extra.xy, mapN.z);
            var tbn: mat3x3f;
            if ((switches & USE_TANGENTS) != 0u && length(in.tangent.xyz) > 1e-6) {
                let t = normalize(in.tangent.xyz);
                let b = normalize(cross(geometryNormal * faceDirection, t) * in.tangent.w);
                tbn = mat3x3f(t * faceDirection, b * faceDirection, geometryNormal);
            } else {
                // three.js getTangentFrame(): derivative-based, no tangents needed.
                let q1perp = cross(q1, geometryNormal);
                let q0perp = cross(geometryNormal, q0);
                let t = q1perp * st0.x + q0perp * st1.x;
                let b = q1perp * st0.y + q0perp * st1.y;
                let det = max(dot(t, t), dot(b, b));
                let scale = select(inverseSqrt(det), 0.0, det == 0.0);
                tbn = mat3x3f(t * scale, b * scale, geometryNormal);
            }
            n = normalize(tbn * mapN);
        }

        let roughnessFactor = material.pbr.x * roughnessTexel;
        let metalnessFactor = material.pbr.y * metalnessTexel;
        let dxy = max(abs(normalDx), abs(normalDy));
        let geometryRoughness = max(max(dxy.x, dxy.y), dxy.z);
        let roughness = min(max(roughnessFactor, 0.0525) + geometryRoughness, 1.0);
        let albedo = diffuseColor.rgb * (1.0 - metalnessFactor);
        let f0 = mix(vec3f(material.extra.w), diffuseColor.rgb, metalnessFactor);
        let f90 = 1.0;
        let alphaR = roughness * roughness;
        let dotNV = saturate(dot(n, viewDir));
        let legacy = select(1.0, PI, (switches & USE_LEGACY_LIGHTS) != 0u);

        var directDiffuse = vec3f(0.0);
        var directSpecular = vec3f(0.0);
        let lightCount = u32(frame.ambient.w);
        let shadowedLight = u32(frame.shadow.x);
        for (var i = 0u; i < lightCount; i++) {
            let l = frame.directional[i].direction.xyz;
            let dotNL = saturate(dot(n, l));
            var visibility = 1.0;
            if (i + 1u == shadowedLight && object.params.x > 0.5 && dotNL > 0.0) {
                visibility = sunShadow(in.worldPosition, geometryNormal, in.viewDepth);
            }
            let irradiance = dotNL * frame.directional[i].color.rgb * legacy * visibility;
            let h = normalize(l + viewDir);
            let dotNH = saturate(dot(n, h));
            let dotVH = saturate(dot(l, h));
            let fresnel = f0 * (1.0 - pow(1.0 - dotVH, 5.0)) + f90 * pow(1.0 - dotVH, 5.0);
            let specular = fresnel * (vGgxSmithCorrelated(alphaR, dotNL, dotNV) * dGgx(alphaR, dotNH));
            directSpecular += irradiance * specular;
            directDiffuse += irradiance * albedo * RECIPROCAL_PI;
        }

        // Ambient and hemisphere lights: irradiance in three.js's sense.
        var irradiance = frame.ambient.rgb * legacy;
        if (frame.hemiSky.w > 0.5) {
            let weight = 0.5 * dot(n, frame.hemiDirection.xyz) + 0.5;
            irradiance += mix(frame.hemiGround.rgb, frame.hemiSky.rgb, weight) * legacy;
        }
        var indirectDiffuse = irradiance * albedo * RECIPROCAL_PI;
        var indirectSpecular = vec3f(0.0);
        if (frame.env.x > 0.5) {
            let intensity = frame.env.z * material.extra.z;
            let iblIrradiance = shIrradiance(envDirection(n)) * intensity;
            var reflected = reflect(-viewDir, n);
            reflected = normalize(mix(reflected, n, roughness * roughness));
            let lod = roughness * frame.env.y;
            let radiance = textureSampleLevel(envRadiance, envSampler, equirectUv(envDirection(reflected)), lod).rgb
                           * intensity;
            // computeMultiscattering() with the split-sum table from brdf_lut.wgsl.
            let lutUv = vec2f(dotNV, roughness) * (63.0 / 64.0) + vec2f(0.5 / 64.0);
            let fab = textureSampleLevel(brdfLut, envSampler, lutUv, 0.0).rg;
            let fssEss = f0 * fab.x + vec3f(f90 * fab.y);
            let ess = fab.x + fab.y;
            let ems = 1.0 - ess;
            let favg = f0 + (vec3f(1.0) - f0) * 0.047619;
            let fms = fssEss * favg / (vec3f(1.0) - ems * favg);
            let single = fssEss;
            let multi = fms * ems;
            let total = single + multi;
            let cosineWeighted = iblIrradiance * RECIPROCAL_PI;
            indirectSpecular += radiance * single + multi * cosineWeighted;
            indirectDiffuse += albedo * (1.0 - max(max(total.r, total.g), total.b)) * cosineWeighted;
        }
        if (hasMap(MAP_AO)) {
            let ao = (aoTexel - 1.0) * material.pbr.w + 1.0;
            indirectDiffuse *= ao;
            if (frame.env.x > 0.5) {
                let dotNVg = saturate(dot(geometryNormal, viewDir));
                indirectSpecular *= saturate(pow(dotNVg + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao);
            }
        }
        let emissive = material.emissive.rgb * emissiveTexel;
        outgoing = directDiffuse + indirectDiffuse + directSpecular + indirectSpecular + emissive;
    }

    if ((switches & USE_FOG) != 0u) {
        let mode = u32(frame.fogColor.w);
        var fogFactor = 0.0;
        if (mode == 1u) {
            fogFactor = smoothstep(frame.fogParams.x, frame.fogParams.y, in.viewDepth);
        } else if (mode == 2u) {
            let density = frame.fogParams.z;
            fogFactor = 1.0 - exp(-density * density * in.viewDepth * in.viewDepth);
        }
        outgoing = mix(outgoing, frame.fogColor.rgb, fogFactor);
    }
    var out: FragmentOut;
    out.color = vec4f(outgoing, alpha);
    out.motion = motionVector(in.currentClip, in.previousClip);
    return out;
}

// Screen-space volume transmission for MeshPhysicalMaterial. The opaque
// colour/depth are copied before this pass, so the surface can refract the
// harbour/terrain underneath it while its reflection still comes from the
// same prefiltered environment used by the standard BRDF.
@fragment
fn fsWater(in: VertexOut, @builtin(front_facing) frontFacing: bool) -> FragmentOut {
    let switches = material.flags.z;
    let colorUv = mapUv(0u, in.uv, in.uv2);
    let normalUv = mapUv(1u, in.uv, in.uv2);
    var colorTexel = vec4f(1.0);
    if (hasMap(MAP_COLOR)) {
        colorTexel = textureSample(colorMap, colorSampler, colorUv);
    }
    var normalTexel = vec3f(0.5, 0.5, 1.0);
    if (hasMap(MAP_NORMAL)) {
        normalTexel = textureSample(normalMap, normalSampler, normalUv).xyz;
    }
    var roughnessTexel = 1.0;
    if (hasMap(MAP_ROUGHNESS)) {
        roughnessTexel = textureSample(roughnessMap, roughnessSampler, mapUv(2u, in.uv, in.uv2)).g;
    }

    let diffuseColor = vec4f(material.color.rgb, material.color.a) * colorTexel * in.color;
    if (diffuseColor.a < material.pbr.z) {
        discard;
    }
    let viewDir = select(normalize(frame.cameraPosition.xyz - in.worldPosition),
                         normalize(vec3f(frame.view[0].z, frame.view[1].z, frame.view[2].z)),
                         frame.cameraPosition.w > 0.5);
    let q0 = dpdx(in.worldPosition);
    let q1 = -dpdy(in.worldPosition);
    let faceDirection = select(-1.0, 1.0, frontFacing);
    var faceNormal = normalize(cross(q0, q1));
    if (dot(faceNormal, viewDir) < 0.0) {
        faceNormal = -faceNormal;
    }
    let vertexNormalLength = length(in.normal);
    var geometryNormal = faceNormal;
    if (vertexNormalLength > 1e-6 && (switches & USE_FLAT) == 0u) {
        geometryNormal = normalize(in.normal) * faceDirection;
    }
    var n = geometryNormal;
    if (hasMap(MAP_NORMAL)) {
        let st0 = dpdx(normalUv);
        let st1 = -dpdy(normalUv);
        var mapN = normalTexel * 2.0 - vec3f(1.0);
        mapN = vec3f(mapN.xy * material.extra.xy, mapN.z);
        let q1perp = cross(q1, geometryNormal);
        let q0perp = cross(geometryNormal, q0);
        let t = q1perp * st0.x + q0perp * st1.x;
        let b = q1perp * st0.y + q0perp * st1.y;
        let determinant = max(dot(t, t), dot(b, b));
        let scale = select(inverseSqrt(determinant), 0.0, determinant == 0.0);
        n = normalize(mat3x3f(t * scale, b * scale, geometryNormal) * mapN);
    }

    let ior = max(material.physical.x, 1.0);
    let transmission = saturate(material.physical.y);
    let thickness = max(material.physical.z, 0.0);
    let dotNV = saturate(dot(n, viewDir));
    let incident = -viewDir;
    var refracted = refract(incident, n, 1.0 / ior);
    if (dot(refracted, refracted) < 1e-8) {
        refracted = incident;
    }

    let baseUv = clamp(in.position.xy * frame.viewport.zw, vec2f(0.001), vec2f(0.999));
    let proxyDistance = max(thickness, 0.05) / max(dotNV, 0.20);
    let exitWorld = in.worldPosition + refracted * proxyDistance;
    let exitClip = frame.viewProjection * vec4f(exitWorld, 1.0);
    let exitNdc = exitClip.xy / max(abs(exitClip.w), 1e-6);
    var refractedUv = clamp(vec2f(exitNdc.x * 0.5 + 0.5, 0.5 - exitNdc.y * 0.5),
                            vec2f(0.001), vec2f(0.999));
    var refractedPixel = vec2i(refractedUv * frame.viewport.xy);
    var backgroundDepth = textureLoad(opaqueDepth, refractedPixel, 0);
    // Never pull a foreground vessel into the water. Falling back to the
    // undistorted pixel keeps silhouettes stable along the shoreline/hull.
    if (backgroundDepth <= in.position.z + 1e-5) {
        refractedUv = baseUv;
        refractedPixel = vec2i(refractedUv * frame.viewport.xy);
        backgroundDepth = textureLoad(opaqueDepth, refractedPixel, 0);
    }
    let background = textureSampleLevel(opaqueColor, opaqueSampler, refractedUv, 0.0).rgb;

    var pathLength = proxyDistance;
    if (backgroundDepth < 0.999999 && backgroundDepth > in.position.z) {
        let ndc = vec4f(refractedUv.x * 2.0 - 1.0, 1.0 - refractedUv.y * 2.0,
                        backgroundDepth, 1.0);
        let worldH = frame.inverseViewProjection * ndc;
        let backgroundWorld = worldH.xyz / max(abs(worldH.w), 1e-6);
        // Shallow water uses the real seabed distance; deep water is capped
        // by the material's proxy thickness, as Ocean's material specifies.
        pathLength = min(length(backgroundWorld - in.worldPosition), proxyDistance);
    }
    var attenuation = vec3f(1.0);
    if (material.physical.w > 0.0) {
        attenuation = pow(max(material.attenuation.rgb, vec3f(1e-4)),
                          vec3f(pathLength / material.physical.w));
    }
    var transmitted = background * attenuation;
    if (material.attenuation.w > 0.0) {
        let scattered = 1.0 - exp(-pathLength / material.attenuation.w);
        let skyIrradiance = shIrradiance(envDirection(n)) * frame.env.z * RECIPROCAL_PI;
        transmitted += skyIrradiance * material.scatter.rgb * scattered;
    }

    let roughness = clamp(material.pbr.x * roughnessTexel, 0.0525, 1.0);
    let r0 = (ior - 1.0) / (ior + 1.0);
    let f0 = r0 * r0;
    let fresnel = f0 + (1.0 - f0) * pow(1.0 - dotNV, 5.0);
    var reflection = vec3f(0.0);
    if (frame.env.x > 0.5) {
        var reflected = reflect(-viewDir, n);
        reflected = normalize(mix(reflected, n, roughness * roughness));
        reflection = textureSampleLevel(envRadiance, envSampler, equirectUv(envDirection(reflected)),
                                        roughness * frame.env.y).rgb * frame.env.z * material.extra.z;
    }
    // Add the directional-light highlight at the surface. Environment
    // reflection provides the broad lobe; this preserves a crisp sun glint.
    for (var i = 0u; i < u32(frame.ambient.w); i++) {
        let l = frame.directional[i].direction.xyz;
        let h = normalize(l + viewDir);
        let dotNL = saturate(dot(n, l));
        let alpha = roughness * roughness;
        let specular = (f0 + (1.0 - f0) * pow(1.0 - saturate(dot(l, h)), 5.0)) *
                       vGgxSmithCorrelated(alpha, dotNL, dotNV) * dGgx(alpha, saturate(dot(n, h)));
        reflection += frame.directional[i].color.rgb * dotNL * specular;
    }

    let body = mix(diffuseColor.rgb, transmitted, transmission);
    var outgoing = mix(body, reflection, fresnel);
    if ((switches & USE_FOG) != 0u) {
        let mode = u32(frame.fogColor.w);
        var fogFactor = 0.0;
        if (mode == 1u) {
            fogFactor = smoothstep(frame.fogParams.x, frame.fogParams.y, in.viewDepth);
        } else if (mode == 2u) {
            let density = frame.fogParams.z;
            fogFactor = 1.0 - exp(-density * density * in.viewDepth * in.viewDepth);
        }
        outgoing = mix(outgoing, frame.fogColor.rgb, fogFactor);
    }
    var out: FragmentOut;
    out.color = vec4f(outgoing, 1.0);
    out.motion = motionVector(in.currentClip, in.previousClip);
    return out;
}

// Shadow casters: depth only, through the cascade's camera. vsShadow reads the
// same vertex buffers as vsMain; fsShadow is used only by materials with an
// alphaTest, whose cut-outs have to cut the shadow too.
struct ShadowOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn vsShadow(v: VertexIn) -> ShadowOut {
    let instanceMatrix = mat4x4f(v.instance0, v.instance1, v.instance2, v.instance3);
    let world = object.model * instanceMatrix * vec4f(v.position, 1.0);
    var out: ShadowOut;
    out.position = shadowPass.viewProjection * world;
    out.uv = mapUv(0u, v.uv, v.uv2);
    return out;
}

@fragment
fn fsShadow(in: ShadowOut) {
    var alpha = material.color.a;
    if (hasMap(MAP_COLOR)) {
        alpha *= textureSample(colorMap, colorSampler, in.uv).a;
    }
    if (alpha < material.pbr.z) {
        discard;
    }
}
