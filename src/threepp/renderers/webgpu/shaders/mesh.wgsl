// Forward HDR shading of meshes: MeshStandardMaterial / MeshPhysicalMaterial
// with the three.js metallic-roughness BRDF, and MeshBasicMaterial unlit.
// Output is linear radiance into the RGBA16Float scene target; tone mapping and
// the sRGB encode happen in present.wgsl. Prefixed with common.wgsl and frame.wgsl.
//
// Alpha carries coverage for the present pass: the target is cleared with
// alpha 0, opaque surfaces write 1 and blended ones accumulate, so present.wgsl
// can leave the clear colour untouched by tone mapping, as three.js does.

struct Object {
    model: mat4x4f,
    normalMatrix: mat4x4f,
};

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

struct Material {
    color: vec4f,// rgb: linear colour, a: opacity
    emissive: vec4f,// rgb: emissive * emissiveIntensity
    pbr: vec4f,// x: roughness, y: metalness, z: alphaTest, w: aoMapIntensity
    extra: vec4f,// xy: normalScale, z: envMapIntensity, w: dielectric F0
    flags: vec4u,// x: kind, y: maps, z: switches, w: uv sets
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
};

@vertex
fn vsMain(v: VertexIn) -> VertexOut {
    // Missing attributes and the non-instanced case read a constant through a
    // zero-stride buffer: identity instance matrix, white colours, zero normal.
    let instanceMatrix = mat4x4f(v.instance0, v.instance1, v.instance2, v.instance3);
    let world = object.model * instanceMatrix * vec4f(v.position, 1.0);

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

fn shIrradiance(n: vec3f) -> vec3f {
    // Irradiance from the order-2 SH projection of the environment radiance
    // (Ramamoorthi & Hanrahan), in the basis env_sh.wgsl projects onto.
    let x = n.x;
    let y = n.y;
    let z = n.z;
    var e = envSh[0].rgb * (PI * 0.282095);
    let a1 = 2.0 * PI / 3.0 * 0.488603;
    e += envSh[1].rgb * (a1 * y) + envSh[2].rgb * (a1 * z) + envSh[3].rgb * (a1 * x);
    let a2 = PI / 4.0;
    e += envSh[4].rgb * (a2 * 1.092548 * x * y);
    e += envSh[5].rgb * (a2 * 1.092548 * y * z);
    e += envSh[6].rgb * (a2 * 0.315392 * (3.0 * z * z - 1.0));
    e += envSh[7].rgb * (a2 * 1.092548 * x * z);
    e += envSh[8].rgb * (a2 * 0.546274 * (x * x - y * y));
    return max(e, vec3f(0.0));
}

fn envDirection(dir: vec3f) -> vec3f {
    return (frame.envRotation * vec4f(dir, 0.0)).xyz;
}

@fragment
fn fsMain(in: VertexOut, @builtin(front_facing) frontFacing: bool) -> @location(0) vec4f {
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
        for (var i = 0u; i < lightCount; i++) {
            let l = frame.directional[i].direction.xyz;
            let dotNL = saturate(dot(n, l));
            let irradiance = dotNL * frame.directional[i].color.rgb * legacy;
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
    return vec4f(outgoing, alpha);
}
