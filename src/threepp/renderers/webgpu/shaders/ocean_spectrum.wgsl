// WebGPU ocean spectrum. The first entry point builds Tessendorf h0 from the
// same persistent Gaussian noise and Phillips/JONSWAP spectrum as the Vulkan
// backend. The second evolves it and packs height plus horizontal displacement
// for the two in-place Stockham transforms in ocean_ifft.wgsl.

const PI: f32 = 3.14159265358979323846;

struct Params {
    counts: vec4u, // x: N, y: short-wave switch
    sea: vec4f,    // tile, wind theta, wind speed, short-wave cutoff
    band: vec4f,   // k min, k max (0=open), fetch, swell scale
    swell: vec4f,  // period, theta, spread, elapsed seconds
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> noise: array<vec2f>;
@group(0) @binding(2) var<storage, read_write> h0: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> heightField: array<vec2f>;
@group(0) @binding(4) var<storage, read_write> displacementField: array<vec2f>;

fn complexMul(a: vec2f, b: vec2f) -> vec2f {
    return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn smoothCurve(e0: f32, e1: f32, value: f32) -> f32 {
    let t = clamp((value - e0) / max(e1 - e0, 1e-9), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn hyperbolicWeight(cosTheta: f32, wOverWp: f32) -> f32 {
    var beta: f32;
    if (wOverWp < 0.56) {
        beta = 1.24;
    } else if (wOverWp < 0.95) {
        beta = 2.61 * pow(wOverWp, 1.3);
    } else if (wOverWp < 1.6) {
        beta = 2.28 * pow(wOverWp, -1.3);
    } else {
        beta = pow(10.0, -0.4 + 0.8393 * exp(-0.567 * log(wOverWp * wOverWp)));
    }
    let theta = acos(clamp(cosTheta, -1.0, 1.0));
    let e = exp(beta * theta);
    let ch = 0.5 * (e + 1.0 / e);
    let ep = exp(beta * PI);
    let th = (ep - 1.0 / ep) / (ep + 1.0 / ep);
    return PI * 0.5 * beta / (ch * ch * th);
}

fn windGrowth(k: f32, kp: f32, wind: f32) -> f32 {
    let onset = clamp(0.36 * sqrt(sqrt(9.81 * k)), 1.0, 3.4);
    let grown = smoothCurve(onset, 4.5, wind);
    let air = 0.25 * smoothCurve(0.4, 0.8, wind) * (1.0 - smoothCurve(1.0, 2.5, wind));
    let peak = 1.0 - smoothCurve(log(1.5), log(3.0), log(k / kp));
    return max(grown, air * peak);
}

fn shortCurvature(k: f32, kp: f32) -> f32 {
    let wind = params.sea.z;
    let km = 370.0;
    let cm = 0.23;
    let omegaC = wind * sqrt(kp / 9.81);
    let z0 = 3.7e-5 * wind * wind / 9.81 * pow(omegaC, 0.9);
    let us = 0.4 * wind / log(10.0 / z0);
    let lr = log(us / cm);
    let am = max(0.01 * (1.0 + select(3.0 * lr, lr, us <= cm)), 0.0);
    let kr = k / km;
    let c = sqrt(9.81 / k * (1.0 + kr * kr));
    let pr = kp / k;
    return 0.5 * am * (cm / c) * exp(-1.25 * pr * pr) * exp(-0.25 * (kr - 1.0) * (kr - 1.0));
}

fn swellShape(k: vec2f) -> f32 {
    let kl = length(k);
    let w = sqrt(9.81 * kl);
    let x = params.swell.x * w / (2.0 * PI);
    let sigma = select(0.09, 0.07, x <= 1.0);
    let d = (x - 1.0) / sigma;
    let gammaPeak = pow(6.0, exp(-0.5 * d * d));
    let x2 = x * x;
    let sf = exp(-1.25 / (x2 * x2)) * gammaPeak / (x2 * x2 * x);
    let direction = vec2f(cos(params.swell.y), sin(params.swell.y));
    let c = clamp(-dot(k, direction) / kl, -1.0, 1.0);
    let halfCos = max(sqrt(0.5 * (1.0 + c)), 1e-6);
    return sf * pow(halfCos, 2.0 * params.swell.z) / (w * kl);
}

fn spectrum(k: vec2f) -> f32 {
    let k2 = dot(k, k);
    let kn = sqrt(k2);
    if (kn < 1e-4) { return 0.0; }
    let wind = params.sea.z;
    var lengthScale = wind * wind / 9.81 * 1.1624764;
    var level = 0.01;
    var gamma = 1.0;
    if (params.band.z > 0.0) {
        let fullFetch = 1609.0 * wind * wind;
        let ratio = clamp(params.band.z / fullFetch, 0.005, 1.0);
        lengthScale *= pow(ratio, 2.0 / 3.0);
        level *= pow(ratio, -0.22);
        gamma = 1.0 + 2.3 * sqrt(1.0 - ratio);
    }
    let windDirection = vec2f(cos(params.sea.y), sin(params.sea.y));
    let wp = sqrt(9.81 * 0.894 / lengthScale);
    let weight = hyperbolicWeight(-dot(k / kn, windDirection), sqrt(9.81 * kn) / wp);
    let taper = exp(-k2 * params.sea.w * params.sea.w);
    var p = level * exp(-1.0 / (k2 * lengthScale * lengthScale)) * weight * taper / (k2 * k2);
    if (gamma > 1.0) {
        let w = sqrt(9.81 * kn);
        let sigma = select(0.09, 0.07, w <= wp);
        let d = (w - wp) / (sigma * wp);
        p *= pow(gamma, exp(-0.5 * d * d));
    }
    p *= 2.5446900 * windGrowth(kn, 0.894 / lengthScale, wind);
    if (params.counts.y != 0u && wind > 0.0) {
        let kp = 0.894 / lengthScale;
        let fade = smoothCurve(log(2.0 * kp), log(16.0 * kp), log(kn));
        p += 2.0 * PI * shortCurvature(kn, kp) * fade * weight * taper / (k2 * k2);
    }
    if (params.band.w > 0.0) {
        p += params.band.w * swellShape(k) * taper;
    }
    return p;
}

@compute @workgroup_size(8, 8)
fn buildH0(@builtin(global_invocation_id) gid: vec3u) {
    let n = params.counts.x;
    if (gid.x >= n || gid.y >= n) { return; }
    let index = gid.y * n + gid.x;
    let dk = 2.0 * PI / params.sea.x;
    let k = (vec2f(gid.xy) - vec2f(f32(n) * 0.5)) * dk;
    let kl = length(k);
    if (kl < params.band.x || (params.band.y > 0.0 && kl > params.band.y)) {
        h0[index] = vec4f(0.0);
        return;
    }
    let negative = ((n - gid.y) & (n - 1u)) * n + ((n - gid.x) & (n - 1u));
    let positiveH0 = noise[index] * sqrt(0.5 * spectrum(k));
    let negativeH0 = noise[negative] * sqrt(0.5 * spectrum(-k));
    h0[index] = vec4f(positiveH0, negativeH0.x, -negativeH0.y);
}

@compute @workgroup_size(8, 8)
fn evolve(@builtin(global_invocation_id) gid: vec3u) {
    let n = params.counts.x;
    if (gid.x >= n || gid.y >= n) { return; }
    let index = gid.y * n + gid.x;
    let dk = 2.0 * PI / params.sea.x;
    let k = (vec2f(gid.xy) - vec2f(f32(n) * 0.5)) * dk;
    let theta = params.swell.w * sqrt(length(k) * 9.81);
    let phase = vec2f(cos(theta), sin(theta));
    let initial = h0[index];
    let h = complexMul(initial.xy, phase) + complexMul(initial.zw, vec2f(phase.x, -phase.y));
    let ih = vec2f(-h.y, h.x);
    heightField[index] = h;
    displacementField[index] = complexMul(k, ih) / (length(k) + 1e-3);
}
