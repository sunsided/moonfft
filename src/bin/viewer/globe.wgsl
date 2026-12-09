// Ray-traced orthographic Moon. One full-screen triangle; every fragment intersects the unit
// sphere, looks up height and slopes in the terrain texture (bicubic), optionally adds
// synthetic sub-resolution craters, and lights the surface with a Lambert term. Mirrors the
// CPU map shading in render.rs.

struct Uniforms {
    // Columns of the view-to-body rotation (w unused).
    rot_x: vec4<f32>,
    rot_y: vec4<f32>,
    rot_z: vec4<f32>,
    // Unit vector towards the sun in view space (w unused).
    sun: vec4<f32>,
    // Callback rect in framebuffer pixels: left, top, width, height.
    viewport: vec4<f32>,
    // zoom, relief exaggeration, palette stop count, 1 if the target encodes sRGB itself.
    params: vec4<f32>,
    // Synthetic detail: largest crater cell size on the unit sphere (π/L), 1 if enabled.
    detail: vec4<f32>,
    // Heights in metres of the first and last palette stop (z, w unused).
    range: vec4<f32>,
    // Palette stops in linear light, evenly spaced over the height range (w unused).
    stops: array<vec4<f32>, 8>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
// r: height in metres, g: eastward slope, b: northward slope.
@group(0) @binding(1) var terrain: texture_2d<f32>;
@group(0) @binding(2) var terrain_sampler: sampler;

const PI: f32 = 3.14159265358979;
const TAU: f32 = 6.28318530717959;
const AMBIENT: f32 = 0.035;
// Most synthetic crater octaves; each halves the cell size.
const DETAIL_OCTAVES: i32 = 8;
// Fraction of cells (out of 256) that hold a crater.
const CRATER_CHANCE: u32 = 60u;
// Overall strength of the synthetic slopes, kept below the real relief.
const DETAIL_GAIN: f32 = 0.35;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let xy = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(xy * 2.0 - 1.0, 0.0, 1.0);
}

// Palette colour for a height, linear light.
fn palette(height: f32) -> vec3<f32> {
    let count = i32(u.params.z);
    let t = clamp((height - u.range.x) / (u.range.y - u.range.x), 0.0, 1.0);
    let pos = t * f32(count - 1);
    let lower = min(i32(pos), count - 2);
    return mix(u.stops[lower].rgb, u.stops[lower + 1].rgb, pos - f32(lower));
}

// Integer hash (PCG) for the star field.
fn hash(p: vec2<u32>) -> u32 {
    var h = p.x * 747796405u + p.y * 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return (h >> 22u) ^ h;
}

// Unit-interval float from the low 24 bits of a hash.
fn unit(h: u32) -> f32 {
    return f32(h & 0xFFFFFFu) / 16777216.0;
}

// Hash of a 3D integer cell and an octave seed.
fn hash3(c: vec3<i32>, seed: u32) -> u32 {
    let u = vec3<u32>(c);
    return hash(vec2<u32>(hash(vec2<u32>(u.x, u.y)) ^ u.z, seed));
}

// Terrain texture with a cubic B-spline filter from four bilinear taps (GPU Gems 2, ch. 20):
// smooth slopes instead of the faceted look of plain bilinear interpolation.
fn sample_bicubic(coord: vec2<f32>) -> vec4<f32> {
    let size = vec2<f32>(textureDimensions(terrain));
    let p = coord * size - 0.5;
    let i = floor(p);
    let f = p - i;
    let f2 = f * f;
    let f3 = f2 * f;
    let w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
    let w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    let w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
    let w3 = f3 / 6.0;
    let g0 = w0 + w1;
    let g1 = w2 + w3;
    let h0 = (i - 0.5 + w1 / g0) / size;
    let h1 = (i + 1.5 + w3 / g1) / size;
    let t00 = textureSampleLevel(terrain, terrain_sampler, vec2<f32>(h0.x, h0.y), 0.0);
    let t10 = textureSampleLevel(terrain, terrain_sampler, vec2<f32>(h1.x, h0.y), 0.0);
    let t01 = textureSampleLevel(terrain, terrain_sampler, vec2<f32>(h0.x, h1.y), 0.0);
    let t11 = textureSampleLevel(terrain, terrain_sampler, vec2<f32>(h1.x, h1.y), 0.0);
    return g0.y * (g0.x * t00 + g1.x * t10) + g1.y * (g0.x * t01 + g1.x * t11);
}

// Slope (tangent-plane gradient, dimensionless) of the craters of one octave at unit-sphere
// point `p` with surface normal `n`. Cells of size `cell` hold at most one crater each:
// a parabolic bowl (depth 0.4 radii when fresh) with a Gaussian rim, randomly degraded.
fn crater_slope(p: vec3<f32>, n: vec3<f32>, cell: f32, seed: u32) -> vec3<f32> {
    let q = p / cell;
    let base = vec3<i32>(floor(q));
    var grad = vec3<f32>(0.0);
    for (var dz = -1; dz <= 1; dz++) {
        for (var dy = -1; dy <= 1; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let c = base + vec3<i32>(dx, dy, dz);
                let h = hash3(c, seed);
                if ((h & 255u) >= CRATER_CHANCE) {
                    continue;
                }

                let h2 = hash(vec2<u32>(h, 0x9E3779B9u));
                let h3 = hash(vec2<u32>(h2, 0x85EBCA6Bu));
                let center = vec3<f32>(c) + vec3<f32>(unit(h), unit(h2), unit(h3));
                let radius = 0.15 + 0.3 * unit(h3 >> 7u);
                let d = q - center;
                let tangent = d - dot(d, n) * n;
                let dist = length(tangent);
                let r = dist / radius;
                if (r >= 1.6 || dist < 1e-6) {
                    continue;
                }

                let fresh = mix(0.15, 1.0, unit(h2 >> 5u) * unit(h2 >> 5u));
                let bowl = select(0.0, 2.0 * 0.4 * r, r < 1.0);
                let rim = 0.07 * (-2.0 * (r - 1.0) / 0.0625) * exp(-(r - 1.0) * (r - 1.0) / 0.0625);
                let fade = 1.0 - smoothstep(1.3, 1.6, r);
                grad += tangent / dist * (bowl + rim) * fresh * fade;
            }
        }
    }
    return grad;
}

// Synthetic sub-resolution craters, summed over octaves that are at least a few pixels
// across; `footprint` is the pixel size on the unit sphere. Returns a tangent gradient.
fn detail_slope(p: vec3<f32>, n: vec3<f32>, footprint: f32) -> vec3<f32> {
    var grad = vec3<f32>(0.0);
    var cell = u.detail.x;
    for (var o = 0; o < DETAIL_OCTAVES; o++) {
        let pixels = cell / footprint;
        if (pixels < 1.5) {
            break;
        }

        grad += crater_slope(p, n, cell, u32(o) * 0x632BE5ABu + 17u) * smoothstep(1.5, 5.0, pixels);
        cell *= 0.5;
    }
    return grad;
}

// Deep space: sparse fixed stars, linear light. No halo: the Moon has no atmosphere.
fn space(pixel: vec2<f32>) -> vec3<f32> {
    var color = vec3<f32>(0.0009, 0.0012, 0.0025);
    let h = hash(vec2<u32>(pixel));
    if (h % 1500u == 0u) {
        color += vec3<f32>(f32((h >> 8u) & 255u) / 255.0 * 0.6 + 0.05);
    }
    return color;
}

// Encodes linear light for the target: gamma 2.2 unless the target does sRGB itself.
fn encode(c: vec3<f32>) -> vec4<f32> {
    if (u.params.w > 0.5) {
        return vec4<f32>(c, 1.0);
    }
    return vec4<f32>(pow(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2)), 1.0);
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let zoom = u.params.x;
    let pixel = frag.xy - u.viewport.xy;
    let size = u.viewport.zw;
    let half_side = min(size.x, size.y) * 0.5;
    let uv = vec2<f32>(pixel.x - size.x * 0.5, size.y * 0.5 - pixel.y) / half_side / zoom;
    let dist = length(uv);
    let background = space(pixel);
    let edge = clamp((1.0 - dist) * half_side * zoom, 0.0, 1.0);
    if (edge <= 0.0) {
        return encode(background);
    }

    let rot = mat3x3<f32>(u.rot_x.xyz, u.rot_y.xyz, u.rot_z.xyz);
    let point = rot * vec3<f32>(uv, sqrt(max(1.0 - dist * dist, 0.0)));
    let lat = asin(clamp(point.z, -1.0, 1.0));
    let lon = atan2(point.y, point.x);
    let coord = vec2<f32>(fract(lon / TAU), (PI * 0.5 - lat) / PI);
    let sample = sample_bicubic(coord);
    let east = vec3<f32>(-sin(lon), cos(lon), 0.0);
    let north = vec3<f32>(-sin(lat) * cos(lon), -sin(lat) * sin(lon), cos(lat));

    var slope = sample.gb;
    if (u.detail.y > 0.5) {
        let depth = sqrt(max(1.0 - dist * dist, 0.0));
        let footprint = 1.0 / (half_side * zoom * max(depth, 0.1));
        let extra = detail_slope(point, point, footprint) * DETAIL_GAIN;
        slope += vec2<f32>(dot(extra, east), dot(extra, north));
    }

    let k = u.params.y;
    let n = normalize(vec3<f32>(-k * slope.x, -k * slope.y, 1.0));
    let normal = transpose(rot) * (east * n.x + north * n.y + point * n.z);
    let light = AMBIENT + (1.0 - AMBIENT) * max(dot(normal, u.sun.xyz), 0.0);
    let lit = palette(sample.r) * light;

    return encode(mix(background, lit, edge));
}
