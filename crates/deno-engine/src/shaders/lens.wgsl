// Lens corrections. Each pixel looks up where the lens put it.

struct Lens {
    size: vec2<u32>,
    falloff: vec2<f32>,    // darkening towards the corners
    distortion: vec3<f32>, // radial coefficients
    fringe: vec2<f32>,     // how much further out red and blue landed than green
    // The sliders.
    curvature: f32,
    brighten: f32,
    shift: f32, // red and blue apart, in pixels
}

@group(0) @binding(0) var<uniform> lens: Lens;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;

fn store(id: vec3<u32>, color: vec3<f32>) {
    let i = (id.y * lens.size.x + id.x) * 3u;
    result[i] = color.r;
    result[i + 1u] = color.g;
    result[i + 2u] = color.b;
}

// ---------- the lens's profile: corners at a radius of 1 ----------

fn even(p: vec2<i32>, channel: u32) -> f32 {
    let size = vec2<f32>(lens.size);
    let q = clamp(p, vec2(0), vec2<i32>(lens.size) - 1);
    let place = (vec2<f32>(q) + 0.5 - size / 2.0) / (length(size) / 2.0);
    let squared = dot(place, place);
    let gain = 1.0 + squared * (lens.falloff.x + lens.falloff.y * squared);
    return source[(u32(q.y) * lens.size.x + u32(q.x)) * 3u + channel] * gain;
}

fn cubic(t: f32) -> vec4<f32> {
    let a = -0.75;
    let far = vec2(1.0 + t, 2.0 - t);
    let near = vec2(t, 1.0 - t);
    let outer = ((a * far - 5.0 * a) * far + 8.0 * a) * far - 4.0 * a;
    let inner = ((a + 2.0) * near - (a + 3.0)) * near * near + 1.0;
    return vec4(outer.x, inner.x, inner.y, outer.y);
}

// Bicubic, because bilinear would visibly soften every photo.
fn sharply(at: vec2<f32>, channel: u32) -> f32 {
    let low = floor(at);
    let across = cubic(at.x - low.x);
    let down = cubic(at.y - low.y);
    var sum = 0.0;
    for (var y = 0; y < 4; y++) {
        for (var x = 0; x < 4; x++) {
            sum += even(vec2<i32>(low) + vec2(x - 1, y - 1), channel) * across[x] * down[y];
        }
    }
    return max(sum, 0.0);
}

@compute @workgroup_size(8, 8)
fn apply_profile(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= lens.size) { return; }
    let size = vec2<f32>(lens.size);
    let centre = (size - 1.0) / 2.0;
    let from_centre = vec2<f32>(id.xy) - centre;
    let place = from_centre / (length(size) / 2.0);
    let squared = dot(place, place);
    let k = lens.distortion;
    let scale = 1.0 + k.x + squared * (k.y + k.z * squared);
    store(id, vec3(
        sharply(centre + from_centre * scale * (1.0 + lens.fringe.x), 0u),
        sharply(centre + from_centre * scale, 1u),
        sharply(centre + from_centre * scale * (1.0 + lens.fringe.y), 2u),
    ));
}

// ---------- the sliders: the longer side's ends at a radius of 1 ----------

// Beyond the edge the photo is mirrored.
fn mirrored(p: i32, size: u32) -> u32 {
    let n = i32(size);
    let q = ((p % (2 * n)) + 2 * n) % (2 * n);
    return u32(select(q, 2 * n - 1 - q, q >= n));
}

fn pixel(p: vec2<i32>, channel: u32) -> f32 {
    return source[(mirrored(p.y, lens.size.y) * lens.size.x + mirrored(p.x, lens.size.x)) * 3u + channel];
}

fn softly(at: vec2<f32>, channel: u32) -> f32 {
    let low = floor(at);
    let t = at - low;
    let p = vec2<i32>(low);
    let top = mix(pixel(p, channel), pixel(p + vec2(1, 0), channel), t.x);
    let bottom = mix(pixel(p + vec2(0, 1), channel), pixel(p + vec2(1, 1), channel), t.x);
    return mix(top, bottom, t.y);
}

@compute @workgroup_size(8, 8)
fn bend_and_brighten(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= lens.size) { return; }
    let centre = vec2<f32>(lens.size) / 2.0;
    let from_centre = vec2<f32>(id.xy) - centre;
    let place = from_centre / max(centre.x, centre.y);
    let squared = dot(place, place);
    let at = vec2<f32>(id.xy) + from_centre * lens.curvature * squared;
    let color = vec3(softly(at, 0u), softly(at, 1u), softly(at, 2u));
    store(id, color * max(1.0 + lens.brighten * squared, 0.0));
}

@compute @workgroup_size(8, 8)
fn shift_colors(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= lens.size) { return; }
    let centre = vec2<f32>(lens.size) / 2.0;
    let from_centre = vec2<f32>(id.xy) - centre;
    let reach = max(centre.x, centre.y);
    let move_by = from_centre * lens.shift / reach * length(from_centre / reach);
    let here = vec2<f32>(id.xy);
    store(id, vec3(softly(here - move_by, 0u), pixel(vec2<i32>(id.xy), 1u), softly(here + move_by, 2u)));
}
