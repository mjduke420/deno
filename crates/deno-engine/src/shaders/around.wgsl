// The steps that look at what is around a pixel. Needs common.wgsl.
//
// Most work on a copy reduced to a fixed size, so that a preview and an export agree.

struct Step {
    full: vec2<u32>,  // size of the photo
    small: vec2<u32>, // size of the reduced copy
    across: vec2<i32>, // direction of a blur
    radius: i32,
    amount: f32,
}

@group(0) @binding(0) var<uniform> step: Step;
@group(0) @binding(1) var<storage, read_write> photo: array<f32>;
@group(0) @binding(2) var<storage, read> planes: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> result: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> curves: array<f32>;

fn load(x: u32, y: u32) -> vec3<f32> {
    let i = (y * step.full.x + x) * 3u;
    return vec3(photo[i], photo[i + 1u], photo[i + 2u]);
}

fn scale_pixel(id: vec3<u32>, gain: f32) {
    let i = (id.y * step.full.x + id.x) * 3u;
    photo[i] *= gain;
    photo[i + 1u] *= gain;
    photo[i + 2u] *= gain;
}

// Brightness, averaged over the pixels each reduced one covers, and its square.
@compute @workgroup_size(8, 8)
fn reduce(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= step.small) { return; }
    let start = id.xy * step.full / step.small;
    let end = ((id.xy + 1u) * step.full + step.small - 1u) / step.small;
    var sum = 0.0;
    for (var y = start.y; y < end.y; y++) {
        for (var x = start.x; x < end.x; x++) {
            sum += dot(load(x, y), LUMA);
        }
    }
    let luma = sum / f32((end.x - start.x) * (end.y - start.y));
    result[id.y * step.small.x + id.x] = vec2(luma, luma * luma);
}

@compute @workgroup_size(8, 8)
fn blur(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= step.small) { return; }
    let last = vec2<i32>(step.small) - 1;
    var sum = vec2(0.0);
    for (var i = -step.radius; i <= step.radius; i++) {
        let p = clamp(vec2<i32>(id.xy) + i * step.across, vec2(0), last);
        sum += planes[u32(p.y) * step.small.x + u32(p.x)];
    }
    result[id.y * step.small.x + id.x] = sum / f32(2 * step.radius + 1);
}

// A guided filter: how closely each region follows its own detail, and its own level.
@compute @workgroup_size(8, 8)
fn follow(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= step.small) { return; }
    let i = id.y * step.small.x + id.x;
    let mean = planes[i].x;
    let variance = max(planes[i].y - mean * mean, 0.0);
    let slope = variance / (variance + 0.01);
    result[i] = vec2(slope, mean * (1.0 - slope));
}

// The reduced copy at a pixel of the photo, blended between its four nearest.
fn enlarged(id: vec3<u32>) -> vec2<f32> {
    let place = max((vec2<f32>(id.xy) + 0.5) * vec2<f32>(step.small) / vec2<f32>(step.full) - 0.5, vec2(0.0));
    let low = min(vec2<u32>(place), step.small - 1u);
    let high = min(low + 1u, step.small - 1u);
    let t = place - vec2<f32>(low);
    let top = mix(planes[low.y * step.small.x + low.x], planes[low.y * step.small.x + high.x], t.x);
    let bottom = mix(planes[high.y * step.small.x + low.x], planes[high.y * step.small.x + high.x], t.x);
    return mix(top, bottom, t.y);
}

// Highlights and Shadows: one gain for a whole region, which keeps the detail inside it.
@compute @workgroup_size(8, 8)
fn move_regions(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= step.full) { return; }
    let follows = enlarged(id);
    let region = max(follows.x * dot(load(id.x, id.y), LUMA) + follows.y, 1e-4);
    let position = clamp(region / SLIDER_TOP, 0.0, 1.0) * f32(SLIDER_STEPS - 1u);
    let below = min(u32(position), SLIDER_STEPS - 2u);
    let moved = mix(curves[REGIONS + below], curves[REGIONS + below + 1u], position - f32(below));
    scale_pixel(id, max(moved, 0.0) / region);
}

// Clarity and Texture: push brightness away from its surroundings, most in the midtones.
@compute @workgroup_size(8, 8)
fn local_contrast(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= step.full) { return; }
    let luma = dot(load(id.x, id.y), LUMA);
    let off_middle = 2.0 * clamp(luma, 0.0, 1.0) - 1.0;
    let change = step.amount * (1.0 - off_middle * off_middle) * (luma - enlarged(id).x);
    scale_pixel(id, max(luma + change, 0.0) / max(luma, 1e-4));
}
