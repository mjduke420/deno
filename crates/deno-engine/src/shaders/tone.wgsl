// The steps that look at one pixel at a time. Needs common.wgsl.

struct Settings {
    size: vec2<u32>,
    shadow_tint: f32,
    opening: mat3x3<f32>, // white balance, calibration and exposure
    to_srgb: mat3x3<f32>,
}

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> photo: array<f32>;
@group(0) @binding(3) var<storage, read> camera: array<f32>;
@group(0) @binding(4) var<storage, read> curves: array<f32>;

const GRID = 13u; // colours along each side of the camera profile

fn index(id: vec3<u32>) -> u32 {
    return (id.y * settings.size.x + id.x) * 3u;
}

fn load(i: u32) -> vec3<f32> {
    return vec3(photo[i], photo[i + 1u], photo[i + 2u]);
}

fn store(i: u32, color: vec3<f32>) {
    photo[i] = color.r;
    photo[i + 1u] = color.g;
    photo[i + 2u] = color.b;
}

fn profile_at(place: vec3<u32>) -> vec3<f32> {
    let i = (place.b * GRID + place.g) * GRID + place.r;
    let next = GRID * GRID * GRID;
    return vec3(camera[i], camera[i + next], camera[i + 2u * next]);
}

// The camera profile: a gain per channel that depends on the colour.
fn camera_profile(color: vec3<f32>) -> vec3<f32> {
    let place = clamp(color, vec3(0.0), vec3(1.0)) * f32(GRID - 1u);
    let low = min(vec3<u32>(place), vec3(GRID - 2u));
    let t = place - vec3<f32>(low);
    var gain = vec3(0.0);
    for (var corner = 0u; corner < 8u; corner++) {
        let side = vec3(corner & 1u, (corner >> 1u) & 1u, corner >> 2u);
        let share = select(1.0 - t, t, side == vec3(1u));
        gain += profile_at(low + side) * share.r * share.g * share.b;
    }
    return color * exp(gain);
}

@compute @workgroup_size(8, 8)
fn open(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= settings.size) { return; }
    let i = index(id);
    let linear = settings.opening * vec3(source[i], source[i + 1u], source[i + 2u]);
    var color = encode(max(linear, vec3(0.0)));
    let darkness = max(1.0 - max(color.r, max(color.g, color.b)), 0.0);
    color.g *= 1.0 - settings.shadow_tint * darkness * darkness * darkness * darkness;
    store(i, camera_profile(color));
}

fn curve(start: u32, count: u32, top: f32, value: f32) -> f32 {
    let position = clamp(value / top, 0.0, 1.0) * f32(count - 1u);
    let below = min(u32(position), count - 2u);
    return mix(curves[start + below], curves[start + below + 1u], position - f32(below));
}

// A curve over all three channels that doesn't turn hues: the largest and smallest go through
// it and the middle one keeps its place between them.
fn tone_all(color: vec3<f32>, start: u32, count: u32, top: f32) -> vec3<f32> {
    let high = max(color.r, max(color.g, color.b));
    let low = min(color.r, min(color.g, color.b));
    let new_low = curve(start, count, top, low);
    let place = (color - low) / max(high - low, 1e-5);
    return new_low + place * (curve(start, count, top, high) - new_low);
}

@compute @workgroup_size(8, 8)
fn apply_curves(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= settings.size) { return; }
    let i = index(id);
    let sliders = tone_all(load(i), SLIDERS, SLIDER_STEPS, SLIDER_TOP);
    let color = tone_all(clamp(sliders, vec3(0.0), vec3(1.0)), POINTS, POINT_STEPS, 1.0);
    store(i, vec3(
        curve(POINTS + POINT_STEPS, POINT_STEPS, 1.0, color.r),
        curve(POINTS + 2u * POINT_STEPS, POINT_STEPS, 1.0, color.g),
        curve(POINTS + 3u * POINT_STEPS, POINT_STEPS, 1.0, color.b),
    ));
}

@compute @workgroup_size(8, 8)
fn finish(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= settings.size) { return; }
    let i = index(id);
    store(i, encode(clamp(settings.to_srgb * decode(load(i)), vec3(0.0), vec3(1.0))));
}
