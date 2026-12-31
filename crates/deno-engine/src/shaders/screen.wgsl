// Between the engine and the window: smaller copies of a photo, and pixels as a screen wants them.

struct Sizes {
    from_size: vec2<u32>,
    to_size: vec2<u32>,
    stride: u32, // pixels from one row of `packed` to the next
}

@group(0) @binding(0) var<uniform> sizes: Sizes;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> smaller: array<f32>;
@group(0) @binding(3) var<storage, read_write> packed: array<u32>;

fn load(x: u32, y: u32) -> vec3<f32> {
    let i = (y * sizes.from_size.x + x) * 3u;
    return vec3(source[i], source[i + 1u], source[i + 2u]);
}

// The average of the area each new pixel covers, parts of pixels included.
@compute @workgroup_size(8, 8)
fn reduce_photo(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= sizes.to_size) { return; }
    let step = vec2<f32>(sizes.from_size) / vec2<f32>(sizes.to_size);
    let start = vec2<f32>(id.xy) * step;
    let end = start + step;
    // Rounding must not reach for a pixel that is barely touched, or past the last.
    let first = vec2<u32>(start + 1e-3);
    let last = min(vec2<u32>(ceil(end - 1e-3)), sizes.from_size);
    var sum = vec3(0.0);
    var total = 0.0;
    for (var y = first.y; y < last.y; y++) {
        let down = min(end.y, f32(y) + 1.0) - max(start.y, f32(y));
        for (var x = first.x; x < last.x; x++) {
            let share = down * (min(end.x, f32(x) + 1.0) - max(start.x, f32(x)));
            sum += load(x, y) * share;
            total += share;
        }
    }
    let i = (id.y * sizes.to_size.x + id.x) * 3u;
    smaller[i] = sum.r / total;
    smaller[i + 1u] = sum.g / total;
    smaller[i + 2u] = sum.b / total;
}

@compute @workgroup_size(8, 8)
fn pack(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= sizes.from_size) { return; }
    packed[id.y * sizes.stride + id.x] = pack4x8unorm(vec4(load(id.x, id.y), 1.0));
}

// 256 counts for each colour, then how many pixels are black and how many white in any of them.
@group(0) @binding(4) var<storage, read_write> counts: array<atomic<u32>>;

@compute @workgroup_size(8, 8)
fn count_tones(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= sizes.from_size) { return; }
    let tone = vec3<u32>(clamp(load(id.x, id.y), vec3(0.0), vec3(1.0)) * 255.0 + 0.5);
    atomicAdd(&counts[tone.r], 1u);
    atomicAdd(&counts[256u + tone.g], 1u);
    atomicAdd(&counts[512u + tone.b], 1u);
    if any(tone <= vec3(1u)) { atomicAdd(&counts[768], 1u); }
    if any(tone >= vec3(254u)) { atomicAdd(&counts[769], 1u); }
}
