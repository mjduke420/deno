// Colour noise reduction and sharpening. Needs common.wgsl.

fn inside(p: vec2<i32>, size: vec2<u32>) -> u32 {
    let q = vec2<u32>(clamp(p, vec2(0), vec2<i32>(size) - 1));
    return q.y * size.x + q.x;
}

// ---------- colour noise ----------
//
// Averages colour over neighbours of similar brightness and colour (a guided filter), so an
// edge between two colours stays put. Brightness is left alone.

struct Noise {
    size: vec2<u32>,
    radius: i32,
    edge: f32,
    level: f32, // colour variation below this is taken for noise
}

@group(0) @binding(0) var<uniform> noise: Noise;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> wide: array<vec4<f32>>; // two per pixel
@group(0) @binding(3) var<storage, read_write> slopes: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> kept: array<u32>;
@group(0) @binding(5) var<storage, read_write> cleaned: array<f32>;

// Brightness, then how far red and blue are from it. As square roots, which makes noise about
// even from shadows to highlights.
fn parts(i: u32) -> vec3<f32> {
    let root = sqrt(max(vec3(source[i * 3u], source[i * 3u + 1u], source[i * 3u + 2u]), vec3(0.0)));
    let luma = dot(root, LUMA);
    return vec3(luma, root.r - luma, root.b - luma);
}

@compute @workgroup_size(8, 8)
fn noise_across(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= noise.size) { return; }
    var means = vec4(0.0);
    var products = vec4(0.0);
    for (var x = -noise.radius; x <= noise.radius; x++) {
        let part = parts(inside(vec2<i32>(id.xy) + vec2(x, 0), noise.size));
        means += vec4(part.yz, part.x, part.x * part.x);
        products += vec4(part.yz * part.yz, part.x * part.yz);
    }
    let i = id.y * noise.size.x + id.x;
    let count = f32(2 * noise.radius + 1);
    wide[i * 2u] = means / count;
    wide[i * 2u + 1u] = products / count;
}

@compute @workgroup_size(8, 8)
fn noise_down(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= noise.size) { return; }
    var means = vec4(0.0);
    var products = vec4(0.0);
    for (var y = -noise.radius; y <= noise.radius; y++) {
        let j = inside(vec2<i32>(id.xy) + vec2(0, y), noise.size);
        means += wide[j * 2u];
        products += wide[j * 2u + 1u];
    }
    let count = f32(2 * noise.radius + 1);
    means /= count;
    products /= count;
    let variance = max(products.xy - means.xy * means.xy, vec2(0.0));
    let guide_variance = max(means.w - means.z * means.z, 0.0);
    let slope = (products.zw - means.z * means.xy) / (guide_variance + noise.edge);
    let i = id.y * noise.size.x + id.x;
    slopes[i] = vec4(slope, means.xy - slope * means.z);
    // Where colour really changes, not just brightness, keep the original.
    let changes = variance * variance;
    kept[i] = pack2x16unorm(changes / (changes + noise.level * noise.level));
}

@compute @workgroup_size(8, 8)
fn slopes_across(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= noise.size) { return; }
    var sum = vec4(0.0);
    for (var x = -noise.radius; x <= noise.radius; x++) {
        sum += slopes[inside(vec2<i32>(id.xy) + vec2(x, 0), noise.size)];
    }
    wide[(id.y * noise.size.x + id.x) * 2u] = sum / f32(2 * noise.radius + 1);
}

@compute @workgroup_size(8, 8)
fn clean(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= noise.size) { return; }
    var line = vec4(0.0);
    for (var y = -noise.radius; y <= noise.radius; y++) {
        line += wide[inside(vec2<i32>(id.xy) + vec2(0, y), noise.size) * 2u];
    }
    line /= f32(2 * noise.radius + 1);
    let i = id.y * noise.size.x + id.x;
    let own = parts(i);
    let color = own.x + mix(line.xy * own.x + line.zw, own.yz, unpack2x16unorm(kept[i]));
    let green = (own.x - LUMA.r * color.x - LUMA.b * color.y) / LUMA.g;
    let root = max(vec3(color.x, green, color.y), vec3(0.0));
    cleaned[i * 3u] = root.r * root.r;
    cleaned[i * 3u + 1u] = root.g * root.g;
    cleaned[i * 3u + 2u] = root.b * root.b;
}

// ---------- sharpening ----------
//
// Of brightness only: sharpening colour as well would sharpen its noise. Two blurs at once: x
// is the one sharpening is measured from, y finds the edges for Masking.

struct Sharpen {
    size: vec2<u32>,
    reach: vec2<i32>,
    sigma: vec2<f32>,
    strength: f32,
    limit: f32, // how far an edge may overshoot, which is what shows up as a halo
    mask: f32,  // edge contrast that is sharpened fully; 0 sharpens everything
}

@group(0) @binding(6) var<uniform> sharpen: Sharpen;
@group(0) @binding(7) var<storage, read_write> photo: array<f32>;
@group(0) @binding(8) var<storage, read> planes: array<vec2<f32>>;
@group(0) @binding(9) var<storage, read_write> blurred: array<vec2<f32>>;

fn screen_luma(i: u32) -> f32 {
    return dot(vec3(photo[i * 3u], photo[i * 3u + 1u], photo[i * 3u + 2u]), vec3(0.2126, 0.7152, 0.0722));
}

fn weights(offset: i32) -> vec2<f32> {
    let gauss = exp(-f32(offset * offset) / (2.0 * sharpen.sigma * sharpen.sigma));
    return select(vec2(0.0), gauss, vec2(abs(offset)) <= sharpen.reach);
}

@compute @workgroup_size(8, 8)
fn blur_across(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= sharpen.size) { return; }
    let reach = max(sharpen.reach.x, sharpen.reach.y);
    var sum = vec2(0.0);
    var total = vec2(0.0);
    for (var x = -reach; x <= reach; x++) {
        let share = weights(x);
        sum += share * screen_luma(inside(vec2<i32>(id.xy) + vec2(x, 0), sharpen.size));
        total += share;
    }
    blurred[id.y * sharpen.size.x + id.x] = sum / total;
}

@compute @workgroup_size(8, 8)
fn blur_down(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= sharpen.size) { return; }
    let reach = max(sharpen.reach.x, sharpen.reach.y);
    var sum = vec2(0.0);
    var total = vec2(0.0);
    for (var y = -reach; y <= reach; y++) {
        let share = weights(y);
        sum += share * planes[inside(vec2<i32>(id.xy) + vec2(0, y), sharpen.size)];
        total += share;
    }
    blurred[id.y * sharpen.size.x + id.x] = sum / total;
}

fn edge(id: vec3<u32>, step: vec2<i32>) -> f32 {
    let p = vec2<i32>(id.xy);
    return planes[inside(p + step, sharpen.size)].y - planes[inside(p - step, sharpen.size)].y;
}

@compute @workgroup_size(8, 8)
fn sharpen_edges(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= sharpen.size) { return; }
    let i = id.y * sharpen.size.x + id.x;
    let wanted = (screen_luma(i) - planes[i].x) * sharpen.strength;
    // Some drivers' tanh gives up on large numbers.
    var change = sharpen.limit * tanh(clamp(wanted / sharpen.limit, -20.0, 20.0));
    if sharpen.mask > 0.0 {
        let slope = length(vec2(edge(id, vec2(1, 0)), edge(id, vec2(0, 1))));
        change *= clamp((slope / sharpen.mask - 0.25) / 0.75, 0.0, 1.0);
    }
    for (var channel = 0u; channel < 3u; channel++) {
        photo[i * 3u + channel] = clamp(photo[i * 3u + channel] + change, 0.0, 1.0);
    }
}
