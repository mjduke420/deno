// The Laplacian pyramid of the colour image, and the overcomplete 4x4 DCT that shrinks each
// band. Four channels in every buffer.

struct Level {
    width: u32, // of the level this pass makes
    height: u32,
    win: u32, // BGPP's noise window
    // For noise from the model: the noise power of each DCT coefficient of this band, u * 4 + v,
    // for unit noise.
    gain: array<vec4<f32>, 4>,
    // For the mix: the weight of log(v seen against the pilot / v from the model) in each
    // coefficient's logit, u * 4 + v.
    mix: array<vec4<f32>, 4>,
}

@group(0) @binding(0) var<uniform> level: Level;
@group(0) @binding(1) var<storage, read> source: array<f32>;
// The coarser level, or the gains, or the pilot's band or its coefficients.
@group(0) @binding(2) var<storage, read> other: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<f32>;
// For BGPP: the pilot's coefficients, and the logits the heads add to the Wiener gains.
@group(0) @binding(4) var<storage, read_write> spare: array<f32>;
@group(0) @binding(5) var<storage, read> nudges: array<f32>;
// For noise from the model: the noise variance of the band's pixels, one per pixel and channel.
@group(0) @binding(6) var<storage, read> variance: array<f32>;

// 1 4 6 4 1, over 16.
const BLUR = array(0.0625, 0.25, 0.375, 0.25, 0.0625);

// Rows of the orthonormal 4 point DCT: DCT[u * 4 + i].
const DCT = array(
    0.5, 0.5, 0.5, 0.5,
    0.6532815, 0.27059805, -0.27059805, -0.6532815,
    0.5, -0.5, -0.5, 0.5,
    0.27059805, -0.6532815, 0.6532815, -0.27059805,
);

fn outside(id: vec3<u32>, height: u32) -> bool {
    return id.x >= level.width || id.y >= height;
}

// One level down: blurred, then every second pixel. Past the edges the nearest pixel repeats.
@compute @workgroup_size(8, 8)
fn down(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id, level.height * 4u) { return; }
    let c = id.y / level.height;
    let y = id.y % level.height;
    let w = level.width * 2u;
    let h = level.height * 2u;
    var sum = 0.0;
    for (var i = 0u; i < 5u; i++) {
        let row = u32(clamp(i32(y * 2u + i) - 2, 0, i32(h) - 1));
        var across = 0.0;
        for (var j = 0u; j < 5u; j++) {
            let column = u32(clamp(i32(id.x * 2u + j) - 2, 0, i32(w) - 1));
            across += BLUR[j] * source[(c * h + row) * w + column];
        }
        sum += BLUR[i] * across;
    }
    result[(c * level.height + y) * level.width + id.x] = sum;
}

// The coarser level `other` brought up to this one: zeros between its pixels, times 4, blurred.
fn up(c: u32, x: u32, y: u32) -> f32 {
    let w = level.width / 2u;
    let h = level.height / 2u;
    var sum = 0.0;
    for (var i = 0u; i < 5u; i++) {
        let row = u32(clamp(i32(y + i) - 2, 0, i32(level.height) - 1));
        if row % 2u == 1u { continue; }
        var across = 0.0;
        for (var j = 0u; j < 5u; j++) {
            let column = u32(clamp(i32(x + j) - 2, 0, i32(level.width) - 1));
            if column % 2u == 0u {
                across += BLUR[j] * other[(c * h + row / 2u) * w + column / 2u];
            }
        }
        sum += BLUR[i] * across;
    }
    return 4.0 * sum;
}

// Takes the coarser level away from this one, leaving the band.
@compute @workgroup_size(8, 8)
fn band(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id, level.height * 4u) { return; }
    let c = id.y / level.height;
    let y = id.y % level.height;
    result[(c * level.height + y) * level.width + id.x] -= up(c, id.x, y);
}

// Mirrors past the edges without repeating the edge pixel, as PyTorch's reflect padding.
fn reflect(n: i32, size: u32) -> u32 {
    let last = i32(size) - 1;
    return u32(last - abs(last - abs(n)));
}

// A pixel of the band, from `source`, or from `other` for the pilot's band.
fn band_value(pilot: bool, at: u32) -> f32 {
    if pilot { return other[at]; }
    return source[at];
}

// The 16 DCT coefficients (u * 4 + v) of the 4x4 window at (p, q) of channel `c`, which covers
// pixels p - 3 .. p of the band.
fn window(pilot: bool, c: u32, p: u32, q: u32) -> array<f32, 16> {
    let w = level.width;
    let h = level.height;
    // Along each row first, then down the columns.
    var rows: array<f32, 16>; // i * 4 + v
    for (var i = 0u; i < 4u; i++) {
        let y = reflect(i32(p + i) - 3, h);
        var pixels: array<f32, 4>;
        for (var j = 0u; j < 4u; j++) {
            pixels[j] = band_value(pilot, (c * h + y) * w + reflect(i32(q + j) - 3, w));
        }
        for (var v = 0u; v < 4u; v++) {
            rows[i * 4u + v] = DCT[v * 4u] * pixels[0] + DCT[v * 4u + 1u] * pixels[1]
                + DCT[v * 4u + 2u] * pixels[2] + DCT[v * 4u + 3u] * pixels[3];
        }
    }
    var coefficients: array<f32, 16>;
    for (var u = 0u; u < 4u; u++) {
        for (var v = 0u; v < 4u; v++) {
            coefficients[u * 4u + v] = DCT[u * 4u] * rows[v] + DCT[u * 4u + 1u] * rows[4u + v]
                + DCT[u * 4u + 2u] * rows[8u + v] + DCT[u * 4u + 3u] * rows[12u + v];
        }
    }
    return coefficients;
}

// Windows along each side, one per position, as many as pixels plus three.
fn windows() -> vec2<u32> {
    return vec2(level.width + 3u, level.height + 3u);
}

// Where the gain of the window at (p, q) is: at its first pixel, the nearest one for windows
// past the right or bottom edge.
fn gain_at(p: u32, q: u32) -> u32 {
    return min(p, level.height - 1u) * level.width + min(q, level.width - 1u);
}

// The coefficients of every window of the band `source`, each times its gain from `other`.
@compute @workgroup_size(8, 8)
fn coefficients(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = level.width;
    let h = level.height;
    let windows = windows();
    if id.x >= windows.x || id.y >= windows.y * 4u { return; }
    let c = id.y / windows.y;
    let p = id.y % windows.y;
    let q = id.x;
    var coefficients = window(false, c, p, q);
    let area = windows.x * windows.y;
    for (var k = 0u; k < 16u; k++) {
        let channel = c * 16u + k;
        let gain = other[channel * w * h + gain_at(p, q)];
        result[channel * area + p * windows.x + q] = coefficients[k] * gain;
    }
}

// BGPP, first step: the coefficients of every window of the band `source` to `result`, and of
// the pilot's band `other` to `spare`.
@compute @workgroup_size(8, 8)
fn pair(@builtin(global_invocation_id) id: vec3<u32>) {
    let windows = windows();
    if id.x >= windows.x || id.y >= windows.y * 4u { return; }
    let c = id.y / windows.y;
    let p = id.y % windows.y;
    let q = id.x;
    var noisy = window(false, c, p, q);
    var rough = window(true, c, p, q);
    let area = windows.x * windows.y;
    for (var k = 0u; k < 16u; k++) {
        let at = (c * 16u + k) * area + p * windows.x + q;
        result[at] = noisy[k];
        spare[at] = rough[k];
    }
}

// The windows from `n - win / 2` to `n + win / 2` that exist, of `count`.
fn reach(n: u32, count: u32) -> vec2<u32> {
    let half = level.win / 2u;
    return vec2(max(n, half) - half, min(n + half, count - 1u));
}

// BGPP, second step: along each row of windows, the sum of (noisy - pilot)^2 over the window
// of `win` around each coefficient. `source` and `other` are the noisy and pilot coefficients.
@compute @workgroup_size(8, 8)
fn across(@builtin(global_invocation_id) id: vec3<u32>) {
    let windows = windows();
    if id.x >= windows.x || id.y >= windows.y * 64u { return; }
    let row = id.y * windows.x;
    let span = reach(id.x, windows.x);
    var sum = 0.0;
    for (var q = span.x; q <= span.y; q++) {
        let d = source[row + q] - other[row + q];
        sum += d * d;
    }
    result[row + id.x] = sum;
}

// BGPP, last step: down each column, the mean of those sums is the noise power v seen against
// the pilot. The Wiener gain p^2 / (p^2 + v), nudged by the head's logit, shrinks the noisy
// coefficient in `result` in place. `source` is the sums along the rows, `other` the pilot's
// coefficients.
@compute @workgroup_size(8, 8)
fn wiener(@builtin(global_invocation_id) id: vec3<u32>) {
    let windows = windows();
    if id.x >= windows.x || id.y >= windows.y * 64u { return; }
    let channel = id.y / windows.y;
    let p = id.y % windows.y;
    let q = id.x;
    shrink(id.y * windows.x + q, channel, p, q, seen(channel, p, q), 0.0);
}

// The noise power seen against the pilot: down the column, the mean of the sums along the rows
// in `source`.
fn seen(channel: u32, p: u32, q: u32) -> f32 {
    let windows = windows();
    let rows = reach(p, windows.y);
    let columns = reach(q, windows.x);
    var sum = 0.0;
    for (var r = rows.x; r <= rows.y; r++) {
        sum += source[(channel * windows.y + r) * windows.x + q];
    }
    return sum / f32((rows.y - rows.x + 1u) * (columns.y - columns.x + 1u));
}

// The Wiener gain p^2 / (p^2 + v), nudged by the head's logit and by `extra`, on the noisy
// coefficient at `at` in `result`. `other` holds the pilot's coefficients.
fn shrink(at: u32, channel: u32, p: u32, q: u32, v: f32, extra: f32) {
    let power = other[at] * other[at];
    let gain = clamp(power / (power + v + 1e-6), 1e-4, 1.0 - 1e-4);
    // sigmoid(logit(gain) + nudge), without the logit.
    let nudge = nudges[channel * level.width * level.height + gain_at(p, q)] + extra;
    result[at] *= gain / (gain + (1.0 - gain) * exp(-nudge));
}

// BGPP with noise from the model, instead of `across` and `wiener`.
@compute @workgroup_size(8, 8)
fn known(@builtin(global_invocation_id) id: vec3<u32>) {
    let windows = windows();
    if id.x >= windows.x || id.y >= windows.y * 64u { return; }
    let channel = id.y / windows.y;
    let p = id.y % windows.y;
    let q = id.x;
    shrink(id.y * windows.x + q, channel, p, q, modelled(channel, p, q), 0.0);
}

// BGPP with noise from the model and the mix, after `across`: the gain takes v from the model,
// and its logit also gets mix * log(v seen against the pilot / v from the model), a learned
// weight per band and coefficient. `source` is the sums along the rows, as for `wiener`.
@compute @workgroup_size(8, 8)
fn mixed(@builtin(global_invocation_id) id: vec3<u32>) {
    let windows = windows();
    if id.x >= windows.x || id.y >= windows.y * 64u { return; }
    let channel = id.y / windows.y;
    let p = id.y % windows.y;
    let q = id.x;
    let k = channel % 16u;
    let model = modelled(channel, p, q);
    let extra = level.mix[k / 4u][k % 4u] * log((seen(channel, p, q) + 1e-6) / (model + 1e-6));
    shrink(id.y * windows.x + q, channel, p, q, model, extra);
}

// The noise power from the model of a coefficient: the noise variance of the band's pixels in
// `variance`, as the mean over the 4x4 window with the nearest pixel past the edges, times the
// gain of this coefficient.
fn modelled(channel: u32, p: u32, q: u32) -> f32 {
    let c = channel / 16u;
    let k = channel % 16u;
    var sum = 0.0;
    for (var a = 0u; a < 4u; a++) {
        let row = u32(clamp(i32(p + a) - 3, 0, i32(level.height) - 1));
        let start = (c * level.height + row) * level.width;
        for (var b = 0u; b < 4u; b++) {
            sum += variance[start + u32(clamp(i32(q + b) - 3, 0, i32(level.width) - 1))];
        }
    }
    return sum / 16.0 * level.gain[k / 4u][k % 4u];
}

// The band back from its shrunk coefficients, the average of the 16 windows over each pixel,
// with the coarser level, already rebuilt, brought up and added.
@compute @workgroup_size(8, 8)
fn rebuild(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id, level.height * 4u) { return; }
    let c = id.y / level.height;
    let y = id.y % level.height;
    let x = id.x;
    let windows = vec2(level.width + 3u, level.height + 3u);
    let area = windows.x * windows.y;
    var sum = 0.0;
    for (var u = 0u; u < 4u; u++) {
        for (var v = 0u; v < 4u; v++) {
            let start = (c * 16u + u * 4u + v) * area;
            // The window at (p, q) = (y + a, x + b) has this pixel at (3 - a, 3 - b).
            for (var a = 0u; a < 4u; a++) {
                var across = 0.0;
                let row = start + (y + a) * windows.x + x;
                for (var b = 0u; b < 4u; b++) {
                    across += DCT[v * 4u + 3u - b] * source[row + b];
                }
                sum += DCT[u * 4u + 3u - a] * across;
            }
        }
    }
    result[(c * level.height + y) * level.width + x] = sum / 16.0 + up(c, x, y);
}
