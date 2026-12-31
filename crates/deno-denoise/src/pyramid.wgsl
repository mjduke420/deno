// The Laplacian pyramid of the colour image, and the overcomplete 4x4 DCT that shrinks each
// band. Four channels in every buffer.

struct Level {
    width: u32, // of the level this pass makes
    height: u32,
}

@group(0) @binding(0) var<uniform> level: Level;
@group(0) @binding(1) var<storage, read> source: array<f32>;
// The coarser level, or the gains.
@group(0) @binding(2) var<storage, read> other: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<f32>;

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

// The 16 DCT coefficients of every 4x4 window of the band `source`, the window at (p, q)
// covering pixels p - 3 .. p, each times its gain. The gains are those of the window's first
// pixel, the nearest one for windows past the right or bottom edge.
@compute @workgroup_size(8, 8)
fn coefficients(@builtin(global_invocation_id) id: vec3<u32>) {
    let w = level.width;
    let h = level.height;
    let windows = vec2(w + 3u, h + 3u);
    if id.x >= windows.x || id.y >= windows.y * 4u { return; }
    let c = id.y / windows.y;
    let p = id.y % windows.y;
    let q = id.x;
    // Along each row first, then down the columns.
    var rows: array<f32, 16>; // i * 4 + v
    for (var i = 0u; i < 4u; i++) {
        let y = reflect(i32(p + i) - 3, h);
        var pixels: array<f32, 4>;
        for (var j = 0u; j < 4u; j++) {
            pixels[j] = source[(c * h + y) * w + reflect(i32(q + j) - 3, w)];
        }
        for (var v = 0u; v < 4u; v++) {
            rows[i * 4u + v] = DCT[v * 4u] * pixels[0] + DCT[v * 4u + 1u] * pixels[1]
                + DCT[v * 4u + 2u] * pixels[2] + DCT[v * 4u + 3u] * pixels[3];
        }
    }
    let gain_at = min(p, h - 1u) * w + min(q, w - 1u);
    let area = windows.x * windows.y;
    for (var u = 0u; u < 4u; u++) {
        for (var v = 0u; v < 4u; v++) {
            let k = u * 4u + v;
            let coefficient = DCT[u * 4u] * rows[v] + DCT[u * 4u + 1u] * rows[4u + v]
                + DCT[u * 4u + 2u] * rows[8u + v] + DCT[u * 4u + 3u] * rows[12u + v];
            let channel = c * 16u + k;
            let gain = other[channel * w * h + gain_at];
            result[channel * area + p * windows.x + q] = coefficient * gain;
        }
    }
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
