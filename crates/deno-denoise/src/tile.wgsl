// Cuts a tile out of the photo for the network, and blends what comes back into the result.

struct Tile {
    size: vec2<u32>, // what the network works on: the tile, mirrored out to whole levels
    span: vec2<u32>, // the tile itself
    start: vec2<u32>, // of the tile in the photo with its border
    photo: vec2<u32>,
    border: u32,
    edges: u32, // 1 first column, 2 last column, 4 first row, 8 last row
    overlap: u32,
    halo: u32, // inside the tile's inner sides, seen but not counted
    a: vec4<f32>, // noise variance a * x + b, per channel
    b: vec4<f32>,
    balance: vec4<f32>, // white balance, per channel
}

@group(0) @binding(0) var<uniform> tile: Tile;
@group(0) @binding(1) var<storage, read> photo: array<f32>;
// The network's input, and the colour image the pyramid starts from.
@group(0) @binding(2) var<storage, read_write> inputs: array<f32>;
@group(0) @binding(3) var<storage, read_write> colour: array<f32>;
// The result so far, weighted, and the weights.
@group(0) @binding(4) var<storage, read_write> total: array<f32>;
@group(0) @binding(5) var<storage, read_write> weight: array<f32>;
// For BGPP: what the pilot head said, and the pilot's colour image made from it.
@group(0) @binding(6) var<storage, read> head: array<f32>;
@group(0) @binding(7) var<storage, read_write> rough: array<f32>;
// For noise from the model: the noise variance of the colour image.
@group(0) @binding(8) var<storage, read_write> variance: array<f32>;

// 1 4 6 4 1, over 16, as in pyramid.wgsl.
const BLUR = array(0.0625, 0.25, 0.375, 0.25, 0.0625);

// Luma, two chroma and the difference of the greens: orthonormal, so its inverse is its
// transpose.
const COLOUR = mat4x4<f32>(
    vec4(0.5, 0.70710677, 0.0, 0.5),
    vec4(0.5, 0.0, 0.70710677, -0.5),
    vec4(0.5, 0.0, -0.70710677, -0.5),
    vec4(0.5, -0.70710677, 0.0, 0.5),
);

// Mirrors without repeating the edge pixel, as many times as it takes.
fn mirror(n: i32, size: u32) -> u32 {
    if size == 1u { return 0u; }
    let period = 2 * (i32(size) - 1);
    let m = abs(n) % period;
    return u32(select(m, period - m, m >= i32(size)));
}

fn pixels(size: vec2<u32>) -> u32 {
    return size.x * size.y;
}

@compute @workgroup_size(8, 8)
fn prepare(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= tile.size) { return; }
    let inside = vec2(mirror(i32(id.x), tile.span.x), mirror(i32(id.y), tile.span.y));
    let bordered = vec2<i32>(tile.start + inside) - i32(tile.border);
    let at = vec2(mirror(bordered.x, tile.photo.x), mirror(bordered.y, tile.photo.y));
    let source = at.y * tile.photo.x + at.x;
    let x = vec4(
        photo[source],
        photo[source + pixels(tile.photo)],
        photo[source + 2u * pixels(tile.photo)],
        photo[source + 3u * pixels(tile.photo)],
    );
    // Generalised Anscombe: the noise comes out about 1 everywhere.
    let a = tile.a;
    let stable = 2.0 / a * sqrt(max(a * x + 0.375 * a * a + tile.b, vec4(1e-6))) / 32.0;
    let to = id.y * tile.size.x + id.x;
    let area = pixels(tile.size);
    let y = COLOUR * (x * tile.balance);
    for (var c = 0u; c < 4u; c++) {
        inputs[c * area + to] = stable[c];
        colour[c * area + to] = y[c];
    }
    inputs[4u * area + to] = log(a.x) / 4.0;
}

// The colour image at a pixel of the tile; past its edges the nearest pixel repeats.
fn colour_at(x: i32, y: i32) -> vec4<f32> {
    let at = u32(clamp(y, 0, i32(tile.size.y) - 1)) * tile.size.x
        + u32(clamp(x, 0, i32(tile.size.x) - 1));
    let area = pixels(tile.size);
    return vec4(colour[at], colour[at + area], colour[at + 2u * area], colour[at + 3u * area]);
}

// BGPP's pilot, a rough clean photo: the photo plus the pilot head times 4 times the noise there,
// as the noise model gives it for the photo blurred. Written as a colour image, as `prepare`
// writes the photo. Runs before the pyramid cuts `colour` into bands.
@compute @workgroup_size(8, 8)
fn pilot(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= tile.size) { return; }
    let x = i32(id.x);
    let y = i32(id.y);
    let photo = blurred_photo(x, y);
    let sigma = sqrt(max(tile.a * max(photo, vec4(0.0)) + tile.b, vec4(1e-6)));
    let area = pixels(tile.size);
    let at = id.y * tile.size.x + id.x;
    let nudge = vec4(head[at], head[at + area], head[at + 2u * area], head[at + 3u * area]);
    let p = colour_at(x, y) + COLOUR * (nudge * sigma * 4.0 * tile.balance);
    for (var c = 0u; c < 4u; c++) {
        rough[c * area + at] = p[c];
    }
}

// The photo blurred by 1 4 6 4 1 at a pixel of the tile, from the colour image.
fn blurred_photo(x: i32, y: i32) -> vec4<f32> {
    var blurred = vec4(0.0);
    for (var i = 0; i < 5; i++) {
        var across = vec4(0.0);
        for (var j = 0; j < 5; j++) {
            across += BLUR[j] * colour_at(x + j - 2, y + i - 2);
        }
        blurred += BLUR[i] * across;
    }
    // The blur and the colour transform commute, so the photo comes back after the blur.
    return blurred * COLOUR / tile.balance;
}

// For noise from the model: the variance of each colour channel, from a * blur(x) + b of each
// photo channel times its white balance squared. The colour channels mix the photo's with
// weights that are COLOUR's, so their variances mix with those weights squared. Runs before the
// pyramid cuts `colour` into bands.
@compute @workgroup_size(8, 8)
fn variance_of(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= tile.size) { return; }
    let photo = blurred_photo(i32(id.x), i32(id.y));
    let v = (tile.a * max(photo, vec4(0.0)) + tile.b) * tile.balance * tile.balance;
    let squared = mat4x4<f32>(
        COLOUR[0] * COLOUR[0],
        COLOUR[1] * COLOUR[1],
        COLOUR[2] * COLOUR[2],
        COLOUR[3] * COLOUR[3],
    );
    let mixed = squared * v;
    let area = pixels(tile.size);
    let at = id.y * tile.size.x + id.x;
    for (var c = 0u; c < 4u; c++) {
        variance[c * area + at] = mixed[c];
    }
}

// How much the tile counts at `n` along a side: nothing in the halo, then ramps up and down
// over the overlap, except towards the edges of the photo.
fn ramp(n: u32) -> f32 {
    return f32(min(max(n + 1u, tile.halo) - tile.halo, tile.overlap)) / f32(tile.overlap);
}

fn along(n: u32, length: u32, first: bool, last: bool) -> f32 {
    let half = length / 2u;
    if (first && n < half) || (last && n >= half) || (first && last) {
        return 1.0;
    }
    return min(ramp(n), ramp(length - 1u - n));
}

@compute @workgroup_size(8, 8)
fn blend(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= tile.span) { return; }
    let bordered = vec2<i32>(tile.start + id.xy) - i32(tile.border);
    if any(bordered < vec2(0)) || any(vec2<u32>(bordered) >= tile.photo) { return; }
    let e = tile.edges;
    let m = along(id.x, tile.span.x, (e & 1u) != 0u, (e & 2u) != 0u)
        * along(id.y, tile.span.y, (e & 4u) != 0u, (e & 8u) != 0u);
    let source = id.y * tile.size.x + id.x;
    let area = pixels(tile.size);
    let y = vec4(
        colour[source],
        colour[source + area],
        colour[source + 2u * area],
        colour[source + 3u * area],
    );
    let x = y * COLOUR / tile.balance;
    let to = u32(bordered.y) * tile.photo.x + u32(bordered.x);
    for (var c = 0u; c < 4u; c++) {
        total[c * pixels(tile.photo) + to] += x[c] * m;
    }
    weight[to] += m;
}

@compute @workgroup_size(8, 8)
fn divide(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= tile.photo) { return; }
    let at = id.y * tile.photo.x + id.x;
    let w = weight[at];
    for (var c = 0u; c < 4u; c++) {
        total[c * pixels(tile.photo) + at] /= w;
    }
}
