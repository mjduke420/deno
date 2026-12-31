// The layers of the U-Net. Every buffer holds whole channels one after the other, each row by
// row, as PyTorch does. Weights are in PyTorch's layout too, all in one buffer.

struct Layer {
    width: u32, // of the output
    height: u32,
    first_inputs: u32, // channels read near_by `first`, then near_by `second`
    second_inputs: u32,
    outputs: u32,
    weights: u32, // where this layer's weights and bias start in `weights`
    bias: u32,
    activation: u32, // 0 none, 1 leaky ReLU, 2 sigmoid
    slope: f32,
}

@group(0) @binding(0) var<uniform> layer: Layer;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> first: array<f32>;
// The skip connection of the decoder: the same as joining it to `first` along the channels.
@group(0) @binding(3) var<storage, read> second: array<f32>;
@group(0) @binding(4) var<storage, read_write> result: array<f32>;

// Output channels each thread works out at once.
const OUTS: u32 = 16u;

fn activate(value: f32) -> f32 {
    switch layer.activation {
        case 1u: { return select(value * layer.slope, value, value >= 0.0); }
        case 2u: { return 1.0 / (1.0 + exp(-value)); }
        default: { return value; }
    }
}

// Channel `c` of the input at (x, y), where the input is the size of the output.
fn input(c: u32, x: u32, y: u32) -> f32 {
    let w = layer.width;
    let h = layer.height;
    if c < layer.first_inputs {
        return first[(c * h + y) * w + x];
    }
    return second[((c - layer.first_inputs) * h + y) * w + x];
}

fn store(o: u32, x: u32, y: u32, value: f32) {
    result[(o * layer.height + y) * layer.width + x] = activate(value + weights[layer.bias + o]);
}

// 3x3 convolution with zero padding. A workgroup makes a 16x16 square of 16 output channels;
// each thread makes 2x2 pixels of all 16. Inputs and weights go through shared memory, 8
// input channels at a time.

const SIDE: u32 = 16u;
const PATCH: u32 = 18u; // SIDE and one pixel all round
const AREA: u32 = 324u; // PATCH * PATCH
const CHUNK: u32 = 8u;
const QUADS: u32 = 4u; // OUTS / 4

var<workgroup> square: array<f32, 2592>; // CHUNK * AREA
var<workgroup> taps: array<vec4<f32>, 288>; // CHUNK * 9 * QUADS

fn padded(c: u32, x: i32, y: i32) -> f32 {
    if x < 0 || y < 0 || x >= i32(layer.width) || y >= i32(layer.height) {
        return 0.0;
    }
    return input(c, u32(x), u32(y));
}

// Four neighbours along a row of the shared square.
fn row(at: u32) -> vec4<f32> {
    return vec4(square[at], square[at + 1u], square[at + 2u], square[at + 3u]);
}

// 16 channels of one pixel, those that exist.
fn store_four(
    x: u32,
    y: u32,
    out0: u32,
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
    d: vec4<f32>,
) {
    if x >= layer.width || y >= layer.height {
        return;
    }
    let all = array(a, b, c, d);
    for (var q = 0u; q < 4u; q++) {
        for (var i = 0u; i < 4u; i++) {
            let o = out0 + q * 4u + i;
            if o < layer.outputs {
                store(o, x, y, all[q][i]);
            }
        }
    }
}

@compute @workgroup_size(8, 8)
fn conv3(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
) {
    let rows = (layer.height + SIDE - 1u) / SIDE;
    let out0 = group.y / rows * OUTS;
    let corner = vec2<u32>(group.x, group.y % rows) * SIDE;
    let origin = vec2<i32>(corner) - 1;
    let inputs = layer.first_inputs + layer.second_inputs;
    // Sums for pixel p (0 1 / 2 3) and channels 4q .. 4q + 3.
    var s00 = vec4(0.0);
    var s01 = vec4(0.0);
    var s02 = vec4(0.0);
    var s03 = vec4(0.0);
    var s10 = vec4(0.0);
    var s11 = vec4(0.0);
    var s12 = vec4(0.0);
    var s13 = vec4(0.0);
    var s20 = vec4(0.0);
    var s21 = vec4(0.0);
    var s22 = vec4(0.0);
    var s23 = vec4(0.0);
    var s30 = vec4(0.0);
    var s31 = vec4(0.0);
    var s32 = vec4(0.0);
    var s33 = vec4(0.0);
    for (var c0 = 0u; c0 < inputs; c0 += CHUNK) {
        for (var n = index; n < CHUNK * AREA; n += 64u) {
            let c = c0 + n / AREA;
            let r = n % AREA;
            var value = 0.0;
            if c < inputs {
                value = padded(c, origin.x + i32(r % PATCH), origin.y + i32(r / PATCH));
            }
            square[n] = value;
        }
        for (var n = index; n < CHUNK * 9u * OUTS; n += 64u) {
            let o = out0 + n % OUTS;
            let c = c0 + n / OUTS / 9u;
            let k = n / OUTS % 9u;
            var value = 0.0;
            if c < inputs && o < layer.outputs {
                value = weights[layer.weights + (o * inputs + c) * 9u + k];
            }
            taps[n / 4u][n % 4u] = value;
        }
        workgroupBarrier();
        // Written out in full, so that the sums stay in registers: loops over them made the
        // whole kernel twice as slow.
        for (var c = 0u; c < CHUNK; c++) {
            let base = c * AREA + local.y * 2u * PATCH + local.x * 2u;
            let r0 = row(base);
            let r1 = row(base + 1u * PATCH);
            let r2 = row(base + 2u * PATCH);
            let r3 = row(base + 3u * PATCH);
            {
                let t = c * 9u * QUADS;
                let w0 = taps[t];
                let w1 = taps[t + QUADS];
                let w2 = taps[t + 2u * QUADS];
                let w3 = taps[t + 3u * QUADS];
                let w4 = taps[t + 4u * QUADS];
                let w5 = taps[t + 5u * QUADS];
                let w6 = taps[t + 6u * QUADS];
                let w7 = taps[t + 7u * QUADS];
                let w8 = taps[t + 8u * QUADS];
                s00 += r0.x * w0 + r0.y * w1 + r0.z * w2
                    + r1.x * w3 + r1.y * w4 + r1.z * w5
                    + r2.x * w6 + r2.y * w7 + r2.z * w8;
                s10 += r0.y * w0 + r0.z * w1 + r0.w * w2
                    + r1.y * w3 + r1.z * w4 + r1.w * w5
                    + r2.y * w6 + r2.z * w7 + r2.w * w8;
                s20 += r1.x * w0 + r1.y * w1 + r1.z * w2
                    + r2.x * w3 + r2.y * w4 + r2.z * w5
                    + r3.x * w6 + r3.y * w7 + r3.z * w8;
                s30 += r1.y * w0 + r1.z * w1 + r1.w * w2
                    + r2.y * w3 + r2.z * w4 + r2.w * w5
                    + r3.y * w6 + r3.z * w7 + r3.w * w8;
            }
            {
                let t = c * 9u * QUADS + 1u;
                let w0 = taps[t];
                let w1 = taps[t + QUADS];
                let w2 = taps[t + 2u * QUADS];
                let w3 = taps[t + 3u * QUADS];
                let w4 = taps[t + 4u * QUADS];
                let w5 = taps[t + 5u * QUADS];
                let w6 = taps[t + 6u * QUADS];
                let w7 = taps[t + 7u * QUADS];
                let w8 = taps[t + 8u * QUADS];
                s01 += r0.x * w0 + r0.y * w1 + r0.z * w2
                    + r1.x * w3 + r1.y * w4 + r1.z * w5
                    + r2.x * w6 + r2.y * w7 + r2.z * w8;
                s11 += r0.y * w0 + r0.z * w1 + r0.w * w2
                    + r1.y * w3 + r1.z * w4 + r1.w * w5
                    + r2.y * w6 + r2.z * w7 + r2.w * w8;
                s21 += r1.x * w0 + r1.y * w1 + r1.z * w2
                    + r2.x * w3 + r2.y * w4 + r2.z * w5
                    + r3.x * w6 + r3.y * w7 + r3.z * w8;
                s31 += r1.y * w0 + r1.z * w1 + r1.w * w2
                    + r2.y * w3 + r2.z * w4 + r2.w * w5
                    + r3.y * w6 + r3.z * w7 + r3.w * w8;
            }
            {
                let t = c * 9u * QUADS + 2u;
                let w0 = taps[t];
                let w1 = taps[t + QUADS];
                let w2 = taps[t + 2u * QUADS];
                let w3 = taps[t + 3u * QUADS];
                let w4 = taps[t + 4u * QUADS];
                let w5 = taps[t + 5u * QUADS];
                let w6 = taps[t + 6u * QUADS];
                let w7 = taps[t + 7u * QUADS];
                let w8 = taps[t + 8u * QUADS];
                s02 += r0.x * w0 + r0.y * w1 + r0.z * w2
                    + r1.x * w3 + r1.y * w4 + r1.z * w5
                    + r2.x * w6 + r2.y * w7 + r2.z * w8;
                s12 += r0.y * w0 + r0.z * w1 + r0.w * w2
                    + r1.y * w3 + r1.z * w4 + r1.w * w5
                    + r2.y * w6 + r2.z * w7 + r2.w * w8;
                s22 += r1.x * w0 + r1.y * w1 + r1.z * w2
                    + r2.x * w3 + r2.y * w4 + r2.z * w5
                    + r3.x * w6 + r3.y * w7 + r3.z * w8;
                s32 += r1.y * w0 + r1.z * w1 + r1.w * w2
                    + r2.y * w3 + r2.z * w4 + r2.w * w5
                    + r3.y * w6 + r3.z * w7 + r3.w * w8;
            }
            {
                let t = c * 9u * QUADS + 3u;
                let w0 = taps[t];
                let w1 = taps[t + QUADS];
                let w2 = taps[t + 2u * QUADS];
                let w3 = taps[t + 3u * QUADS];
                let w4 = taps[t + 4u * QUADS];
                let w5 = taps[t + 5u * QUADS];
                let w6 = taps[t + 6u * QUADS];
                let w7 = taps[t + 7u * QUADS];
                let w8 = taps[t + 8u * QUADS];
                s03 += r0.x * w0 + r0.y * w1 + r0.z * w2
                    + r1.x * w3 + r1.y * w4 + r1.z * w5
                    + r2.x * w6 + r2.y * w7 + r2.z * w8;
                s13 += r0.y * w0 + r0.z * w1 + r0.w * w2
                    + r1.y * w3 + r1.z * w4 + r1.w * w5
                    + r2.y * w6 + r2.z * w7 + r2.w * w8;
                s23 += r1.x * w0 + r1.y * w1 + r1.z * w2
                    + r2.x * w3 + r2.y * w4 + r2.z * w5
                    + r3.x * w6 + r3.y * w7 + r3.z * w8;
                s33 += r1.y * w0 + r1.z * w1 + r1.w * w2
                    + r2.y * w3 + r2.z * w4 + r2.w * w5
                    + r3.y * w6 + r3.z * w7 + r3.w * w8;
            }
        }
        workgroupBarrier();
    }
    let x = corner.x + local.x * 2u;
    let y = corner.y + local.y * 2u;
    store_four(x + 0u, y + 0u, out0, s00, s01, s02, s03);
    store_four(x + 1u, y + 0u, out0, s10, s11, s12, s13);
    store_four(x + 0u, y + 1u, out0, s20, s21, s22, s23);
    store_four(x + 1u, y + 1u, out0, s30, s31, s32, s33);
}

// Which pixel and which 16 output channels a thread of a one pixel per thread kernel makes.
// Groups of channels are stacked downwards.
fn place(id: vec3<u32>) -> vec3<u32> {
    return vec3(id.x, id.y % layer.height, id.y / layer.height * OUTS);
}

fn outside(at: vec3<u32>) -> bool {
    return at.x >= layer.width || at.z >= layer.outputs;
}

// Weight of output `o` (one of 16 from `first_out`) for input `c`, where the weights of
// consecutive outputs are `stride` apart. Outputs past the last repeat it, and are not stored.
fn four(start: u32, first_out: u32, stride: u32) -> vec4<f32> {
    let last = layer.outputs - 1u;
    return vec4(
        weights[start + min(first_out, last) * stride],
        weights[start + min(first_out + 1u, last) * stride],
        weights[start + min(first_out + 2u, last) * stride],
        weights[start + min(first_out + 3u, last) * stride],
    );
}

fn store_all(at: vec3<u32>, sum: array<vec4<f32>, 4>) {
    for (var q = 0u; q < 4u; q++) {
        for (var i = 0u; i < 4u; i++) {
            let o = at.z + q * 4u + i;
            if o < layer.outputs {
                store(o, at.x, at.y, sum[q][i]);
            }
        }
    }
}

// 1x1 convolution: the heads that give the gains.
@compute @workgroup_size(8, 8)
fn pointwise(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = place(id);
    if outside(at) { return; }
    let inputs = layer.first_inputs + layer.second_inputs;
    var sum: array<vec4<f32>, 4>;
    for (var c = 0u; c < inputs; c++) {
        let value = input(c, at.x, at.y);
        let start = layer.weights + c;
        sum[0] += value * four(start, at.z, inputs);
        sum[1] += value * four(start, at.z + 4u, inputs);
        sum[2] += value * four(start, at.z + 8u, inputs);
        sum[3] += value * four(start, at.z + 12u, inputs);
    }
    store_all(at, sum);
}

// 2x2 transposed convolution with stride 2: each input pixel becomes four.
@compute @workgroup_size(8, 8)
fn upsample(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = place(id);
    if outside(at) { return; }
    let small = vec2(layer.width / 2u, layer.height / 2u);
    let near_by = at.xy / 2u;
    let tap = (at.y % 2u) * 2u + at.x % 2u;
    var sum: array<vec4<f32>, 4>;
    for (var c = 0u; c < layer.first_inputs; c++) {
        let value = first[(c * small.y + near_by.y) * small.x + near_by.x];
        let start = layer.weights + c * layer.outputs * 4u + tap;
        sum[0] += value * four(start, at.z, 4u);
        sum[1] += value * four(start, at.z + 4u, 4u);
        sum[2] += value * four(start, at.z + 8u, 4u);
        sum[3] += value * four(start, at.z + 12u, 4u);
    }
    store_all(at, sum);
}

// Average of each 2x2 square, every channel.
@compute @workgroup_size(8, 8)
fn pool(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= layer.width || id.y >= layer.height { return; }
    let w = layer.width * 2u;
    let h = layer.height * 2u;
    for (var c = 0u; c < layer.outputs; c++) {
        let at = (c * h + id.y * 2u) * w + id.x * 2u;
        let value = first[at] + first[at + 1u] + first[at + w] + first[at + w + 1u];
        result[(c * layer.height + id.y) * layer.width + id.x] = value * 0.25;
    }
}
