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
    var sum: array<array<vec4<f32>, 4>, 4>; // pixel, then four channels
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
        for (var c = 0u; c < CHUNK; c++) {
            var near: array<f32, 16>;
            let base = c * AREA + local.y * 2u * PATCH + local.x * 2u;
            for (var i = 0u; i < 4u; i++) {
                for (var j = 0u; j < 4u; j++) {
                    near[i * 4u + j] = square[base + i * PATCH + j];
                }
            }
            for (var k = 0u; k < 9u; k++) {
                let at = k / 3u * 4u + k % 3u;
                for (var q = 0u; q < QUADS; q++) {
                    let tap = taps[(c * 9u + k) * QUADS + q];
                    sum[0][q] += near[at] * tap;
                    sum[1][q] += near[at + 1u] * tap;
                    sum[2][q] += near[at + 4u] * tap;
                    sum[3][q] += near[at + 5u] * tap;
                }
            }
        }
        workgroupBarrier();
    }
    for (var p = 0u; p < 4u; p++) {
        let x = corner.x + local.x * 2u + p % 2u;
        let y = corner.y + local.y * 2u + p / 2u;
        if x >= layer.width || y >= layer.height {
            continue;
        }
        for (var q = 0u; q < QUADS; q++) {
            for (var i = 0u; i < 4u; i++) {
                let o = out0 + q * 4u + i;
                if o < layer.outputs {
                    store(o, x, y, sum[p][q][i]);
                }
            }
        }
    }
}

// Which pixel and which 16 output channels a thread of a one pixel per thread kernel makes.
// Groups of channels are stacked downwards.
fn place(id: vec3<u32>) -> vec3<u32> {
    return vec3(id.x, id.y % layer.height, id.y / layer.height * OUTS);
}

fn outside(at: vec3<u32>) -> bool {
    return at.x >= layer.width || at.z >= layer.outputs;
}

// 1x1 convolution: the heads that give the gains.
@compute @workgroup_size(8, 8)
fn pointwise(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = place(id);
    if outside(at) { return; }
    let inputs = layer.first_inputs + layer.second_inputs;
    let outs = min(OUTS, layer.outputs - at.z);
    var sum: array<f32, 16>;
    for (var c = 0u; c < inputs; c++) {
        let value = input(c, at.x, at.y);
        for (var o = 0u; o < OUTS; o++) {
            if o < outs {
                sum[o] += value * weights[layer.weights + (at.z + o) * inputs + c];
            }
        }
    }
    for (var o = 0u; o < outs; o++) {
        store(at.z + o, at.x, at.y, sum[o]);
    }
}

// 2x2 transposed convolution with stride 2: each input pixel becomes four.
@compute @workgroup_size(8, 8)
fn upsample(@builtin(global_invocation_id) id: vec3<u32>) {
    let at = place(id);
    if outside(at) { return; }
    let small = vec2(layer.width / 2u, layer.height / 2u);
    let near_by = at.xy / 2u;
    let tap = (at.y % 2u) * 2u + at.x % 2u;
    let inputs = layer.first_inputs;
    let outs = min(OUTS, layer.outputs - at.z);
    var sum: array<f32, 16>;
    for (var c = 0u; c < inputs; c++) {
        let value = first[(c * small.y + near_by.y) * small.x + near_by.x];
        for (var o = 0u; o < OUTS; o++) {
            if o < outs {
                sum[o] += value * weights[layer.weights + ((c * layer.outputs + at.z + o) * 4u) + tap];
            }
        }
    }
    for (var o = 0u; o < outs; o++) {
        store(at.z + o, at.x, at.y, sum[o]);
    }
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
