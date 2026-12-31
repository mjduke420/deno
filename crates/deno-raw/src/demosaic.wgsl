// Fills in the two colours each pixel of the sensor did not see.
//
// Ratio Corrected Demosaicing, after Luis Sanz Rodriguez. Green comes first, estimated along
// whichever of the vertical and horizontal has less going on, and scaled by how brightness
// changes from the neighbour to here. Red and blue follow from their difference to green,
// which varies far less than they do.

struct Settings {
    size: vec2<i32>,
    red: vec2<i32>, // place of red in the two by two pattern; blue is diagonally across
    place: vec3<i32>, // where the first pixel goes, and how far on each next one across and down
    to_prophoto: mat3x3<f32>,
}

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read> sensor: array<f32>;
// How much of the change around a pixel is vertical (0..1), and along the falling diagonal.
@group(0) @binding(2) var<storage, read_write> upright: array<f32>;
@group(0) @binding(3) var<storage, read_write> falling: array<f32>;
@group(0) @binding(4) var<storage, read_write> green: array<f32>;
// Blue at red pixels and red at blue ones.
@group(0) @binding(5) var<storage, read_write> opposite: array<f32>;
@group(0) @binding(6) var<storage, read_write> result: array<f32>;

const TINY = 1e-5;

// Past an edge the photo is mirrored, which keeps the colour pattern in step.
fn at(p: vec2<i32>) -> u32 {
    let last = settings.size - 1;
    let q = last - abs(last - abs(p));
    return u32(q.y * settings.size.x + q.x);
}

fn raw(p: vec2<i32>) -> f32 {
    return sensor[at(p)];
}

fn is_green(p: vec2<i32>) -> bool {
    let place = (p ^ settings.red) & vec2(1);
    return place.x != place.y;
}

fn is_red(p: vec2<i32>) -> bool {
    return all(((p ^ settings.red) & vec2(1)) == vec2(0));
}

fn outside(id: vec3<u32>) -> bool {
    return any(vec2<i32>(id.xy) >= settings.size);
}

// How busy the photo is along `step`, regardless of the pattern's own ups and downs.
fn busy(p: vec2<i32>, step: vec2<i32>) -> f32 {
    var sum = 0.0;
    for (var i = -1; i <= 1; i++) {
        let c = p + i * step;
        let high = raw(c - 3 * step) - raw(c - step) - raw(c + step) + raw(c + 3 * step)
            - 3.0 * (raw(c - 2 * step) + raw(c + 2 * step)) + 6.0 * raw(c);
        sum += high * high;
    }
    return max(sum, 1e-10);
}

@compute @workgroup_size(8, 8)
fn directions(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    let vertical = busy(p, vec2(0, 1));
    upright[at(p)] = vertical / (vertical + busy(p, vec2(1, 0)));
    let down = busy(p, vec2(1, 1));
    falling[at(p)] = down / (down + busy(p, vec2(1, -1)));
}

// A pixel's own direction or that of the four around it, whichever is more certain.
fn surer(own: f32, around: f32) -> f32 {
    return select(own, around, abs(0.5 - own) < abs(0.5 - around));
}

fn upright_near(p: vec2<i32>) -> f32 {
    return surer(upright[at(p)], 0.25 * (upright[at(p + vec2(-1, -1))] + upright[at(p + vec2(1, -1))]
        + upright[at(p + vec2(-1, 1))] + upright[at(p + vec2(1, 1))]));
}

fn falling_near(p: vec2<i32>) -> f32 {
    return surer(falling[at(p)], 0.25 * (falling[at(p + vec2(-1, -1))] + falling[at(p + vec2(1, -1))]
        + falling[at(p + vec2(-1, 1))] + falling[at(p + vec2(1, 1))]));
}

// Brightness without the colour pattern: every colour counts the same at every pixel.
fn soft(p: vec2<i32>) -> f32 {
    return raw(p)
        + 0.5 * (raw(p + vec2(0, -1)) + raw(p + vec2(0, 1)) + raw(p + vec2(-1, 0)) + raw(p + vec2(1, 0)))
        + 0.25 * (raw(p + vec2(-1, -1)) + raw(p + vec2(1, -1)) + raw(p + vec2(-1, 1)) + raw(p + vec2(1, 1)));
}

// Green at `p` judged from the pixel one `step` away, and how far to distrust that.
fn green_from(p: vec2<i32>, step: vec2<i32>) -> vec2<f32> {
    let near = raw(p + step);
    let here = soft(p);
    let beyond = soft(p + 2 * step);
    let doubt = TINY + abs(raw(p - step) - near) + abs(raw(p) - raw(p + 2 * step))
        + abs(near - raw(p + 3 * step)) + abs(raw(p + 2 * step) - raw(p + 4 * step));
    return vec2(near * (1.0 + (here - beyond) / (TINY + here + beyond)), doubt);
}

// Two estimates from opposite sides, each weighted by the doubt about the other.
fn between(a: vec2<f32>, b: vec2<f32>) -> f32 {
    return (a.x * b.y + b.x * a.y) / (a.y + b.y);
}

@compute @workgroup_size(8, 8)
fn find_green(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    if is_green(p) {
        green[at(p)] = raw(p);
        return;
    }
    let vertical = between(green_from(p, vec2(0, -1)), green_from(p, vec2(0, 1)));
    let horizontal = between(green_from(p, vec2(-1, 0)), green_from(p, vec2(1, 0)));
    green[at(p)] = clamp(mix(vertical, horizontal, upright_near(p)), 0.0, 1.0);
}

// The other colour less green, from the diagonal neighbour that saw it.
fn opposite_from(p: vec2<i32>, step: vec2<i32>) -> vec2<f32> {
    let near = raw(p + step);
    let doubt = TINY + abs(near - raw(p - step)) + abs(near - raw(p + 3 * step))
        + abs(green[at(p)] - green[at(p + 2 * step)]);
    return vec2(near - green[at(p + step)], doubt);
}

@compute @workgroup_size(8, 8)
fn find_opposite(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    if is_green(p) { return; }
    let down = between(opposite_from(p, vec2(-1, -1)), opposite_from(p, vec2(1, 1)));
    let up = between(opposite_from(p, vec2(1, -1)), opposite_from(p, vec2(-1, 1)));
    opposite[at(p)] = clamp(green[at(p)] + mix(down, up, falling_near(p)), 0.0, 1.0);
}

// Red or blue at a pixel that isn't green.
fn known(p: vec2<i32>, red: bool) -> f32 {
    if is_red(p) == red { return raw(p); }
    return opposite[at(p)];
}

// Red or blue less green, from the pixel one `step` away from a green one.
fn beside(p: vec2<i32>, step: vec2<i32>, red: bool) -> vec2<f32> {
    let near = known(p + step, red);
    let doubt = TINY + abs(green[at(p)] - green[at(p + 2 * step)])
        + abs(near - known(p - step, red)) + abs(near - known(p + 3 * step, red));
    return vec2(near - green[at(p + step)], doubt);
}

fn at_green(p: vec2<i32>, direction: f32, red: bool) -> f32 {
    let vertical = between(beside(p, vec2(0, -1), red), beside(p, vec2(0, 1), red));
    let horizontal = between(beside(p, vec2(-1, 0), red), beside(p, vec2(1, 0), red));
    return clamp(green[at(p)] + mix(vertical, horizontal, direction), 0.0, 1.0);
}

@compute @workgroup_size(8, 8)
fn finish(@builtin(global_invocation_id) id: vec3<u32>) {
    if outside(id) { return; }
    let p = vec2<i32>(id.xy);
    var color = vec3(0.0, green[at(p)], 0.0);
    if is_green(p) {
        let direction = upright_near(p);
        color.r = at_green(p, direction, true);
        color.b = at_green(p, direction, false);
    } else {
        color.r = known(p, true);
        color.b = known(p, false);
    }
    color = clamp(settings.to_prophoto * color, vec3(0.0), vec3(1.0));
    let start = u32(settings.place.x + dot(p, settings.place.yz)) * 3u;
    result[start] = color.r;
    result[start + 1u] = color.g;
    result[start + 2u] = color.b;
}
