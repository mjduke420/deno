// Mixer, vibrance, saturation, dehaze's effect on colour, and grading. In OKLab, so that
// changing a colour's hue or strength leaves its brightness alone. Needs tone.wgsl.

struct Band {
    start: f32,     // hue it sits at, in turns from the first band
    hue: f32,       // turns
    strength: f32,  // factor
    stops: f32,     // brightness
}

struct Zone {
    push: vec2<f32>, // towards its tint
    stops: f32,
}

struct Colors {
    srgb_to_lms: mat3x3<f32>,
    lms_to_lab: mat3x3<f32>,
    lab_to_lms: mat3x3<f32>,
    lms_to_srgb: mat3x3<f32>,
    bands: array<Band, 9>, // the first again at the end, one turn on
    zones: array<Zone, 4>, // shadows, midtones, highlights, everything
    first_band: f32,
    use_mixer: u32,
    vibrance: f32,
    vibrance_reach: f32,
    strength: f32, // saturation and dehaze
    middle: f32,   // between shadows and highlights
    sharpness: f32,
}

@group(0) @binding(5) var<uniform> colors: Colors;

const TURN = 6.283185307;

fn mix_bands(lab: vec3<f32>, chroma: f32) -> vec3<f32> {
    // The angle of (0, 0) is not defined, and black is exactly that.
    let angle = select(atan2(lab.z, lab.y), 0.0, all(lab.yz == vec2(0.0)));
    let place = fract(angle / TURN - colors.first_band);
    var above = 1u;
    while above < 8u && colors.bands[above].start <= place { above++; }
    let low = colors.bands[above - 1u];
    let high = colors.bands[above];
    let t = smoothstep(low.start, high.start, place);

    // Greys have no hue to speak of, only noise, so ease in with colourfulness.
    let light = lab.x * exp2(mix(low.stops, high.stops, t) * min(chroma / 0.04, 1.0));
    let turn = mix(low.hue, high.hue, t) * TURN;
    let turned = vec2(lab.y * cos(turn) - lab.z * sin(turn), lab.y * sin(turn) + lab.z * cos(turn));
    return vec3(light, turned * max(mix(low.strength, high.strength, t), 0.0));
}

fn sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}

fn grade(lab: vec3<f32>) -> vec3<f32> {
    let bright = sigmoid((lab.x - colors.middle - 0.12) * colors.sharpness);
    let dark = sigmoid((colors.middle - 0.12 - lab.x) * colors.sharpness);
    let weights = vec4(dark, max(1.0 - dark - bright, 0.0), bright, 1.0);
    let base = clamp(lab.x, 0.0, 1.0);
    let room = sqrt(base * (1.0 - base) + 1e-8) * 2.0; // none at black or white
    var tint = vec2(0.0);
    var stops = 0.0;
    for (var i = 0u; i < 4u; i++) {
        tint += colors.zones[i].push * weights[i];
        stops += colors.zones[i].stops * weights[i];
    }
    return vec3(lab.x * exp2(stops), lab.yz + tint * room);
}

fn adjust(linear: vec3<f32>) -> vec3<f32> {
    let lms = colors.srgb_to_lms * linear;
    // Wide-gamut colours can go slightly negative here.
    var lab = colors.lms_to_lab * (sign(lms) * pow(abs(lms) + 1e-9, vec3(1.0 / 3.0)));
    if colors.use_mixer != 0u {
        lab = mix_bands(lab, length(lab.yz));
    }
    let vibrance = 1.0 + colors.vibrance * exp(-length(lab.yz) / colors.vibrance_reach);
    lab = grade(vec3(lab.x, lab.yz * max(vibrance * colors.strength, 0.0)));
    let cubed = colors.lab_to_lms * lab;
    return colors.lms_to_srgb * (cubed * cubed * cubed);
}

@compute @workgroup_size(8, 8)
fn finish_with_color(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= settings.size) { return; }
    let i = index(id);
    let linear = adjust(settings.to_srgb * decode(load(i)));
    store(i, encode(clamp(linear, vec3(0.0), vec3(1.0))));
}
