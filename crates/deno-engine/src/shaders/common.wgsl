// Where each curve starts in the buffer of curves: see curves.rs.
const REGIONS = 0u;
const SLIDERS = 512u;
const SLIDER_STEPS = 512u;
const SLIDER_TOP = 1.5;
const POINTS = 1024u;
const POINT_STEPS = 1024u;

const LUMA = vec3(0.2880402, 0.7118741, 0.0000857); // of ProPhoto

// The sRGB transfer curve, which is also how tones are spaced for every slider.
fn encode(linear: vec3<f32>) -> vec3<f32> {
    let bright = 1.055 * pow(max(linear, vec3(0.0031308)), vec3(1.0 / 2.4)) - 0.055;
    return select(bright, linear * 12.92, linear <= vec3(0.0031308));
}

fn decode(encoded: vec3<f32>) -> vec3<f32> {
    let bright = pow((max(encoded, vec3(0.04045)) + 0.055) / 1.055, vec3(2.4));
    return select(bright, encoded / 12.92, encoded <= vec3(0.04045));
}
