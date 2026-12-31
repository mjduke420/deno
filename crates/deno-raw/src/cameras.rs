//! Where LibRaw's numbers for a camera differ from rawler's.

pub(crate) struct Camera {
    make: &'static str,
    model: &'static str,
    /// The brightest value the sensor can report.
    pub white: f32,
    /// Left, top, width and height of the part of the sensor that sees light.
    pub active: [usize; 4],
}

const CAMERAS: [Camera; 1] = [Camera {
    make: "Canon",
    model: "EOS R8",
    // rawler reads 12735 from the file: where highlights stop being linear, not the limit.
    white: 16383.0,
    active: [154, 96, 6022, 4024],
}];

pub(crate) fn find(make: &str, model: &str) -> Option<&'static Camera> {
    CAMERAS
        .iter()
        .find(|camera| camera.make == make && camera.model == model)
}
