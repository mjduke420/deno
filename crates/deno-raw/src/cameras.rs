//! Where LibRaw's numbers for a camera differ from rawler's.

pub(crate) struct Camera {
    make: &'static str,
    model: &'static str,
    /// The brightest value the sensor can report.
    pub white: f32,
    /// Left, top, width and height of the part of the sensor that sees light.
    pub active: [usize; 4],
    /// Which of the black levels rawler reports belongs to each pixel of the filter's two by
    /// two pattern.
    pub black_order: [usize; 4],
}

const CAMERAS: [Camera; 2] = [
    Camera {
        make: "Canon",
        model: "EOS R8",
        // rawler reads 12735 from the file: where highlights stop being linear, not the limit.
        white: 16383.0,
        active: [154, 96, 6022, 4024],
        black_order: [0, 1, 2, 3],
    },
    Camera {
        make: "Olympus",
        model: "TG-5",
        white: 4095.0, // rawler: 4000
        active: [0, 0, 4014, 3016],
        // The file lists them as red, green, green, blue; the sensor has green, red, blue, green.
        black_order: [1, 0, 3, 2],
    },
];

pub(crate) fn find(make: &str, model: &str) -> Option<&'static Camera> {
    CAMERAS
        .iter()
        .find(|camera| camera.make == make && camera.model == model)
}
