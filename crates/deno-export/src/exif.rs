//! Writes the camera's notes about a shot the way JPEG files carry them: a small TIFF file.

use deno_raw::Metadata;

/// A tag's number, type, count and bytes.
struct Tag {
    number: u16,
    kind: u16,
    count: u32,
    bytes: Vec<u8>,
}

const SHORT: u16 = 3;
const LONG: u16 = 4;
const RATIONAL: u16 = 5;
const UNDEFINED: u16 = 7;

fn text(number: u16, value: &str) -> Tag {
    let mut bytes: Vec<u8> = value.bytes().filter(|byte| *byte != 0).collect();
    bytes.push(0);
    Tag {
        number,
        kind: 2,
        count: bytes.len() as u32,
        bytes,
    }
}

fn short(number: u16, value: u16) -> Tag {
    Tag {
        number,
        kind: SHORT,
        count: 1,
        bytes: value.to_le_bytes().into(),
    }
}

fn long(number: u16, value: u32) -> Tag {
    Tag {
        number,
        kind: LONG,
        count: 1,
        bytes: value.to_le_bytes().into(),
    }
}

fn rational(number: u16, value: f64) -> Tag {
    // Short exposures as cameras write them: 1/320, not 3125/1000000.
    let (over, under) = if value < 0.3 && ((1.0 / value).round() * value - 1.0).abs() < 1e-3 {
        (1, (1.0 / value).round() as u32)
    } else {
        ((value * 10_000.0).round() as u32, 10_000)
    };
    Tag {
        number,
        kind: RATIONAL,
        count: 1,
        bytes: [over.to_le_bytes(), under.to_le_bytes()].concat(),
    }
}

/// The contents of a JPEG's APP1 segment.
pub(crate) fn segment(metadata: &Metadata) -> Vec<u8> {
    let mut shot = vec![Tag {
        number: 0x9000,
        kind: UNDEFINED,
        count: 4,
        bytes: b"0232".to_vec(),
    }];
    shot.extend(metadata.shutter_speed.map(|value| rational(0x829a, value)));
    shot.extend(metadata.aperture.map(|value| rational(0x829d, value)));
    if let Some(iso) = metadata.iso {
        // The usual field stops at 65535; what the camera was set to goes in a longer one.
        shot.push(short(0x8827, iso.min(65535.0) as u16));
        shot.push(short(0x8830, 2));
        shot.push(long(0x8832, iso as u32));
    }
    shot.extend(
        metadata
            .captured_at
            .as_deref()
            .map(|time| text(0x9003, time)),
    );
    shot.extend(
        metadata
            .focal_length_mm
            .map(|value| rational(0x920a, value)),
    );
    shot.extend(
        metadata
            .lens_model
            .as_deref()
            .map(|name| text(0xa434, name)),
    );

    let mut camera = vec![
        text(0x010f, &metadata.camera_make),
        text(0x0110, &metadata.camera_model),
        short(0x0112, 1), // the pixels are already upright
        text(0x0131, "deno"),
        long(0x8769, 0), // where the shot's own list starts, filled in below
    ];
    camera.extend(
        metadata
            .captured_at
            .as_deref()
            .map(|time| text(0x0132, time)),
    );

    const HEADER: &[u8] = b"II*\0\x08\0\0\0";
    let shot_at = HEADER.len() + list(&mut camera, HEADER.len()).len();
    if let Some(pointer) = camera.iter_mut().find(|tag| tag.number == 0x8769) {
        pointer.bytes = (shot_at as u32).to_le_bytes().into();
    }
    let camera = list(&mut camera, HEADER.len());
    let shot = list(&mut shot, shot_at);
    [b"Exif\0\0", HEADER, &camera, &shot].concat()
}

/// A list of tags that starts `at` bytes into the file, followed by the values too long to fit
/// in it.
fn list(tags: &mut [Tag], at: usize) -> Vec<u8> {
    tags.sort_by_key(|tag| tag.number);
    let mut entries = (tags.len() as u16).to_le_bytes().to_vec();
    let values_at = at + 2 + tags.len() * 12 + 4;
    let mut values = Vec::new();
    for tag in tags {
        entries.extend(tag.number.to_le_bytes());
        entries.extend(tag.kind.to_le_bytes());
        entries.extend(tag.count.to_le_bytes());
        let mut bytes = tag.bytes.clone();
        if bytes.len() <= 4 {
            bytes.resize(4, 0);
            entries.extend(bytes);
        } else {
            entries.extend(((values_at + values.len()) as u32).to_le_bytes());
            bytes.resize(bytes.len().next_multiple_of(2), 0);
            values.extend(bytes);
        }
    }
    entries.extend([0; 4]); // no list after this one
    entries.extend(values);
    entries
}
