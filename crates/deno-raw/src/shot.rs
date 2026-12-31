//! What can be had from a RAW file without developing it: the camera's notes and its preview.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

use rawler::decoders::{Decoder, RawDecodeParams};
use rawler::rawsource::RawSource;
use rayon::prelude::*;
use zune_jpeg::JpegDecoder;
use zune_jpeg::zune_core::bytestream::ZCursor;

use crate::decode::{metadata_from, turn_from};
use crate::{Error, Image, Metadata, Turn, cameras};

/// The camera's notes, and the size of the photo as the sensor lay.
#[derive(Clone, Debug, PartialEq)]
pub struct Shot {
    pub metadata: Metadata,
    pub width: usize,
    pub height: usize,
}

/// An upright 8-bit picture, row by row.
#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// Read the camera's notes.
pub fn shot(path: &Path) -> Result<Shot, Error> {
    with_decoder(path, |source, decoder| {
        let params = RawDecodeParams::default();
        // "Dummy" leaves the pixels out.
        let raw = decoder
            .raw_image(source, &params, true)
            .map_err(|error| error.to_string())?;
        let exif = decoder
            .raw_metadata(source, &params)
            .map_err(|error| error.to_string())?
            .exif;
        let known = cameras::find(&raw.clean_make, &raw.clean_model);
        let (width, height) = known.map_or((raw.width, raw.height), |camera| {
            (camera.active[2], camera.active[3])
        });
        let metadata = metadata_from(&raw, exif, decoder);
        Ok(Shot {
            metadata,
            width,
            height,
        })
    })
}

/// The preview the camera made, no larger than `size` along its longer side.
pub fn preview(path: &Path, size: usize) -> Result<Picture, Error> {
    with_decoder(path, |source, decoder| {
        let exif = decoder
            .raw_metadata(source, &RawDecodeParams::default())
            .map_err(|error| error.to_string())?
            .exif;
        let picture = match cr3_preview(source.buf()) {
            Some(file) => jpeg(file)?,
            None => largest_preview(source, decoder)?,
        };
        Ok(picture.fitted(size, turn_from(exif.orientation)))
    })
}

/// Decode a JPEG as it is, whatever its orientation tag says.
pub fn jpeg(file: &[u8]) -> Result<Picture, String> {
    let mut decoder = JpegDecoder::new(ZCursor::new(file));
    let pixels = decoder.decode().map_err(|error| error.to_string())?;
    let (width, height) = decoder.dimensions().ok_or("an empty JPEG")?;
    let rgb = if pixels.len() == width * height {
        pixels.into_iter().flat_map(|grey| [grey; 3]).collect()
    } else {
        pixels
    };
    if rgb.len() != width * height * 3 {
        return Err("a JPEG with unusual colours".into());
    }
    Ok(Picture { width, height, rgb })
}

fn with_decoder<T>(
    path: &Path,
    work: impl FnOnce(&RawSource, &dyn Decoder) -> Result<T, String>,
) -> Result<T, Error> {
    let source = RawSource::new(path).map_err(|source| Error::File {
        path: path.to_path_buf(),
        source,
    })?;
    // rawler panics on some damaged files. One bad photo must not take the application down.
    catch_unwind(AssertUnwindSafe(|| {
        let decoder = rawler::get_decoder(&source).map_err(|error| error.to_string())?;
        work(&source, decoder.as_ref())
    }))
    .unwrap_or_else(|_| Err("the file is damaged".into()))
    .map_err(|reason| Error::Unreadable {
        path: path.to_path_buf(),
        reason,
    })
}

/// The preview of 1620 x 1080 in a CR3, which rawler passes over for the full-size one. That one
/// takes ten times as long to decode.
fn cr3_preview(file: &[u8]) -> Option<&[u8]> {
    const HOLDER: [u8; 16] = [
        0xea, 0xf4, 0x2b, 0x5e, 0x1c, 0x98, 0x4b, 0x88, 0xb9, 0xfb, 0xb7, 0xdc, 0x40, 0x6e, 0x4d,
        0x16,
    ];
    let number = |at: usize| Some(u32::from_be_bytes(file.get(at..at + 4)?.try_into().ok()?));
    if file.get(4..8)? != b"ftyp" {
        return None;
    }
    let mut at = 0;
    loop {
        let size = match number(at)? {
            1 => u64::from_be_bytes(file.get(at + 8..at + 16)?.try_into().ok()?) as usize,
            size => size as usize,
        };
        if file.get(at + 4..at + 8)? == b"uuid" && file.get(at + 8..at + 24)? == HOLDER {
            // Eight bytes further a box: size, "PRVW", twelve bytes about it, length, JPEG.
            let preview = at + 32;
            if file.get(preview + 4..preview + 8)? != b"PRVW" {
                return None;
            }
            let length = number(preview + 20)? as usize;
            return file.get(preview + 24..(preview + 24).checked_add(length)?);
        }
        if size < 8 {
            return None;
        }
        at = at.checked_add(size)?;
    }
}

fn largest_preview(source: &RawSource, decoder: &dyn Decoder) -> Result<Picture, String> {
    let params = RawDecodeParams::default();
    let found = decoder
        .preview_image(source, &params)
        .map_err(|error| error.to_string())?
        .ok_or("no preview in the file")?
        .into_rgb8();
    Ok(Picture {
        width: found.width() as usize,
        height: found.height() as usize,
        rgb: found.into_raw(),
    })
}

impl Picture {
    /// Turned, and made smaller if it is larger than `size`.
    pub fn fitted(self, size: usize, turn: Turn) -> Self {
        let long = self.width.max(self.height);
        if long <= size && turn == Turn::None {
            return self;
        }
        let share = (size as f64 / long as f64).min(1.0);
        let side = |side: usize| ((side as f64 * share).round() as usize).max(1);
        let image = Image {
            width: self.width,
            height: self.height,
            pixels: self
                .rgb
                .par_chunks_exact(3)
                .map(|pixel| [0, 1, 2].map(|channel| f32::from(pixel[channel])))
                .collect(),
        }
        .reduced(side(self.width), side(self.height))
        .turned(turn);
        Self {
            width: image.width,
            height: image.height,
            rgb: image
                .pixels
                .as_flattened()
                .iter()
                .map(|value| (value + 0.5) as u8)
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_damaged_cr3_has_no_preview_rather_than_a_crash() {
        let mut file = b"\0\0\0\x10ftypcrx \0\0\0\0".to_vec();
        assert_eq!(cr3_preview(&file), None);
        file.extend([0, 0, 0, 0]);
        file.extend(b"uuid");
        assert_eq!(cr3_preview(&file), None);
        for size in [0_u32, 7, 9, u32::MAX] {
            file.truncate(16);
            file.extend(size.to_be_bytes());
            file.extend(b"free");
            assert_eq!(cr3_preview(&file), None);
        }
        assert_eq!(cr3_preview(b""), None);
    }

    #[test]
    fn pictures_are_turned_and_never_enlarged() {
        let picture = Picture {
            width: 4,
            height: 2,
            rgb: (0..24).collect(),
        };
        let small = picture.clone().fitted(2, Turn::Left);
        assert_eq!((small.width, small.height), (1, 2));
        assert_eq!(picture.clone().fitted(100, Turn::None), picture);
        assert_eq!(picture.fitted(100, Turn::Right).width, 2);
    }
}
