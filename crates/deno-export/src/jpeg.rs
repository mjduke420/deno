use deno_raw::Metadata;
use jpeg_encoder::{ColorType, Encoder, SamplingFactor};

use crate::{Error, Finished, exif};

/// The same sRGB profile the Python version embeds.
const SRGB: &[u8] = include_bytes!("srgb.icc");

/// A finished photo as a JPEG file, with what the camera noted about the shot. `quality` is
/// 1..100.
pub fn jpeg(photo: &Finished, quality: u8, metadata: &Metadata) -> Result<Vec<u8>, Error> {
    let (Ok(width), Ok(height)) = (photo.width.try_into(), photo.height.try_into()) else {
        return Err(Error::TooLarge(photo.width, photo.height));
    };
    let mut file = Vec::new();
    let mut encoder = Encoder::new(&mut file, quality.clamp(1, 100));
    // Colour at full resolution: halving it smears fine red detail.
    encoder.set_sampling_factor(SamplingFactor::R_4_4_4);
    encoder.set_optimized_huffman_tables(true);
    encoder.add_app_segment(1, exif::segment(metadata))?;
    encoder.add_icc_profile(SRGB)?;
    encoder.encode(&photo.rgb, width, height, ColorType::Rgb)?;
    Ok(file)
}
