//! From a RAW file and its edits to a finished JPEG.

mod exif;
mod jpeg;

use deno_core::settings::EditState;
use deno_engine::{Engine, Lens, Photo};
use deno_gpu::Gpu;
use deno_raw::{Demosaicer, Metadata, RawPhoto};
use rayon::prelude::*;

pub use jpeg::jpeg;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Card(#[from] deno_gpu::Error),
    #[error("this photo uses AI denoise, which is not in the Rust version yet")]
    NeedsDenoise,
    #[error("could not make a JPEG: {0}")]
    Jpeg(#[from] jpeg_encoder::EncodingError),
    #[error("a JPEG can't be this large: {0} x {1}")]
    TooLarge(usize, usize),
}

/// A finished photo: 8-bit sRGB, upright, row by row.
pub struct Finished {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// Renders photos at full size.
pub struct Renderer {
    pub gpu: Gpu,
    demosaicer: Demosaicer,
    engine: Engine,
}

impl Renderer {
    pub fn new() -> Result<Self, Error> {
        let gpu = Gpu::new()?;
        Ok(Self {
            demosaicer: Demosaicer::new(&gpu)?,
            engine: Engine::new(&gpu)?,
            gpu,
        })
    }

    pub fn render(&self, photo: &RawPhoto, edits: &EditState) -> Result<Finished, Error> {
        if edits.denoise_enabled {
            // Better no file than a noisy one that looks finished.
            return Err(Error::NeedsDenoise);
        }
        let (width, height) = photo.size();
        let decoded = Photo {
            width: width as u32,
            height: height as u32,
            scale: 1.0,
            pixels: self.demosaicer.run(&self.gpu, photo)?,
        };
        let lens = lens_of(&photo.metadata);
        let straight = self
            .engine
            .correct_lens(&self.gpu, &decoded, &lens, &edits.lens)?;
        drop(decoded);
        let developed = self
            .engine
            .develop(&self.gpu, &straight, &edits.tone, &edits.look)?;
        let rgb = self
            .gpu
            .read(&developed.pixels)?
            .into_par_iter()
            .map(|value| (value * 255.0 + 0.5) as u8)
            .collect();
        Ok(Finished { width, height, rgb })
    }
}

/// The lens a photo was taken with.
pub fn lens_of(metadata: &Metadata) -> Lens {
    Lens {
        model: metadata.lens_model.clone(),
        focal_length_mm: metadata.focal_length_mm,
        aperture: metadata.aperture,
    }
}
