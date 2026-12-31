//! From a RAW file and its edits to a finished JPEG.

mod cache;
mod denoise;
mod exif;
mod jpeg;

use std::path::Path;
use std::sync::OnceLock;

use deno_core::settings::EditState;
use deno_denoise::Denoiser;
use deno_engine::{Engine, Lens, Photo};
use deno_gpu::Gpu;
use deno_raw::{Demosaicer, Metadata, RawPhoto, Sensor};
use rayon::prelude::*;

pub use denoise::{blended, full_strength};
pub use jpeg::jpeg;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Card(#[from] deno_gpu::Error),
    #[error("this photo is to be denoised, but was read without what denoising needs")]
    NeedsDenoise,
    #[error(transparent)]
    Denoise(#[from] deno_denoise::Error),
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
    /// Made the first time a photo is denoised.
    denoiser: OnceLock<Denoiser>,
}

impl Renderer {
    pub fn new() -> Result<Self, Error> {
        let gpu = Gpu::new()?;
        Ok(Self {
            demosaicer: Demosaicer::new(&gpu)?,
            engine: Engine::new(&gpu)?,
            denoiser: OnceLock::new(),
            gpu,
        })
    }

    /// A photo to be denoised has to come from `deno_raw::read_for_denoise`; it is denoised
    /// each time. See `render_kept` for keeping the result.
    pub fn render(&self, photo: &RawPhoto, edits: &EditState) -> Result<Finished, Error> {
        self.render_kept(photo, edits, None)
    }

    /// As `render`, keeping the denoised photo in `kept` (see `deno_core::denoised::path_for`)
    /// and using it from there when it is already made.
    pub fn render_kept(
        &self,
        photo: &RawPhoto,
        edits: &EditState,
        kept: Option<&Path>,
    ) -> Result<Finished, Error> {
        let (width, height) = photo.size();
        let rgb = self
            .values_kept(photo, edits, kept)?
            .into_par_iter()
            .map(|value| (value * 255.0 + 0.5) as u8)
            .collect();
        Ok(Finished { width, height, rgb })
    }

    /// As `render`, but the finished sRGB values as they are, 0..1 and gamma encoded, three
    /// per pixel row by row, before they are rounded to 8 bits. For measuring renders.
    pub fn render_values(&self, photo: &RawPhoto, edits: &EditState) -> Result<Vec<f32>, Error> {
        self.values_kept(photo, edits, None)
    }

    fn values_kept(
        &self,
        photo: &RawPhoto,
        edits: &EditState,
        kept: Option<&Path>,
    ) -> Result<Vec<f32>, Error> {
        let denoised;
        let photo = if edits.denoise_enabled {
            // Better no file than a noisy one that looks finished.
            let sensor = photo.sensor.as_ref().ok_or(Error::NeedsDenoise)?;
            let full = self.denoised(sensor, kept)?;
            denoised = denoise::blended(photo, sensor, &full, edits.denoise_amount);
            &denoised
        } else {
            photo
        };
        self.develop(photo, edits)
    }

    /// The photo's packed sensor values denoised at full strength, laid out as
    /// `Sensor::packed`. From `kept` if it holds them, else kept there.
    pub fn denoised(&self, sensor: &Sensor, kept: Option<&Path>) -> Result<Vec<f32>, Error> {
        let denoiser = match self.denoiser.get() {
            Some(denoiser) => denoiser,
            None => {
                let made = Denoiser::with_default_weights(&self.gpu)?;
                self.denoiser.get_or_init(|| made)
            }
        };
        denoise::full_strength(&self.gpu, denoiser, sensor, kept)
    }

    fn develop(&self, photo: &RawPhoto, edits: &EditState) -> Result<Vec<f32>, Error> {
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
        Ok(self.gpu.read(&developed.pixels)?)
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
