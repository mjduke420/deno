//! Denoising a photo before it is demosaiced: the network on the card, its result kept on disk,
//! and blended with the photo by the amount the edits say.

use std::path::Path;
use std::sync::LazyLock;

use deno_denoise::{Denoiser, Noise};
use deno_gpu::Gpu;
use deno_raw::{RawPhoto, Sensor};
use sha2::{Digest, Sha256};

use crate::Error;
use crate::cache::{self, Made};

/// How the denoiser cuts a photo into tiles. Bump it when the tiling changes, so that results
/// made the old way are made again.
const TILING: &[u8] =
    b"tiling 4: halo, border and tiles grow with the levels, tiles on the grid of whole levels";

/// Names the weights and the tiling in the cache files, so that new weights make new results.
static WEIGHTS: LazyLock<[u8; 32]> = LazyLock::new(|| {
    Sha256::new()
        .chain_update(deno_denoise::DEFAULT_WEIGHTS)
        .chain_update(TILING)
        .finalize()
        .into()
});

/// The photo's packed sensor values at full strength (see `Sensor::packed`), from `cache` if
/// it holds them, else from the network, then kept in `cache` (see
/// `deno_core::denoised::path_for`). The window uses this with its own card.
pub fn full_strength(
    gpu: &Gpu,
    denoiser: &Denoiser,
    sensor: &Sensor,
    cache: Option<&Path>,
) -> Result<Vec<f32>, Error> {
    let made = Made {
        sensor,
        weights: *WEIGHTS,
    };
    if let Some(values) = cache.and_then(|file| cache::read(file, &made)) {
        return Ok(values);
    }
    let noise = Noise {
        a: sensor.noise.a,
        b: sensor.noise.b,
    };
    let values = denoiser.denoise_packed(
        gpu,
        &sensor.packed,
        sensor.width,
        sensor.height,
        noise,
        sensor.balance,
    )?;
    if let Some(file) = cache {
        // The photo is denoised all the same; it only takes longer next time.
        if let Err(error) = cache::write(file, &made, &values) {
            eprintln!(
                "could not keep the denoised photo in {}: {error}",
                file.display()
            );
        }
    }
    Ok(values)
}

/// `photo` with `amount` of `denoised` blended in, ready to demosaic.
pub fn blended(photo: &RawPhoto, sensor: &Sensor, denoised: &[f32], amount: f64) -> RawPhoto {
    let packed = sensor.blend(denoised, amount as f32);
    RawPhoto {
        metadata: photo.metadata.clone(),
        turn: photo.turn,
        bayer: sensor.to_bayer(&packed),
        to_prophoto: photo.to_prophoto,
        sensor: None,
    }
}
