//! Takes the noise out of what the sensor saw, before demosaicing, on the graphics card.
//!
//! A port of the lab's BGP network (bounded gain pyramid). It never adds detail: it splits the
//! photo into a Laplacian pyramid, cuts each band into overlapping 4x4 DCT blocks, and a small
//! U-Net says how much of each coefficient to keep, between none and all of it. The coarsest
//! level is kept as it is, so large areas cannot change colour.
//!
//! The variant BGPP also has a pilot head that makes a rough clean photo; the gains are Wiener
//! gains from the noise seen against it, nudged by the heads. The weights file says which it is.
//!
//! It works on packed Bayer: four channels (R, G1, G2, B) at half size, in sensor values with
//! the black level taken away and nothing clipped. See the README for how it is to plug into
//! decoding.

mod denoiser;
#[cfg(test)]
mod gpu_tests;
mod tiling;
mod weights;

pub use denoiser::{Denoiser, Noise, Packed};
pub use tiling::Tiling;

/// The trained network that ships with deno. Replace the file to use other weights.
pub const DEFAULT_WEIGHTS: &[u8] = include_bytes!("../weights/denoise.weights");

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("denoise weights: {0}")]
    Weights(String),
    #[error("denoise: {0}")]
    Input(String),
    #[error(transparent)]
    Gpu(#[from] deno_gpu::Error),
}
