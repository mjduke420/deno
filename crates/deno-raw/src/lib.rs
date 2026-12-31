//! Reads RAW files: the sensor's values, how to turn them into colour, and what the camera
//! noted about the shot.
//!
//! `profile.npz` was fitted to photos decoded by LibRaw, so this scales and colours them the
//! way LibRaw does. Doing it differently would shift the brightness of every photo.

mod cameras;
mod color;
mod decode;
mod demosaic;
mod image;
mod shot;

pub use decode::{Bayer, Error, Metadata, RawPhoto, Turn, read};
pub use demosaic::Demosaicer;
pub use image::Image;
pub use shot::{Picture, Shot, jpeg, preview, shot};
