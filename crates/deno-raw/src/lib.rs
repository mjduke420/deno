//! Reads RAW files: the sensor's values, how to turn them into colour, and what the camera
//! noted about the shot.
//!
//! The profile was fitted to photos decoded by LibRaw, so this scales and colours them the
//! way LibRaw does. Doing it differently would shift the brightness of every photo.

mod cameras;
mod color;
mod decode;
mod demosaic;
mod image;
mod noise;
mod sensor;
mod shot;

pub use decode::{Bayer, Error, Metadata, RawPhoto, Turn, read, read_for_denoise};
pub use demosaic::Demosaicer;
pub use image::Image;
pub use sensor::{Noise, Sensor};
pub use shot::{Picture, Shot, jpeg, preview, shot};
