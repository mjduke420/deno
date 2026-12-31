//! Denoised sensor values on disk, so that the network runs once per photo.
//!
//! What is kept is the full strength result, before blending and clipping, so the amount can
//! change without running the network again.
//!
//! The file, all numbers little endian:
//!
//! | Bytes | What |
//! |---|---|
//! | 8 | `DENOISED` |
//! | 4 | format version, u32, now 1 |
//! | 4, 4 | width and height of each channel, u32 |
//! | 32 | SHA-256 of the weights file that made it |
//! | 16, 16, 16 | the noise `a`, `b` and the white balance it was made with, 4 x f32 each |
//! | 2 per value | the packed values R, G1, G2, B, channel after channel, row by row, as f16 |
//!
//! f16 keeps 11 bits: steps of 8 DN near the top of a 14-bit sensor, far finer than the noise
//! there, and finer still in the shadows. A file whose header does not match the photo, the
//! weights or the noise is not used, and is made again.

use std::io::Write;
use std::path::Path;
use std::time::SystemTime;

use deno_raw::Sensor;
use half::f16;

const MAGIC: &[u8; 8] = b"DENOISED";
const VERSION: u32 = 1;
const HEADER: usize = 8 + 4 + 4 + 4 + 32 + 3 * 16;

/// How much the folder may hold, about 400 photos of 24 megapixels.
const LIMIT: u64 = 20_000_000_000;

/// What a denoised result depends on besides the photo's file, which names the cache file.
pub struct Made<'a> {
    pub sensor: &'a Sensor,
    pub weights: [u8; 32],
}

impl Made<'_> {
    fn header(&self) -> Vec<u8> {
        let sensor = self.sensor;
        let mut header = Vec::with_capacity(HEADER);
        header.extend_from_slice(MAGIC);
        header.extend_from_slice(&VERSION.to_le_bytes());
        for side in [sensor.width, sensor.height] {
            header.extend_from_slice(&(side as u32).to_le_bytes());
        }
        header.extend_from_slice(&self.weights);
        for numbers in [sensor.noise.a, sensor.noise.b, sensor.balance] {
            for number in numbers {
                header.extend_from_slice(&number.to_le_bytes());
            }
        }
        header
    }
}

/// The values in `file`, if it holds them for this photo as `made` says.
pub fn read(file: &Path, made: &Made) -> Option<Vec<f32>> {
    let bytes = std::fs::read(file).ok()?;
    let (header, values) = bytes.split_at_checked(HEADER)?;
    if header != made.header() || values.len() != made.sensor.packed.len() * 2 {
        return None;
    }
    // So that the photos used last are kept longest. Without it the file only goes sooner.
    let _ = std::fs::File::open(file).and_then(|file| file.set_modified(SystemTime::now()));
    Some(
        values
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| f16::from_le_bytes(*pair).to_f32())
            .collect(),
    )
}

/// Keeps `values` in `file`, making its folder if need be. Written beside it first and then
/// moved, so a file is never half there.
pub fn write(file: &Path, made: &Made, values: &[f32]) -> std::io::Result<()> {
    if let Some(folder) = file.parent() {
        std::fs::create_dir_all(folder)?;
    }
    let mut bytes = made.header();
    bytes.reserve(values.len() * 2);
    for value in values {
        bytes.extend_from_slice(&f16::from_f32(*value).to_le_bytes());
    }
    let part = file.with_extension("part");
    let mut out = std::fs::File::create(&part)?;
    out.write_all(&bytes)?;
    out.sync_all()?;
    std::fs::rename(&part, file)?;
    if let Some(folder) = file.parent() {
        prune(folder, file, LIMIT);
    }
    Ok(())
}

/// Removes the results used longest ago until those left fit in `limit` bytes. Never `keep`, and
/// nothing that isn't a denoised result. What can't be removed is left for the next time.
fn prune(folder: &Path, keep: &Path, limit: u64) {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return;
    };
    let mut results: Vec<_> = entries
        .flatten()
        .filter(|entry| entry.path().extension() == keep.extension())
        .filter_map(|entry| {
            let about = entry.metadata().ok().filter(|about| about.is_file())?;
            Some((about.modified().ok()?, about.len(), entry.path()))
        })
        .collect();
    results.sort();
    let mut total: u64 = results.iter().map(|(_, size, _)| size).sum();
    for (_, size, path) in results {
        if total <= limit {
            return;
        }
        if path != keep && std::fs::remove_file(&path).is_ok() {
            total -= size;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deno_raw::Noise;

    fn sensor() -> Sensor {
        Sensor {
            width: 3,
            height: 2,
            packed: vec![0.0; 24],
            gains: [1.0; 4],
            balance: [2.0, 1.0, 1.0, 1.5],
            noise: Noise {
                a: [1.0, 1.1, 1.2, 1.3],
                b: [4.0; 4],
                measured: true,
            },
        }
    }

    #[test]
    fn values_come_back_to_within_f16() {
        let folder = tempfile::tempdir().unwrap();
        let file = folder.path().join("denoise").join("a.denoised");
        let sensor = sensor();
        let made = Made {
            sensor: &sensor,
            weights: [7; 32],
        };
        let values: Vec<f32> = (0..24).map(|n| n as f32 * 700.3 - 40.25).collect();
        write(&file, &made, &values).unwrap();
        assert_eq!(std::fs::metadata(&file).unwrap().len(), 148);
        let back = read(&file, &made).unwrap();
        for (value, back) in values.iter().zip(&back) {
            assert!(
                (value - back).abs() <= value.abs() / 1024.0,
                "{value} {back}"
            );
        }
        assert!(!file.with_extension("part").exists());
    }

    #[test]
    fn the_results_used_longest_ago_make_room() {
        use std::time::Duration;
        let folder = tempfile::tempdir().unwrap();
        let path = |name: &str| folder.path().join(name);
        let old = |name: &str, hours: u64| {
            std::fs::write(path(name), [0; 100]).unwrap();
            let when = SystemTime::now() - Duration::from_secs(hours * 3600);
            let file = std::fs::File::open(path(name)).unwrap();
            file.set_modified(when).unwrap();
        };
        old("new.denoised", 9);
        old("oldest.denoised", 8);
        old("older.denoised", 7);
        old("recent.denoised", 1);
        old("not-ours.png", 99);
        prune(folder.path(), &path("new.denoised"), 200);
        for (name, stays) in [
            ("new.denoised", true),
            ("oldest.denoised", false),
            ("older.denoised", false),
            ("recent.denoised", true),
            ("not-ours.png", true),
        ] {
            assert_eq!(path(name).exists(), stays, "{name}");
        }
    }

    #[test]
    fn using_a_result_counts() {
        let folder = tempfile::tempdir().unwrap();
        let file = folder.path().join("a.denoised");
        let sensor = sensor();
        let made = Made {
            sensor: &sensor,
            weights: [7; 32],
        };
        write(&file, &made, &[1.0; 24]).unwrap();
        let long_ago = SystemTime::UNIX_EPOCH;
        let handle = std::fs::File::open(&file).unwrap();
        handle.set_modified(long_ago).unwrap();
        read(&file, &made).unwrap();
        assert!(std::fs::metadata(&file).unwrap().modified().unwrap() > long_ago);
    }

    #[test]
    fn a_file_from_other_weights_noise_or_size_is_not_used() {
        let folder = tempfile::tempdir().unwrap();
        let file = folder.path().join("a.denoised");
        let sensor = sensor();
        let made = Made {
            sensor: &sensor,
            weights: [7; 32],
        };
        write(&file, &made, &[1.0; 24]).unwrap();
        let other_weights = Made {
            weights: [8; 32],
            ..made
        };
        assert!(read(&file, &other_weights).is_none());
        let mut noisier = sensor.clone();
        noisier.noise.b[2] = 5.0;
        let other_noise = Made {
            sensor: &noisier,
            weights: [7; 32],
        };
        assert!(read(&file, &other_noise).is_none());
        let mut wider = sensor.clone();
        (wider.width, wider.packed) = (6, vec![0.0; 48]);
        let other_size = Made {
            sensor: &wider,
            weights: [7; 32],
        };
        assert!(read(&file, &other_size).is_none());
        // Cut short.
        let bytes = std::fs::read(&file).unwrap();
        std::fs::write(&file, &bytes[..bytes.len() - 2]).unwrap();
        let made = Made {
            sensor: &sensor,
            weights: [7; 32],
        };
        assert!(read(&file, &made).is_none());
        assert!(read(&folder.path().join("missing"), &made).is_none());
    }
}
