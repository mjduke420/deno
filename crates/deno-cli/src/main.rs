//! Reads and renders photos from the command line, for tests and comparisons.

use std::error::Error;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use deno_core::lightroom;
use deno_core::settings::EditState;
use deno_export::Renderer;
use deno_raw::{Image, RawPhoto};

const USAGE: &str = "\
deno-cli info <photo>               what the file says about the shot
deno-cli half <photo> <out.png>     the undeveloped photo at half size, for a look
deno-cli export <photo> <out.jpg> [--settings-from <jpg or xmp>] [--quality <1 to 100>]
                [--denoise <0 to 1>] [--library <folder>]
                                    the finished photo, with a Lightroom file's settings if given,
                                    denoised by the amount given, keeping the denoised photo in
                                    the library's denoise folder if given";
const DEFAULT_QUALITY: u8 = 95;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let result = match arguments[..] {
        ["info", photo] => info(Path::new(photo)),
        ["half", photo, out] => half(Path::new(photo), Path::new(out)),
        ["export", photo, out, ref options @ ..] => match ExportOptions::parse(options) {
            Some(options) => export(Path::new(photo), Path::new(out), &options),
            None => return usage(),
        },
        // For the lab, to hold against its own denoising: not in the usage.
        ["denoised-bayer", photo, out] => denoised_bayer(Path::new(photo), Path::new(out)),
        _ => return usage(),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn usage() -> ExitCode {
    eprintln!("{USAGE}");
    ExitCode::from(2)
}

struct ExportOptions<'a> {
    settings_from: Option<&'a Path>,
    quality: u8,
    denoise: Option<f64>,
    library: Option<&'a Path>,
}

impl<'a> ExportOptions<'a> {
    fn parse(options: &[&'a str]) -> Option<Self> {
        let mut found = Self {
            settings_from: None,
            quality: DEFAULT_QUALITY,
            denoise: None,
            library: None,
        };
        let (pairs, []) = options.as_chunks() else {
            return None;
        };
        for pair in pairs {
            match *pair {
                ["--settings-from", file] => found.settings_from = Some(Path::new(file)),
                ["--quality", value] => {
                    let quality = value.parse().ok();
                    found.quality = quality.filter(|quality| (1..=100).contains(quality))?;
                }
                ["--denoise", value] => {
                    let amount = value.parse().ok();
                    found.denoise = Some(amount.filter(|amount| (0.0..=1.0).contains(amount))?);
                }
                ["--library", folder] => found.library = Some(Path::new(folder)),
                _ => return None,
            }
        }
        Some(found)
    }
}

fn export(photo: &Path, out: &Path, options: &ExportOptions) -> Result<(), Box<dyn Error>> {
    if out.exists() {
        return Err(format!("{}: already exists", out.display()).into());
    }
    let raw = if options.denoise.is_some() {
        read_with(photo, deno_raw::read_for_denoise)?
    } else {
        read(photo)?
    };
    let mut edits = match options.settings_from {
        None => EditState::default(),
        Some(file) => {
            let settings = lightroom::read(file)
                .map_err(|error| format!("{}: {error}", file.display()))?
                .ok_or_else(|| format!("{}: no Lightroom settings in it", file.display()))?;
            if !settings.not_supported.is_empty() {
                println!("left out: {}", settings.not_supported.join(", "));
            }
            settings.edits_for(raw.metadata.white_balance)
        }
    };
    if let Some(amount) = options.denoise {
        edits.denoise_enabled = true;
        edits.denoise_amount = amount;
    }
    let kept = match options.library {
        Some(library) => Some(
            deno_core::denoised::path_for(library, photo)
                .map_err(|error| format!("{}: {error}", photo.display()))?,
        ),
        None => None,
    };
    let renderer = Renderer::new()?;
    let start = Instant::now();
    let finished = renderer.render_kept(&raw, &edits, kept.as_deref())?;
    println!(
        "rendered in {} ms on {}",
        start.elapsed().as_millis(),
        renderer.gpu.name
    );
    let start = Instant::now();
    let file = deno_export::jpeg(&finished, options.quality, &raw.metadata)?;
    println!(
        "made a JPEG of {} kB in {} ms",
        file.len() / 1000,
        start.elapsed().as_millis()
    );
    let mut target = create(out)?;
    target.write_all(&file)?;
    Ok(target.flush()?)
}

fn read(photo: &Path) -> Result<RawPhoto, deno_raw::Error> {
    read_with(photo, deno_raw::read)
}

fn read_with(
    photo: &Path,
    how: fn(&Path) -> Result<RawPhoto, deno_raw::Error>,
) -> Result<RawPhoto, deno_raw::Error> {
    let start = Instant::now();
    let raw = how(photo)?;
    println!("read in {} ms", start.elapsed().as_millis());
    Ok(raw)
}

/// The photo's packed sensor values denoised at full strength, as a NumPy file of float32
/// shaped (4, height, width): R, G1, G2, B in DN less black, unclipped.
fn denoised_bayer(photo: &Path, out: &Path) -> Result<(), Box<dyn Error>> {
    let raw = read_with(photo, deno_raw::read_for_denoise)?;
    let sensor = raw.sensor.as_ref().ok_or("no sensor values")?;
    let noise = &sensor.noise;
    let b_from = if noise.measured {
        "the margin"
    } else {
        "the table"
    };
    println!(
        "a {:?}, b {:?} from {b_from}, balance {:?}",
        noise.a, noise.b, sensor.balance
    );
    let mut target = create(out)?;
    let renderer = Renderer::new()?;
    let start = Instant::now();
    let values = renderer.denoised(sensor, None)?;
    println!(
        "denoised in {} ms on {}",
        start.elapsed().as_millis(),
        renderer.gpu.name
    );
    write_npy(&mut target, &values, [4, sensor.height, sensor.width])?;
    Ok(target.flush()?)
}

/// NumPy's format 1.0: a header saying type and shape, then the values.
fn write_npy(out: &mut impl Write, values: &[f32], shape: [usize; 3]) -> std::io::Result<()> {
    let [planes, height, width] = shape;
    let mut header = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({planes}, {height}, {width}), }}"
    );
    // Magic, version and length take 10 bytes; the whole header is a multiple of 64.
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    out.write_all(b"\x93NUMPY\x01\x00")?;
    out.write_all(&(header.len() as u16).to_le_bytes())?;
    out.write_all(header.as_bytes())?;
    for value in values {
        out.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

fn info(photo: &Path) -> Result<(), Box<dyn Error>> {
    let raw = read(photo)?;
    println!("{:#?}", raw.metadata);
    println!(
        "{} x {}, turn: {:?}",
        raw.bayer.width, raw.bayer.height, raw.turn
    );
    Ok(())
}

fn half(photo: &Path, out: &Path) -> Result<(), Box<dyn Error>> {
    let raw = read(photo)?;
    let start = Instant::now();
    let image = raw.half_size();
    println!("half size in {} ms", start.elapsed().as_millis());
    write_png(create(out)?, &image)
}

/// Never replaces a file: a slip of the keyboard must not cost a photo.
fn create(path: &Path) -> Result<BufWriter<File>, String> {
    let file = File::create_new(path).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(BufWriter::new(file))
}

/// As 8-bit sRGB, colours outside it clipped.
fn write_png(out: impl Write, image: &Image) -> Result<(), Box<dyn Error>> {
    const PROPHOTO_TO_SRGB: [[f32; 3]; 3] = [
        [2.0343673, -0.7275763, -0.306791],
        [-0.2288105, 1.2317439, -0.0029334],
        [-0.008565, -0.1532687, 1.1618337],
    ];
    let bytes: Vec<u8> = image
        .pixels
        .iter()
        .flat_map(|pixel| {
            PROPHOTO_TO_SRGB.map(|row| {
                let linear =
                    (row[0] * pixel[0] + row[1] * pixel[1] + row[2] * pixel[2]).clamp(0.0, 1.0);
                let encoded = if linear <= 0.0031308 {
                    linear * 12.92
                } else {
                    1.055 * linear.powf(1.0 / 2.4) - 0.055
                };
                (encoded * 255.0 + 0.5) as u8
            })
        })
        .collect();
    let mut encoder = png::Encoder::new(out, image.width.try_into()?, image.height.try_into()?);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header()?.write_image_data(&bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npy_files_have_numpys_header() {
        let mut out = Vec::new();
        write_npy(&mut out, &[1.0, -2.5], [1, 1, 2]).unwrap();
        assert_eq!(&out[..8], b"\x93NUMPY\x01\x00");
        let length = usize::from(u16::from_le_bytes([out[8], out[9]]));
        assert_eq!((10 + length) % 64, 0);
        let header = std::str::from_utf8(&out[10..10 + length]).unwrap();
        assert!(
            header.starts_with("{'descr': '<f4', 'fortran_order': False, 'shape': (1, 1, 2), }")
        );
        assert!(header.ends_with('\n'));
        assert_eq!(
            &out[10 + length..],
            [1.0_f32, -2.5].map(f32::to_le_bytes).as_flattened()
        );
    }

    #[test]
    fn denoise_takes_an_amount_from_0_to_1() {
        let options = ExportOptions::parse(&["--denoise", "0.5", "--library", "/a"]).unwrap();
        assert_eq!(options.denoise, Some(0.5));
        assert_eq!(options.library, Some(Path::new("/a")));
        assert!(ExportOptions::parse(&["--denoise", "1.5"]).is_none());
        assert!(ExportOptions::parse(&["--denoise"]).is_none());
        assert_eq!(ExportOptions::parse(&[]).unwrap().denoise, None);
    }
}
