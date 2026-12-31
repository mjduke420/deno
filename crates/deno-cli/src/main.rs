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
use deno_gpu::Gpu;
use deno_raw::{Demosaicer, Image, RawPhoto};

const USAGE: &str = "\
deno-cli info <photo>               what the file says about the shot
deno-cli half <photo> <out.png>     the undeveloped photo at half size, for a look
deno-cli demosaic <photo> <out.npy>  the undeveloped photo at full size, for tools/demosaic_sheet.py
deno-cli export <photo> <out.jpg> [--settings-from <jpg or xmp>] [--quality <1 to 100>]
                                    the finished photo, with a Lightroom file's settings if given";
const DEFAULT_QUALITY: u8 = 95;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let result = match arguments[..] {
        ["info", photo] => info(Path::new(photo)),
        ["half", photo, out] => half(Path::new(photo), Path::new(out)),
        ["demosaic", photo, out] => demosaic(Path::new(photo), Path::new(out)),
        ["export", photo, out, ref options @ ..] => match ExportOptions::parse(options) {
            Some(options) => export(Path::new(photo), Path::new(out), &options),
            None => return usage(),
        },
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
}

impl<'a> ExportOptions<'a> {
    fn parse(options: &[&'a str]) -> Option<Self> {
        let mut found = Self {
            settings_from: None,
            quality: DEFAULT_QUALITY,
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
    let raw = read(photo)?;
    let edits = match options.settings_from {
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
    let renderer = Renderer::new()?;
    let start = Instant::now();
    let finished = renderer.render(&raw, &edits)?;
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
    let start = Instant::now();
    let raw = deno_raw::read(photo)?;
    println!("read in {} ms", start.elapsed().as_millis());
    Ok(raw)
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

fn demosaic(photo: &Path, out: &Path) -> Result<(), Box<dyn Error>> {
    let raw = read(photo)?;
    let gpu = Gpu::new()?;
    let demosaicer = Demosaicer::new(&gpu)?;
    let start = Instant::now();
    let image = demosaicer.image(&gpu, &raw)?;
    println!(
        "full size in {} ms, copying included, on {}",
        start.elapsed().as_millis(),
        gpu.name
    );
    write_npy(create(out)?, &image)
}

/// Never replaces a file: a slip of the keyboard must not cost a photo.
fn create(path: &Path) -> Result<BufWriter<File>, String> {
    let file = File::create_new(path).map_err(|error| format!("{}: {error}", path.display()))?;
    Ok(BufWriter::new(file))
}

/// Linear ProPhoto, 16-bit, as a NumPy array.
fn write_npy(mut out: impl Write, image: &Image) -> Result<(), Box<dyn Error>> {
    let mut header = format!(
        "{{'descr': '<u2', 'fortran_order': False, 'shape': ({}, {}, 3), }}",
        image.height, image.width
    );
    // The format wants the data to start at a multiple of 64 bytes, after a line break.
    let length = (header.len() + 11).next_multiple_of(64) - 10;
    header = format!("{header:<0$}\n", length - 1);
    out.write_all(b"\x93NUMPY\x01\x00")?;
    out.write_all(&u16::try_from(header.len())?.to_le_bytes())?;
    out.write_all(header.as_bytes())?;
    let bytes: Vec<u8> = image
        .pixels
        .as_flattened()
        .iter()
        .flat_map(|value| ((value * 65535.0 + 0.5) as u16).to_le_bytes())
        .collect();
    out.write_all(&bytes)?;
    Ok(out.flush()?)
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
