//! Reads and renders photos from the command line, for tests and comparisons.

use std::error::Error;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use deno_raw::{Image, RawPhoto};

const USAGE: &str = "\
deno-cli info <photo>               what the file says about the shot
deno-cli half <photo> <out.png>     the undeveloped photo at half size, for a look";

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
    let result = match arguments[..] {
        ["info", photo] => info(Path::new(photo)),
        ["half", photo, out] => half(Path::new(photo), Path::new(out)),
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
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
    // Never replaces a file: a slip of the keyboard must not cost a photo.
    let file =
        std::fs::File::create_new(out).map_err(|error| format!("{}: {error}", out.display()))?;
    write_png(file, &image)
}

/// As 8-bit sRGB, colours outside it clipped.
fn write_png(file: std::fs::File, image: &Image) -> Result<(), Box<dyn Error>> {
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
    let mut encoder = png::Encoder::new(
        std::io::BufWriter::new(file),
        image.width.try_into()?,
        image.height.try_into()?,
    );
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header()?.write_image_data(&bytes)?;
    Ok(())
}
