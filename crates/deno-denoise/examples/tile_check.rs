//! For the lab: denoises a crop of a photo with given tiles and writes the result, to compare
//! tilings. Not part of deno.
//!
//! cargo run --release -p deno-denoise --example tile_check -- PHOTO OUT X Y WIDTH HEIGHT TILE HALO OVERLAP BORDER
//!
//! X, Y, WIDTH, HEIGHT are in packed pixels. OUT gets the crop and the result, float32 shaped
//! (2, 4, HEIGHT, WIDTH) in NumPy's format: input first. DENO_WEIGHTS=FILE uses that weights file
//! instead of the shipped one.

use std::error::Error;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use deno_denoise::{Denoiser, Noise, Packed, Tiling};
use deno_gpu::Gpu;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [photo, out, rest @ ..] = args.as_slice() else {
        return Err("usage: PHOTO OUT X Y WIDTH HEIGHT TILE HALO OVERLAP BORDER".into());
    };
    let numbers: Vec<usize> = rest.iter().map(|n| n.parse()).collect::<Result<_, _>>()?;
    let [x, y, width, height, tile, halo, overlap, border] = numbers[..] else {
        return Err("need 8 numbers".into());
    };
    let raw = deno_raw::read_for_denoise(Path::new(photo))?;
    let sensor = raw.sensor.ok_or("no sensor values")?;
    if x + width > sensor.width || y + height > sensor.height {
        return Err("the crop is outside the photo".into());
    }
    let plane = sensor.width * sensor.height;
    let mut crop = Vec::with_capacity(4 * width * height);
    for c in 0..4 {
        for row in y..y + height {
            let at = c * plane + row * sensor.width + x;
            crop.extend_from_slice(&sensor.packed[at..at + width]);
        }
    }
    println!(
        "a {:?} b {:?} balance {:?}",
        sensor.noise.a, sensor.noise.b, sensor.balance
    );
    let gpu = Gpu::new()?;
    // DENO_WEIGHTS names another weights file, to try one before it ships.
    let denoiser = match std::env::var_os("DENO_WEIGHTS") {
        Some(path) => Denoiser::new(&gpu, &std::fs::read(path)?)?,
        None => Denoiser::with_default_weights(&gpu)?,
    };
    let noise = Noise {
        a: sensor.noise.a,
        b: sensor.noise.b,
    };
    let tiling = Tiling {
        tile,
        halo,
        overlap,
        border,
    };
    let values = Packed {
        values: &crop,
        width,
        height,
    };
    let mut result = Vec::new();
    for run in 0..2 {
        let start = Instant::now();
        result = denoiser.denoise_with(&gpu, values, noise, sensor.balance, tiling)?;
        println!("run {run}: {:.3} s", start.elapsed().as_secs_f64());
    }
    let mut file = std::io::BufWriter::new(std::fs::File::create(out)?);
    let mut header =
        format!("{{'descr': '<f4', 'fortran_order': False, 'shape': (2, 4, {height}, {width}), }}");
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    file.write_all(b"\x93NUMPY\x01\x00")?;
    file.write_all(&(header.len() as u16).to_le_bytes())?;
    file.write_all(header.as_bytes())?;
    for value in crop.iter().chain(&result) {
        file.write_all(&value.to_le_bytes())?;
    }
    file.flush()?;
    Ok(())
}
