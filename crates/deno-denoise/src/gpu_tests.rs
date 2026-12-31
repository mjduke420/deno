//! Tests on the graphics card. Kept small: other programs may be using it.

use std::sync::LazyLock;
use std::time::Instant;

use deno_gpu::Gpu;

use crate::weights::{Model, encode, encode_model};
use crate::{Denoiser, Noise, Packed, Tiling};

/// One card for all tests, as in the application.
static CARD: LazyLock<(Gpu, Denoiser)> = LazyLock::new(|| {
    let gpu = Gpu::new().unwrap();
    let denoiser = Denoiser::with_default_weights(&gpu).unwrap();
    (gpu, denoiser)
});

/// The first BGP network, kept to test the BGP path.
static BGP: LazyLock<Denoiser> =
    LazyLock::new(|| Denoiser::new(&CARD.0, include_bytes!("../tests/data/bgp.weights")).unwrap());

/// BGPP with the heads of a briefly trained network, shaken (see the lab's
/// `export_bgpp_reference.py`), so that it does more than nothing.
static BGPP: LazyLock<Denoiser> =
    LazyLock::new(|| Denoiser::new(&CARD.0, include_bytes!("../tests/data/bgpp.weights")).unwrap());

/// BGPP whose Wiener gains take the noise power from the noise model (`"noise": "model"`),
/// briefly trained (the lab's `bgpp6_known`, 6 levels).
static KNOWN: LazyLock<Denoiser> = LazyLock::new(|| {
    Denoiser::new(&CARD.0, include_bytes!("../tests/data/known.weights")).unwrap()
});

/// As KNOWN, with the mix (`mix_w`) set to seeded values in -0.5..0.5, so that it moves the
/// output (by 39 DN on average on the test image). Not a trained mix net.
static MIX: LazyLock<Denoiser> =
    LazyLock::new(|| Denoiser::new(&CARD.0, include_bytes!("../tests/data/mix.weights")).unwrap());

/// What the exporter wrote: a made up noisy image and what PyTorch made of it.
struct Reference {
    width: usize,
    height: usize,
    noise: Noise,
    balance: [f32; 4],
    /// Only in the tiled one.
    tiling: Option<Tiling>,
    input: Vec<f32>,
    output: Vec<f32>,
}

fn reference(bytes: &[u8]) -> Reference {
    assert_eq!(&bytes[..4], b"BGPR");
    let length = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + length]).unwrap();
    let four = |name: &str| -> [f32; 4] {
        let values: Vec<f32> = header[name]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap() as f32)
            .collect();
        values.try_into().unwrap()
    };
    let (width, height) = (
        header["w"].as_u64().unwrap() as usize,
        header["h"].as_u64().unwrap() as usize,
    );
    let numbers: Vec<f32> = bytes[8 + length..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|four| f32::from_le_bytes(*four))
        .collect();
    let count = 4 * width * height;
    assert_eq!(numbers.len(), 2 * count);
    Reference {
        width,
        height,
        noise: Noise {
            a: four("a"),
            b: four("b"),
        },
        balance: four("wb"),
        tiling: header.get("tile").map(|tile| Tiling {
            tile: tile.as_u64().unwrap() as usize,
            halo: header["halo"].as_u64().unwrap() as usize,
            overlap: header["overlap"].as_u64().unwrap() as usize,
            border: header["border"].as_u64().unwrap() as usize,
        }),
        input: numbers[..count].to_vec(),
        output: numbers[count..].to_vec(),
    }
}

/// One tile for the whole image and no border: the network exactly as PyTorch ran it.
const WHOLE: Tiling = Tiling {
    tile: 1 << 14,
    halo: 0,
    overlap: 48,
    border: 0,
};

fn worst(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

/// The largest difference from PyTorch, and the largest change PyTorch made.
fn against(denoiser: &Denoiser, bytes: &[u8]) -> (f32, f32) {
    let gpu = &CARD.0;
    let reference = reference(bytes);
    let photo = Packed {
        values: &reference.input,
        width: reference.width,
        height: reference.height,
    };
    let tiling = reference.tiling.unwrap_or(WHOLE);
    let output = denoiser
        .denoise_with(gpu, photo, reference.noise, reference.balance, tiling)
        .unwrap();
    let difference = worst(&output, &reference.output);
    let change = worst(&reference.input, &reference.output);
    println!("largest difference from PyTorch: {difference} DN (it changes up to {change} DN)");
    (difference, change)
}

#[test]
fn matches_pytorch() {
    let (difference, change) = against(&BGP, include_bytes!("../tests/data/bgp_reference.bin"));
    assert!(change > 50.0);
    assert!(difference < 0.05, "{difference}");
}

/// Tiles, overlaps, weights and the mirrored border all as the lab's `denoise_full`.
#[test]
fn tiles_as_the_lab_does() {
    let (difference, change) = against(
        &BGP,
        include_bytes!("../tests/data/bgp_tiled_reference.bin"),
    );
    assert!(change > 50.0);
    assert!(difference < 0.05, "{difference}");
}

/// The network deno ships, on a made up image, against PyTorch.
#[test]
fn the_shipped_network_matches_pytorch() {
    let bytes = include_bytes!("../tests/data/shipped_reference.bin");
    let (difference, change) = against(&CARD.1, bytes);
    assert!(change > 50.0);
    // With 6 levels (an earlier shipped network) the coarsest band of this 192 x 128 image is
    // 3 x 2 pixels and f32 rounding shows most at the image's corner (0.11 DN where it changes 1300;
    // the mean is under 0.001 DN). Photos are mirrored out 32 pixels first, so their corners
    // are never the network's.
    assert!(difference < 0.2, "{difference}");
    // Away from the corners it must still match closely (0.0034 DN 16 pixels in).
    let (inside, _) = inside(&CARD.1, bytes, 8);
    assert!(inside < 0.02, "{inside}");
}

/// The largest and the mean difference from PyTorch on the whole image, `margin` pixels in from
/// its edges.
fn inside(denoiser: &Denoiser, bytes: &[u8], margin: usize) -> (f32, f32) {
    let reference = reference(bytes);
    let photo = Packed {
        values: &reference.input,
        width: reference.width,
        height: reference.height,
    };
    let output = denoiser
        .denoise_with(&CARD.0, photo, reference.noise, reference.balance, WHOLE)
        .unwrap();
    let (w, h) = (reference.width, reference.height);
    let differences: Vec<f32> = (0..output.len())
        .filter(|n| {
            let (x, y) = (n % w, n / w % h);
            (margin..w - margin).contains(&x) && (margin..h - margin).contains(&y)
        })
        .map(|n| (output[n] - reference.output[n]).abs())
        .collect();
    let largest = differences.iter().copied().fold(0.0, f32::max);
    let mean = differences.iter().sum::<f32>() / differences.len() as f32;
    println!("{margin} pixels in: largest {largest} DN, mean {mean} DN");
    (largest, mean)
}

#[test]
fn bgpp_matches_pytorch() {
    let (difference, change) = against(&BGPP, include_bytes!("../tests/data/bgpp_reference.bin"));
    assert!(change > 50.0);
    assert!(difference < 0.05, "{difference}");
}

/// Noise power from the noise model. 6 levels on a 192 x 128 image, so the corners may be off
/// by about 0.1 DN, as for the shipped network.
#[test]
fn known_noise_matches_pytorch() {
    let bytes = include_bytes!("../tests/data/known_reference.bin");
    let (difference, change) = against(&KNOWN, bytes);
    assert!(change > 50.0);
    assert!(difference < 0.2, "{difference}");
    let (largest, mean) = inside(&KNOWN, bytes, 0);
    assert!(largest < 0.2 && mean < 0.002, "{largest} {mean}");
    let (largest, _) = inside(&KNOWN, bytes, 16);
    assert!(largest < 0.02, "{largest}");
}

/// Noise power from the model with the mix: as for noise from the model alone.
#[test]
fn mix_matches_pytorch() {
    let bytes = include_bytes!("../tests/data/mix_reference.bin");
    let (difference, change) = against(&MIX, bytes);
    assert!(change > 50.0);
    assert!(difference < 0.2, "{difference}");
    // The log of the ratio of the two noise powers carries float rounding a little further than
    // noise from the model alone (mean 0.004 DN here against 0.0006), next to a 39 DN effect.
    let (largest, mean) = inside(&MIX, bytes, 0);
    assert!(largest < 0.2 && mean < 0.01, "{largest} {mean}");
    let (largest, mean) = inside(&MIX, bytes, 16);
    assert!(largest < 0.1 && mean < 0.01, "{largest} {mean}");
}

#[test]
fn bgpp_tiles_as_the_lab_does() {
    let bytes = include_bytes!("../tests/data/bgpp_tiled_reference.bin");
    let (difference, change) = against(&BGPP, bytes);
    // These heads change this image only a little, so the bound is tighter.
    assert!(change > 1.0);
    assert!(difference < 0.02, "{difference}");
}

/// An untrained BGPP: its heads are zero, so the pilot is the photo and every Wiener gain is
/// all but 1.
#[test]
fn untrained_bgpp_changes_next_to_nothing() {
    let (gpu, _) = &*CARD;
    let weights = encode_model(Model::Bgpp { win: 9 }, 5, &[8, 16], |name, _| {
        if name.contains("head") { 0.0 } else { 0.01 }
    });
    let denoiser = Denoiser::new(gpu, &weights).unwrap();
    let (width, height) = (100, 70);
    let input = scene(width, height);
    let photo = Packed {
        values: &input,
        width,
        height,
    };
    let tiling = Tiling {
        tile: 64,
        halo: 0,
        overlap: 8,
        border: 32,
    };
    let output = denoiser
        .denoise_with(gpu, photo, NOISE, BALANCE, tiling)
        .unwrap();
    // The gains stop at 1 - 1e-4, and the bands reach a few thousand DN.
    let difference = worst(&output, &input);
    assert!(difference < 1.0, "{difference}");
}

/// A made up photo: gradients, edges and noise, from a fixed seed.
fn scene(width: usize, height: usize) -> Vec<f32> {
    let mut seed = 12345_u64;
    let mut noise = move || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    (0..4 * width * height)
        .map(|n| {
            let (c, x, y) = (n / (width * height), n % width, n / width % height);
            let edge = if (x / 37 + y / 23) % 2 == 0 {
                1500.0
            } else {
                0.0
            };
            let base = 600.0 + 4.0 * x as f32 + edge + 300.0 * c as f32;
            base + noise() * 2.0 * (20.0 * base + 900.0).sqrt() * 1.7
        })
        .collect()
}

const NOISE: Noise = Noise {
    a: [20.0; 4],
    b: [900.0; 4],
};
const BALANCE: [f32; 4] = [2.0, 1.0, 1.0, 1.6];

#[test]
fn gains_of_one_change_nothing() {
    let (gpu, _) = &*CARD;
    // Heads that always say keep everything: sigmoid(40) is 1 in f32.
    let weights = encode(5, &[8, 16], |name, _| {
        if name.starts_with("heads") && name.ends_with("bias") {
            40.0
        } else if name.starts_with("heads") {
            0.0
        } else {
            0.01
        }
    });
    let denoiser = Denoiser::new(gpu, &weights).unwrap();
    let (width, height) = (100, 70);
    let input = scene(width, height);
    let photo = Packed {
        values: &input,
        width,
        height,
    };
    let output = denoiser
        .denoise_with(
            gpu,
            photo,
            NOISE,
            BALANCE,
            Tiling {
                tile: 64,
                halo: 0,
                overlap: 8,
                border: 32,
            },
        )
        .unwrap();
    let difference = worst(&output, &input);
    assert!(difference < 0.01, "{difference}");
}

/// The largest and the mean difference between two tilings of the made up photo, and the
/// largest change denoising makes.
fn tilings_differ(first: Tiling, second: Tiling) -> (f32, f32, f32) {
    let (gpu, denoiser) = &*CARD;
    // Sized to the tiles, so there are a few cuts each way: 360 x 300 for tiles of 192.
    let tile = first.tile.min(second.tile);
    let (width, height) = (tile * 15 / 8, tile * 25 / 16);
    let input = scene(width, height);
    let photo = Packed {
        values: &input,
        width,
        height,
    };
    let run = |tiling| {
        denoiser
            .denoise_with(gpu, photo, NOISE, BALANCE, tiling)
            .unwrap()
    };
    let (one, two) = (run(first), run(second));
    let largest = worst(&one, &two);
    let mean = one
        .iter()
        .zip(&two)
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / one.len() as f32;
    (largest, mean, worst(&input, &two))
}

/// Small tiles with the shipped network's own halo and ramp: two steps of whole levels more
/// than the halos and ramps (tiles of 192 for 4 levels, 352 for 6).
fn small() -> Tiling {
    let (_, denoiser) = &*CARD;
    let tiling = denoiser.tiling();
    let whole = 1 << denoiser.levels();
    Tiling {
        tile: 2 * (tiling.halo + tiling.overlap + whole),
        ..tiling
    }
}

/// Tiled against one tile for the whole photo. The noise here is about 250 DN. Without a halo
/// they differ by about 25 DN next to the cuts (and by up to 80 DN when tiles also started off
/// the grid of whole levels); the halo keeps the cuts out of what counts. What is left is at the
/// photo's own edge, where one tile and many are mirrored out a little differently.
#[test]
fn tiles_leave_no_seams() {
    let whole = Tiling {
        border: small().border,
        ..WHOLE
    };
    let (largest, mean, change) = tilings_differ(small(), whole);
    let no_halo = Tiling {
        halo: 0,
        overlap: 48,
        ..small()
    };
    let (before, _, _) = tilings_differ(no_halo, whole);
    println!(
        "tiled against whole: largest {largest} DN, mean {mean} DN, without a halo {before} DN \
         (denoising changes up to {change} DN)"
    );
    assert!(largest < BOUND && mean < 0.2, "{largest} {mean}");
    assert!(before > 3.0 * largest, "{before} {largest}");
}

/// Two grids whose cuts fall in different places agree as closely.
#[test]
fn two_tile_grids_agree() {
    let small = small();
    let whole = 1 << CARD.1.levels();
    let other = Tiling {
        tile: small.tile + whole,
        ..small
    };
    let (largest, mean, _) = tilings_differ(small, other);
    println!(
        "tiles of {} against {}: largest {largest} DN, mean {mean} DN",
        small.tile, other.tile
    );
    assert!(largest < BOUND && mean < 0.2, "{largest} {mean}");
}

/// How far two tilings may differ on the made up photo, in DN.
const BOUND: f32 = 8.0;

#[test]
fn bad_input_is_an_error() {
    let (gpu, denoiser) = &*CARD;
    let values = vec![100.0; 4 * 8 * 8];
    let run = |width, noise, balance| {
        denoiser
            .denoise_packed(gpu, &values, width, 8, noise, balance)
            .unwrap_err()
            .to_string()
    };
    assert!(run(9, NOISE, BALANCE).contains("as many values"));
    let negative = Noise {
        a: [0.0; 4],
        ..NOISE
    };
    assert!(run(8, negative, BALANCE).contains("noise"));
    assert!(run(8, NOISE, [1.0, f32::NAN, 1.0, 1.0]).contains("white balance"));
    assert!(Denoiser::new(gpu, b"nonsense").is_err());
    // A step between tiles of less than the network's whole levels.
    let photo = Packed {
        values: &values,
        width: 8,
        height: 8,
    };
    let tiling = Tiling {
        tile: 64,
        halo: 24,
        overlap: 7,
        border: 32,
    };
    let error = denoiser
        .denoise_with(gpu, photo, NOISE, BALANCE, tiling)
        .unwrap_err();
    assert!(error.to_string().contains("too small"), "{error}");
}

/// A 24 megapixel photo. Run by hand: cargo test --release -p deno-denoise -- --ignored --nocapture
#[test]
#[ignore]
fn time_24_megapixels() {
    time(&CARD.1, "bgp");
}

/// The same with BGPP.
#[test]
#[ignore]
fn time_24_megapixels_bgpp() {
    time(&BGPP, "bgpp");
}

fn time(denoiser: &Denoiser, model: &str) {
    let gpu = &CARD.0;
    println!("{model}");
    let (width, height) = (3000, 2000);
    let input = scene(width, height);
    for run in 0..3 {
        let start = Instant::now();
        let output = denoiser
            .denoise_packed(gpu, &input, width, height, NOISE, BALANCE)
            .unwrap();
        println!("run {run}: {:.2} s", start.elapsed().as_secs_f64());
        assert_eq!(output.len(), input.len());
    }
}
