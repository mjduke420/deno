use std::sync::LazyLock;

use deno_core::settings::{LensSettings, LookSettings, ToneSettings};
use deno_engine::{Engine, Lens, Photo, Stage};
use deno_gpu::Gpu;

/// One card for all tests in a file, as in the application.
pub static CARD: LazyLock<(Gpu, Engine)> = LazyLock::new(|| {
    let gpu = Gpu::new().unwrap();
    let engine = Engine::new(&gpu).unwrap();
    (gpu, engine)
});

pub fn upload(width: usize, height: usize, scale: f64, values: &[f32]) -> Photo {
    Photo {
        width: width as u32,
        height: height as u32,
        scale,
        pixels: CARD.0.upload("photo", values),
    }
}

/// Linear ProPhoto in, whatever the stage gives out.
pub fn develop(stage: Stage, photo: &Photo, tone: &ToneSettings, look: &LookSettings) -> Vec<f32> {
    let (gpu, engine) = &*CARD;
    let developed = engine.develop_until(stage, gpu, photo, tone, look).unwrap();
    gpu.read(&developed.pixels).unwrap()
}

pub fn correct_lens(photo: &Photo, lens: &Lens, settings: &LensSettings) -> Photo {
    let (gpu, engine) = &*CARD;
    engine.correct_lens(gpu, photo, lens, settings).unwrap()
}
