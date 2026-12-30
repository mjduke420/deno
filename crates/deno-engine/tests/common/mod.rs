use std::sync::LazyLock;

use deno_core::settings::{LookSettings, ToneSettings};
use deno_engine::{Engine, Photo, Stage};
use deno_gpu::Gpu;

/// One card for all tests in a file, as in the application.
pub static CARD: LazyLock<(Gpu, Engine)> = LazyLock::new(|| {
    let gpu = Gpu::new().unwrap();
    let engine = Engine::new(&gpu).unwrap();
    (gpu, engine)
});

/// Linear ProPhoto in, whatever the stage gives out.
pub fn develop(
    stage: Stage,
    width: usize,
    height: usize,
    values: &[f32],
    tone: &ToneSettings,
    look: &LookSettings,
) -> Vec<f32> {
    let (gpu, engine) = &*CARD;
    let photo = Photo {
        width: width as u32,
        height: height as u32,
        pixels: gpu.upload("photo", values),
    };
    let developed = engine
        .develop_until(stage, gpu, &photo, tone, look)
        .unwrap();
    gpu.read(&developed.pixels).unwrap()
}
