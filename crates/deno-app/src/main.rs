//! deno's window.
//!
//!     deno-app [photo.CR3] [--library folder] [--timings] [--screenshot out.png]

mod app;
mod ask;
mod denoising;
mod editor;
mod folders;
mod grid;
mod history;
mod library;
mod loading;
mod marks;
mod panels;
mod photo_view;
mod preview;
mod reading;
mod selection;
mod slider;
mod theme;
mod thumbs;
mod timings;

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use eframe::egui::ViewportBuilder;
use eframe::egui_wgpu::{SurfaceConfig, WgpuConfiguration, WgpuSetup, WgpuSetupCreateNew};

const USAGE: &str = "\
deno-app [photo] [options]
  --library <folder>   where the catalog and thumbnails are, instead of ~/RawDenoise
  --timings            move every Basic slider, or without a photo scroll through the library,
                       print how long each move takes, and close
  --screenshot <png>   save a picture of the window once everything is up, and close
  --zoom               with --screenshot: at 100% instead of the whole photo
  --denoise            with a photo: turn denoise on, without saving it";

#[derive(Default)]
pub struct Options {
    photo: Option<PathBuf>,
    library: Option<PathBuf>,
    timings: bool,
    screenshot: Option<PathBuf>,
    zoom: bool,
    denoise: bool,
}

impl Options {
    fn parse(arguments: impl IntoIterator<Item = String>) -> Option<Self> {
        let mut options = Self::default();
        let mut arguments = arguments.into_iter();
        while let Some(argument) = arguments.next() {
            let mut value = || arguments.next().filter(|value| !value.starts_with("--"));
            match argument.as_str() {
                "--timings" => options.timings = true,
                "--zoom" => options.zoom = true,
                "--denoise" => options.denoise = true,
                "--library" => options.library = Some(value()?.into()),
                "--screenshot" => options.screenshot = Some(value()?.into()),
                flag if flag.starts_with("--") => return None,
                path if options.photo.is_none() => options.photo = Some(path.into()),
                _ => return None,
            }
        }
        Some(options)
    }
}

fn main() -> ExitCode {
    let Some(options) = Options::parse(std::env::args().skip(1)) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let window = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_title("deno")
            .with_app_id("deno")
            .with_inner_size([1920.0, 1080.0])
            .with_min_inner_size([800.0, 500.0]),
        wgpu_options: graphics(options.timings),
        // It would add noise to the photo.
        dithering: false,
        ..Default::default()
    };
    let started = eframe::run_native(
        "deno",
        window,
        Box::new(|context| Ok(Box::new(app::App::new(context, options)?))),
    );
    match started {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

/// One card for the window and the engine, so that a finished photo is drawn from where it is.
fn graphics(unlimited: bool) -> WgpuConfiguration {
    let setup = WgpuSetupCreateNew {
        // A 24 megapixel photo needs far larger buffers than the default limits allow.
        device_descriptor: Arc::new(|adapter| wgpu::DeviceDescriptor {
            label: Some("deno"),
            required_limits: adapter.limits(),
            // Take memory in small pieces: a language model may have left us very little.
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        }),
        ..WgpuSetupCreateNew::without_display_handle()
    };
    let mut surface = SurfaceConfig::LOW_LATENCY;
    if unlimited {
        surface.present_mode = wgpu::PresentMode::AutoNoVsync;
    }
    WgpuConfiguration {
        surface,
        wgpu_setup: WgpuSetup::CreateNew(setup),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(line: &str) -> Option<Options> {
        Options::parse(line.split_whitespace().map(String::from))
    }

    #[test]
    fn the_command_line() {
        assert!(parse("").is_some_and(|options| options.photo.is_none()));
        let options = parse("--screenshot out.png a.CR3 --zoom").unwrap();
        assert_eq!(options.photo, Some("a.CR3".into()));
        assert_eq!(options.screenshot, Some("out.png".into()));
        assert!(options.zoom && !options.timings);
        for wrong in [
            "a.CR3 b.CR3",
            "--what",
            "a.CR3 --screenshot",
            "--library",
            "--library --timings",
        ] {
            assert!(parse(wrong).is_none(), "{wrong}");
        }
    }
}
