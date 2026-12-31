//! Opens a photo in the background, so that the window never waits for it.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;
use std::time::Duration;

use deno_engine::Photo;
use deno_gpu::Gpu;
use deno_raw::{Demosaicer, Metadata};
use eframe::egui::Context;

/// How long to wait for another program to let go of the card.
pub const RETRY: Duration = Duration::from_secs(1);

pub struct Opened {
    pub path: PathBuf,
    pub metadata: Metadata,
    /// Full size, linear, on the card.
    pub photo: Photo,
}

pub enum News {
    /// Not there yet, for this reason. It is still being tried.
    Waiting(String),
    Opened(Box<Opened>),
    Failed(String),
}

/// The thread stops by itself once the receiver is dropped, for instance for another photo.
pub fn open(
    path: PathBuf,
    gpu: Arc<Gpu>,
    demosaicer: Arc<Demosaicer>,
    window: Context,
) -> Receiver<News> {
    let (sender, receiver) = channel();
    thread::spawn(move || {
        let last = load(&path, &gpu, &demosaicer, &sender, &window);
        let _ = sender.send(last);
        window.request_repaint();
    });
    receiver
}

fn load(
    path: &Path,
    gpu: &Gpu,
    demosaicer: &Demosaicer,
    sender: &Sender<News>,
    window: &Context,
) -> News {
    let raw = match deno_raw::read(path) {
        Ok(raw) => raw,
        Err(error) => return News::Failed(error.to_string()),
    };
    let (width, height) = raw.size();
    loop {
        match demosaicer.run(gpu, &raw) {
            Ok(pixels) => {
                return News::Opened(Box::new(Opened {
                    path: path.to_path_buf(),
                    metadata: raw.metadata,
                    photo: Photo {
                        width: width as u32,
                        height: height as u32,
                        scale: 1.0,
                        pixels,
                    },
                }));
            }
            Err(deno_gpu::Error::OutOfMemory) => {
                let news = News::Waiting(deno_gpu::Error::OutOfMemory.to_string());
                if sender.send(news).is_err() {
                    return News::Failed("no longer wanted".into());
                }
                window.request_repaint();
                thread::sleep(RETRY);
            }
            Err(error) => return News::Failed(error.to_string()),
        }
    }
}
