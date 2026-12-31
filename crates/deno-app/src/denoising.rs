//! Denoises the open photo in the background: the network once (or its result from the
//! library's denoise folder), then a blend at each strength asked for, demosaiced on the card.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::sync::{Arc, OnceLock};
use std::thread;

use deno_denoise::Denoiser;
use deno_engine::Photo;
use deno_gpu::Gpu;
use deno_raw::{Demosaicer, RawPhoto, Sensor};
use eframe::egui::Context;

use crate::loading::RETRY;

/// Made the first time a photo is denoised, then kept for every photo after.
pub type SharedDenoiser = Arc<OnceLock<Denoiser>>;

/// What the card and the library are, for the worker.
#[derive(Clone)]
pub struct Tools {
    pub gpu: Arc<Gpu>,
    pub demosaicer: Arc<Demosaicer>,
    pub denoiser: SharedDenoiser,
    pub library: PathBuf,
}

enum News {
    /// The network is done; blends come next.
    Ready,
    /// The photo at this strength, full size, linear, on the card.
    Blended(f64, Photo),
    Failed(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum State {
    Working,
    Ready,
    Failed(String),
}

/// One photo's denoising. The thread stops once this is dropped.
pub struct Denoising {
    pub path: PathBuf,
    pub state: State,
    amounts: Sender<f64>,
    news: Receiver<News>,
    asked: Option<f64>,
}

impl Denoising {
    pub fn start(path: PathBuf, tools: Tools, window: Context) -> Self {
        let (amounts, wanted) = channel();
        let (sender, news) = channel();
        let worker_path = path.clone();
        thread::spawn(move || {
            let last = work(&worker_path, &tools, &wanted, &sender, &window);
            if let Err(reason) = last {
                let _ = sender.send(News::Failed(reason));
            }
            window.request_repaint();
        });
        Self {
            path,
            state: State::Working,
            amounts,
            news,
            asked: None,
        }
    }

    /// Ask for the photo at `amount`, unless that was the last asked for.
    pub fn ask(&mut self, amount: f64) {
        if self.asked != Some(amount) && !matches!(self.state, State::Failed(_)) {
            self.asked = Some(amount);
            let _ = self.amounts.send(amount);
        }
    }

    /// The newest blend that has come, if one has.
    pub fn receive(&mut self) -> Option<(f64, Photo)> {
        let mut newest = None;
        loop {
            match self.news.try_recv() {
                Ok(News::Ready) => self.state = State::Ready,
                Ok(News::Blended(amount, photo)) => newest = Some((amount, photo)),
                Ok(News::Failed(reason)) => self.state = State::Failed(reason),
                Err(TryRecvError::Empty | TryRecvError::Disconnected) => return newest,
            }
        }
    }

    /// What to say in the panel.
    pub fn note(&self) -> Option<String> {
        match &self.state {
            State::Working => Some("Denoising...".into()),
            State::Ready => None,
            State::Failed(reason) => Some(format!("Can't denoise this photo: {reason}")),
        }
    }
}

fn work(
    path: &Path,
    tools: &Tools,
    wanted: &Receiver<f64>,
    sender: &Sender<News>,
    window: &Context,
) -> Result<(), String> {
    let photo = deno_raw::read_for_denoise(path).map_err(|error| match error {
        deno_raw::Error::Unreadable { reason, .. } => reason,
        other => other.to_string(),
    })?;
    let sensor = photo.sensor.as_ref().ok_or("no sensor values")?;
    let kept = deno_core::denoised::path_for(&tools.library, path).ok();
    let denoiser = denoiser(tools)?;
    let full = deno_export::full_strength(&tools.gpu, denoiser, sensor, kept.as_deref())
        .map_err(|error| error.to_string())?;
    if sender.send(News::Ready).is_err() {
        return Ok(());
    }
    window.request_repaint();
    while let Ok(first) = wanted.recv() {
        let amount = latest(first, wanted);
        let blended = blend(&photo, sensor, &full, amount, tools)?;
        if sender.send(News::Blended(amount, blended)).is_err() {
            return Ok(());
        }
        window.request_repaint();
    }
    Ok(())
}

fn denoiser(tools: &Tools) -> Result<&Denoiser, String> {
    if let Some(denoiser) = tools.denoiser.get() {
        return Ok(denoiser);
    }
    let made = Denoiser::with_default_weights(&tools.gpu).map_err(|error| error.to_string())?;
    Ok(tools.denoiser.get_or_init(|| made))
}

/// The last of the amounts waiting, `first` if there are no others: a slider that moved on
/// while a blend was made only needs its newest place.
fn latest(first: f64, wanted: &Receiver<f64>) -> f64 {
    wanted.try_iter().last().unwrap_or(first)
}

fn blend(
    photo: &RawPhoto,
    sensor: &Sensor,
    full: &[f32],
    amount: f64,
    tools: &Tools,
) -> Result<Photo, String> {
    let blended = deno_export::blended(photo, sensor, full, amount);
    let (width, height) = blended.size();
    loop {
        match tools.demosaicer.run(&tools.gpu, &blended) {
            Ok(pixels) => {
                return Ok(Photo {
                    width: width as u32,
                    height: height as u32,
                    scale: 1.0,
                    pixels,
                });
            }
            // Other programs come and go on the card.
            Err(deno_gpu::Error::OutOfMemory) => thread::sleep(RETRY),
            Err(error) => return Err(error.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_newest_amount_is_blended() {
        let (sender, wanted) = channel();
        assert_eq!(latest(0.5, &wanted), 0.5);
        for amount in [0.1, 0.2, 0.3] {
            sender.send(amount).unwrap();
        }
        assert_eq!(latest(0.5, &wanted), 0.3);
        assert!(wanted.try_recv().is_err());
    }
}
