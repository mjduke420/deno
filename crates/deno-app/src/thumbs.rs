//! Thumbnails for the photos on screen, read in the background.
//!
//! Every frame says anew which ones it wants, so whatever was scrolled past is dropped from the
//! queue and what is in view comes first.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread;

use deno_raw::{Picture, Turn};
use eframe::egui::{ColorImage, Context, TextureHandle, TextureId, TextureOptions, Vec2};

use crate::reading;

const WORKERS: usize = 6;
/// Kept on the card, about 130 kB each.
const KEPT: usize = 800;
/// Handed to the card per frame, so that a burst of them doesn't stall one.
const PER_FRAME: usize = 24;

struct Queue {
    wanted: VecDeque<String>,
    working: HashSet<String>,
    size: usize,
    stopped: bool,
}

type Shared = Arc<(Mutex<Queue>, Condvar)>;

pub struct Thumbs {
    shared: Shared,
    made: Receiver<(String, Option<Picture>)>,
    ready: HashMap<String, (TextureHandle, u64)>,
    failed: HashSet<String>,
    asked: Vec<String>,
    frame: u64,
}

impl Thumbs {
    pub fn new(folder: PathBuf, window: &Context) -> Self {
        let queue = Queue {
            wanted: VecDeque::new(),
            working: HashSet::new(),
            size: 256,
            stopped: false,
        };
        let shared: Shared = Arc::new((Mutex::new(queue), Condvar::new()));
        let (sender, made) = channel();
        for _ in 0..WORKERS {
            let (shared, sender) = (shared.clone(), sender.clone());
            let (folder, window) = (folder.clone(), window.clone());
            thread::spawn(move || work(&shared, &sender, &folder, &window));
        }
        Self {
            shared,
            made,
            ready: HashMap::new(),
            failed: HashSet::new(),
            asked: Vec::new(),
            frame: 0,
        }
    }

    /// Take in what has been made since the last frame. `size` is in pixels.
    pub fn begin(&mut self, window: &Context, size: usize) {
        self.frame += 1;
        self.asked.clear();
        {
            let mut queue = lock(&self.shared.0);
            if queue.size != size {
                queue.size = size;
                self.ready.clear();
            }
        }
        for _ in 0..PER_FRAME {
            let Ok((path, picture)) = self.made.try_recv() else {
                return;
            };
            lock(&self.shared.0).working.remove(&path);
            let Some(picture) = picture else {
                self.failed.insert(path);
                continue;
            };
            let image = ColorImage::from_rgb([picture.width, picture.height], &picture.rgb);
            let texture = window.load_texture("thumbnail", image, TextureOptions::LINEAR);
            self.ready.insert(path, (texture, self.frame));
        }
        window.request_repaint(); // there may be more
    }

    /// The thumbnail and its size, if it is there yet.
    pub fn get(&mut self, photo: &str) -> Option<(TextureId, Vec2)> {
        if let Some((texture, used)) = self.ready.get_mut(photo) {
            *used = self.frame;
            return Some((texture.id(), texture.resolution_vec2()));
        }
        self.soon(photo);
        None
    }

    /// Read it ahead: it is just out of view.
    pub fn soon(&mut self, photo: &str) {
        if !self.ready.contains_key(photo) && !self.failed.contains(photo) {
            self.asked.push(photo.to_owned());
        }
    }

    pub fn has_failed(&self, photo: &str) -> bool {
        self.failed.contains(photo)
    }

    /// Try those that could not be read again, after a scan for instance.
    pub fn retry(&mut self) {
        self.failed.clear();
    }

    pub fn end(&mut self) {
        let mut queue = lock(&self.shared.0);
        let working = std::mem::take(&mut queue.working);
        queue.wanted = self
            .asked
            .drain(..)
            .filter(|path| !working.contains(path))
            .collect();
        queue.working = working;
        self.shared.1.notify_all();
        drop(queue);
        if self.ready.len() > KEPT {
            let mut ages: Vec<u64> = self.ready.values().map(|(_, used)| *used).collect();
            let (_, limit, _) = ages.select_nth_unstable(self.ready.len() - KEPT);
            let limit = (*limit).min(self.frame);
            self.ready.retain(|_, (_, used)| *used >= limit);
        }
    }

    /// Nothing asked for is still on its way.
    pub fn is_idle(&self) -> bool {
        let queue = lock(&self.shared.0);
        queue.wanted.is_empty() && queue.working.is_empty()
    }

    #[cfg(test)]
    pub fn count(&self) -> usize {
        self.ready.len()
    }
}

impl Drop for Thumbs {
    fn drop(&mut self) {
        lock(&self.shared.0).stopped = true;
        self.shared.1.notify_all();
    }
}

fn lock(queue: &Mutex<Queue>) -> std::sync::MutexGuard<'_, Queue> {
    queue.lock().unwrap_or_else(PoisonError::into_inner)
}

fn work(
    shared: &Shared,
    sender: &Sender<(String, Option<Picture>)>,
    folder: &Path,
    window: &Context,
) {
    loop {
        let (path, size) = {
            let mut queue = lock(&shared.0);
            loop {
                if queue.stopped {
                    return;
                }
                if let Some(path) = queue.wanted.pop_front() {
                    queue.working.insert(path.clone());
                    break (path, queue.size);
                }
                queue = shared.1.wait(queue).unwrap_or_else(PoisonError::into_inner);
            }
        };
        let picture = reading::thumbnail(folder, Path::new(&path)).ok();
        let picture = picture.map(|picture| picture.fitted(size, Turn::None));
        if sender.send((path, picture)).is_err() {
            return;
        }
        window.request_repaint();
    }
}
