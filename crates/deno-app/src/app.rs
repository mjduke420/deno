//! The window: the photo, the panels beside it and the line below.

use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::time::Instant;

use deno_core::formats::is_photo;
use deno_core::settings::EditState;
use deno_export::lens_of;
use deno_gpu::Gpu;
use deno_raw::{Demosaicer, Metadata};
use eframe::egui::{
    self, Align, CentralPanel, Color32, ColorImage, Context, CursorIcon, Layout, Panel, Rect,
    RichText, ScrollArea, Sense, Ui, ViewportCommand, pos2, vec2,
};

use crate::loading::{self, News};
use crate::panels::basic;
use crate::photo_view::{Frame, PhotoView, render_size};
use crate::preview::Preview;
use crate::timings::Timings;
use crate::{Options, theme};

const PANEL_WIDTH: f32 = 320.0;
/// How much the photo grows per point scrolled: a quarter for a notch of a mouse wheel.
const SCROLL_ZOOM: f32 = 0.0056;

pub struct App {
    gpu: Arc<Gpu>,
    demosaicer: Arc<Demosaicer>,
    preview: Preview,
    photo: Option<Open>,
    loading: Option<(PathBuf, Receiver<News>)>,
    message: Option<String>,
    edits: EditState,
    view: PhotoView,
    last_canvas: Rect,
    timings: Option<Timings>,
    screenshot: Option<PathBuf>,
    start_zoomed: bool,
}

/// The photo in the window.
struct Open {
    path: PathBuf,
    metadata: Metadata,
    size: egui::Vec2,
}

impl App {
    pub fn new(
        context: &eframe::CreationContext,
        options: Options,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let window = context
            .wgpu_render_state
            .clone()
            .ok_or("no usable graphics card")?;
        // egui's own work is not checked the way ours is, and the default is to give up.
        window
            .device
            .on_uncaptured_error(Arc::new(|error| eprintln!("graphics card: {error}")));
        theme::apply(&context.egui_ctx);
        let gpu = Arc::new(Gpu::shared(
            window.device.clone(),
            window.queue.clone(),
            window.adapter.get_info().name,
        ));
        let mut app = Self {
            demosaicer: Arc::new(Demosaicer::new(&gpu)?),
            preview: Preview::new(gpu.clone(), window)?,
            gpu,
            photo: None,
            loading: None,
            message: None,
            edits: EditState::default(),
            view: PhotoView::default(),
            last_canvas: Rect::ZERO,
            timings: options.timings.then(Timings::new),
            screenshot: options.screenshot,
            start_zoomed: options.zoom,
        };
        if let Some(photo) = options.photo {
            app.open(photo, &context.egui_ctx);
        }
        Ok(app)
    }

    fn open(&mut self, path: PathBuf, window: &Context) {
        if !is_photo(&path) {
            self.message = Some(format!("{}: not a CR2 or CR3 file", file_name(&path)));
            return;
        }
        self.message = None;
        let news = loading::open(
            path.clone(),
            self.gpu.clone(),
            self.demosaicer.clone(),
            window.clone(),
        );
        self.loading = Some((path, news));
    }

    fn receive(&mut self) {
        while let Some((_, news)) = &self.loading
            && let Ok(news) = news.try_recv()
        {
            match news {
                News::Waiting(reason) => self.message = Some(format!("Waiting: {reason}")),
                News::Failed(reason) => {
                    self.message = Some(reason);
                    self.loading = None;
                }
                News::Opened(opened) => {
                    self.loading = None;
                    self.message = None;
                    // The old one first, so that both are never on the card longer than needed.
                    self.preview.close();
                    self.edits = EditState::default();
                    self.view = PhotoView::default();
                    self.photo = Some(Open {
                        size: vec2(opened.photo.width as f32, opened.photo.height as f32),
                        path: opened.path,
                        metadata: opened.metadata,
                    });
                    let lens = self.photo.as_ref().map(|photo| lens_of(&photo.metadata));
                    self.preview.open(opened.photo, lens.unwrap_or_default());
                }
            }
        }
    }

    fn canvas(&mut self, ui: &mut Ui) {
        let (canvas, response) =
            ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
        ui.painter().rect_filled(canvas, 0.0, theme::CANVAS);
        let Some(photo) = &self.photo else {
            let text = if self.loading.is_some() {
                "Opening..."
            } else {
                "Drop a CR2 or CR3 file here"
            };
            let font = egui::FontId::proportional(16.0);
            let middle = egui::Align2::CENTER_CENTER;
            ui.painter()
                .text(canvas.center(), middle, text, font, theme::TEXT_DIM);
            return;
        };

        // From here on in physical pixels.
        let density = ui.pixels_per_point();
        let frame = Frame {
            canvas: canvas * density,
            photo: photo.size,
        };
        let before = self.view;
        if std::mem::take(&mut self.start_zoomed) {
            self.view.toggle(&frame, frame.canvas.center());
        }
        if response.dragged() {
            self.view.drag(&frame, response.drag_delta() * density);
        }
        if let Some(mouse) = response
            .hover_pos()
            .map(|mouse| pos2(mouse.x * density, mouse.y * density))
        {
            if response.double_clicked() {
                self.view.toggle(&frame, mouse);
            }
            let factor = ui.input(|input| {
                input.zoom_delta() * (input.smooth_scroll_delta().y * SCROLL_ZOOM).exp()
            });
            if factor != 1.0 {
                self.view.zoom_at(&frame, mouse, factor);
            }
        }
        if !self.view.is_fitted() {
            let icon = if response.dragged() {
                CursorIcon::Grabbing
            } else {
                CursorIcon::Grab
            };
            response.on_hover_cursor(icon);
        }
        if self.view.zoom(&frame) != before.zoom(&frame) || canvas != self.last_canvas {
            self.preview.stir();
            self.last_canvas = canvas;
        }

        let wanted = render_size(photo.size, self.view.zoom(&frame));
        let fitted = render_size(photo.size, PhotoView::default().zoom(&frame));
        let start = Instant::now();
        if let Some(wait) = self.preview.update(&self.edits, wanted, fitted) {
            ui.ctx().request_repaint_after(wait);
        }
        if let Some(timings) = &mut self.timings {
            let _ = self.gpu.finish();
            timings.rendered(start.elapsed().as_secs_f64() * 1000.0);
        }
        if let Some(texture) = self.preview.texture() {
            let whole = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
            let place = self.view.place(&frame) / density;
            ui.painter()
                .with_clip_rect(canvas)
                .image(texture, place, whole, Color32::WHITE);
        }
        if self.preview.is_finished(&self.edits, wanted) {
            self.photograph_the_window(ui.ctx());
        }
        self.run_timings(ui, canvas, wanted, density);
    }

    fn status(&self, ui: &mut Ui) {
        ui.horizontal_centered(|ui| {
            if let Some(photo) = &self.photo {
                ui.label(file_name(&photo.path));
                ui.label(RichText::new(shot(&photo.metadata)).color(theme::TEXT_DIM));
            }
            if let Some((path, _)) = &self.loading {
                ui.spinner();
                ui.label(format!("Opening {}", file_name(path)));
            }
            let card = self.preview.problem.as_ref();
            let card = card.map(|problem| format!("Showing the last picture: {problem}"));
            if let Some(text) = card.as_ref().or(self.message.as_ref()) {
                ui.colored_label(theme::WARNING, text);
            }
            if let Some(photo) = &self.photo {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let frame = Frame {
                        canvas: self.last_canvas * ui.pixels_per_point(),
                        photo: photo.size,
                    };
                    ui.label(format!("{:.0}%", self.view.zoom(&frame) * 100.0));
                    let note = "Edits are not saved yet in this version";
                    ui.label(RichText::new(note).color(theme::TEXT_DIM));
                });
            }
        });
    }

    fn run_timings(&mut self, ui: &Ui, canvas: Rect, render: [u32; 2], density: f32) {
        let Some(timings) = &mut self.timings else {
            return;
        };
        ui.ctx().request_repaint();
        if let Some(edits) = timings.next() {
            self.edits = edits;
        } else if let Some(timings) = self.timings.take() {
            let window = ui.ctx().content_rect().union(canvas).size() * density;
            let window = [window.x as u32, window.y as u32];
            print!("{}", timings.report(&self.gpu.name, render, window));
            ui.ctx().send_viewport_cmd(ViewportCommand::Close);
        }
    }

    fn photograph_the_window(&mut self, context: &Context) {
        let Some(path) = self.screenshot.take() else {
            return;
        };
        let window = context.clone();
        context.request_screenshot(move |image| {
            if let Err(error) = write_png(&path, &image) {
                eprintln!("{}: {error}", path.display());
            }
            window.send_viewport_cmd(ViewportCommand::Close);
        });
    }
}

impl eframe::App for App {
    fn logic(&mut self, context: &Context, _: &mut eframe::Frame) {
        self.receive();
        let dropped = context.input(|input| {
            let first = input.raw.dropped_files.first();
            first.map(|file| file.path().to_path_buf())
        });
        if let Some(path) = dropped {
            self.open(path, context);
        }
    }

    fn ui(&mut self, ui: &mut Ui, _: &mut eframe::Frame) {
        let bar = egui::Frame::new()
            .fill(theme::PANEL)
            .inner_margin(vec2(10.0, 0.0));
        Panel::bottom("status")
            .exact_size(26.0)
            .resizable(false)
            .frame(bar)
            .show(ui, |ui| self.status(ui));
        let side = egui::Frame::new().fill(theme::PANEL).inner_margin(10.0);
        Panel::right("develop")
            .exact_size(PANEL_WIDTH)
            .resizable(false)
            .frame(side)
            .show(ui, |ui| {
                ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                    ui.add_enabled_ui(self.photo.is_some(), |ui| {
                        basic::show(ui, &mut self.edits.tone);
                    });
                });
            });
        CentralPanel::no_frame().show(ui, |ui| self.canvas(ui));
    }
}

fn file_name(path: &Path) -> String {
    let name = path.file_name().unwrap_or(path.as_os_str());
    name.to_string_lossy().into_owned()
}

/// The camera's notes in one line.
fn shot(metadata: &Metadata) -> String {
    let parts = [
        Some(metadata.camera_model.clone()),
        metadata.lens_model.clone(),
        metadata
            .focal_length_mm
            .map(|length| format!("{length:.0} mm")),
        metadata.aperture.map(|stop| format!("f/{stop}")),
        metadata.shutter_speed.map(|seconds| match seconds {
            0.3.. => format!("{seconds:.1} s"),
            _ => format!("1/{:.0} s", 1.0 / seconds),
        }),
        metadata.iso.map(|iso| format!("ISO {iso:.0}")),
    ];
    let parts: Vec<String> = parts.into_iter().flatten().collect();
    parts.join("   ")
}

fn write_png(path: &Path, image: &ColorImage) -> Result<(), Box<dyn Error>> {
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let [width, height] = image.resolution().map(|side| side as u32);
    let mut encoder = png::Encoder::new(file, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(bytemuck::cast_slice(image.pixels()))?;
    Ok(())
}
