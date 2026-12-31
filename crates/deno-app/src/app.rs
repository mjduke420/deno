//! The window: the library, or one photo with the panels beside it, and the line below.

use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use deno_core::catalog::Catalog;
use deno_core::formats::is_photo;
use deno_export::lens_of;
use deno_gpu::Gpu;
use deno_raw::{Demosaicer, Metadata};
use eframe::egui::{
    self, Align, CentralPanel, Color32, ColorImage, Context, CursorIcon, Key, Layout, Modifiers,
    Panel, Rect, RichText, ScrollArea, Sense, Ui, ViewportCommand, pos2, vec2,
};

use crate::denoising::{Denoising, Tools};
use crate::editor::Editor;
use crate::library::{Library, Request};
use crate::loading::{self, News};
use crate::photo_view::{Frame, PhotoView, render_size};
use crate::preview::Preview;
use crate::timings::{Scrolling, Timings};
use crate::{Options, theme};

const PANEL_WIDTH: f32 = 320.0;
/// How much the photo grows per point scrolled: a quarter for a notch of a mouse wheel.
const SCROLL_ZOOM: f32 = 0.0056;
/// So that holding an arrow key doesn't open every photo passed.
const SETTLE: Duration = Duration::from_millis(180);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Library,
    Develop,
}

pub struct App {
    page: Page,
    library: Library,
    /// The open photo, or the one on its way, if it is in the catalog.
    current: Option<i64>,
    /// To be opened once the arrow keys rest.
    next: Option<(i64, Instant)>,
    gpu: Arc<Gpu>,
    demosaicer: Arc<Demosaicer>,
    preview: Preview,
    /// What denoising needs; the denoiser is made the first time.
    tools: Tools,
    /// For the open photo, once denoise has been turned on for it.
    denoising: Option<Denoising>,
    photo: Option<Open>,
    loading: Option<(PathBuf, Receiver<News>)>,
    message: Option<String>,
    editor: Editor,
    view: PhotoView,
    last_canvas: Rect,
    timings: Option<Timings>,
    scrolling: Option<Scrolling>,
    screenshot: Option<PathBuf>,
    start_zoomed: bool,
    /// `--denoise`: turn denoise on for the photo opened, without saving it.
    denoise_on_open: bool,
}

/// The photo in the window.
struct Open {
    id: Option<i64>,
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
        let folder = match options.library {
            Some(folder) => folder,
            None => std::env::home_dir()
                .ok_or("no home folder")?
                .join("RawDenoise"),
        };
        let catalog = Arc::new(Catalog::open_library(&folder)?);
        let library = Library::new(catalog.clone(), folder.clone(), &context.egui_ctx);
        let has_photo = options.photo.is_some();
        let demosaicer = Arc::new(Demosaicer::new(&gpu)?);
        let tools = Tools {
            gpu: gpu.clone(),
            demosaicer: demosaicer.clone(),
            denoiser: Arc::default(),
            library: folder,
        };
        let mut app = Self {
            page: Page::Library,
            library,
            current: None,
            next: None,
            demosaicer,
            preview: Preview::new(gpu.clone(), window)?,
            tools,
            denoising: None,
            gpu,
            photo: None,
            loading: None,
            message: None,
            editor: Editor::new(catalog),
            view: PhotoView::default(),
            last_canvas: Rect::ZERO,
            timings: (options.timings && has_photo).then(Timings::new),
            scrolling: (options.timings && !has_photo).then(Scrolling::new),
            screenshot: options.screenshot,
            start_zoomed: options.zoom,
            denoise_on_open: options.denoise,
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
        self.next = None;
        self.page = Page::Develop;
        let stored = path.canonicalize().ok();
        let stored = stored.and_then(|path| self.library.stored(&path));
        self.current = stored.map(|photo| photo.id);
        if let Some(id) = self.current {
            self.library.show_photo(id);
        }
        let news = loading::open(
            path.clone(),
            self.gpu.clone(),
            self.demosaicer.clone(),
            window.clone(),
        );
        self.loading = Some((path, news));
    }

    fn open_by_id(&mut self, id: i64, window: &Context) {
        if self.current == Some(id) && (self.photo.is_some() || self.loading.is_some()) {
            self.next = None;
            self.go_to(Page::Develop);
        } else if let Some(photo) = self.library.photo(id) {
            self.open(PathBuf::from(&photo.path), window);
        } else {
            self.next = None;
        }
    }

    fn go_to(&mut self, page: Page) {
        self.editor.flush();
        self.page = page;
        if let Some(id) = self.current {
            self.library.show_photo(id);
        }
    }

    /// Let go of the open photo if it was deleted. In Develop the next one takes its place.
    fn close_deleted(&mut self, window: &Context) {
        let Some(gone) = self.library.take_gone() else {
            return;
        };
        if self.next.is_some_and(|(id, _)| gone.ids.contains(&id)) {
            self.next = None;
        }
        let is_gone = |id: Option<i64>| id.is_some_and(|id| gone.ids.contains(&id));
        if is_gone(self.photo.as_ref().and_then(|photo| photo.id)) {
            self.photo = None;
            self.editor.forget();
            self.preview.close();
        }
        if !is_gone(self.current) {
            return;
        }
        self.current = None;
        self.loading = None;
        self.message = None;
        if self.page == Page::Develop
            && let Some(next) = gone.next
        {
            self.open_by_id(next, window);
        }
    }

    fn keys(&mut self, context: &Context) {
        if self.library.is_asking() || self.editor.is_asking() || context.text_edit_focused() {
            return;
        }
        let (library, develop, folder) = context.input_mut(|input| {
            (
                input.consume_key(Modifiers::NONE, Key::G),
                input.consume_key(Modifiers::NONE, Key::D),
                input.consume_key(Modifiers::COMMAND, Key::O),
            )
        });
        if library && self.page != Page::Library {
            self.go_to(Page::Library);
        }
        if develop && self.page != Page::Develop {
            self.develop_selected(context);
        }
        if folder {
            self.library.ask_for_folder(context);
        }
        if self.page == Page::Develop {
            self.editor.keys(context);
        }
        let shifted = Modifiers::COMMAND | Modifiers::SHIFT;
        let (copy, paste) = context.input_mut(|input| {
            (
                input.consume_key(shifted, Key::C),
                input.consume_key(shifted, Key::V),
            )
        });
        let photos = match self.page {
            Page::Library => self.library.selected(),
            Page::Develop => self.current.into_iter().collect(),
        };
        // A photo that was dropped on the window and is in no folder of the library.
        let is_loose = self.page == Page::Develop && self.current.is_none() && self.photo.is_some();
        if copy && (!photos.is_empty() || is_loose || self.photo.is_none()) {
            self.editor.copy(photos.first().copied());
        }
        if paste {
            self.editor.paste(&photos, is_loose);
        }
    }

    fn requests(&mut self) {
        match self.library.take_request() {
            Some(Request::CopySettings(id)) => self.editor.copy(Some(id)),
            Some(Request::PasteSettings(ids)) => self.editor.paste(&ids, false),
            None => {}
        }
        self.library.can_paste = self.editor.can_paste();
    }

    /// The photo selected in the library, or else the one that was open.
    fn develop_selected(&mut self, window: &Context) {
        match self.library.selection.current() {
            Some(id) => self.open_by_id(id, window),
            None => self.go_to(Page::Develop),
        }
    }

    fn pages(&mut self, ui: &mut Ui) {
        ui.horizontal_centered(|ui| {
            for (page, name, key) in [
                (Page::Library, "Library", "G"),
                (Page::Develop, "Develop", "D"),
            ] {
                let tab = ui.selectable_label(self.page == page, name);
                if tab.on_hover_text(format!("Key {key}")).clicked() && self.page != page {
                    match page {
                        Page::Library => self.go_to(page),
                        Page::Develop => self.develop_selected(ui.ctx()),
                    }
                }
            }
        });
    }

    fn library_page(&mut self, ui: &mut Ui) {
        if let Some(scrolling) = &mut self.scrolling
            && (self.library.scroll.is_some() || self.library.thumbs.is_idle())
        {
            let height = self.library.grid_height(ui.ctx().content_rect().width());
            match scrolling.next() {
                Some(share) => self.library.scroll = Some(share * height),
                None => {
                    if let Some(scrolling) = self.scrolling.take() {
                        print!("{}", scrolling.report(&self.library.count(), height));
                    }
                    ui.ctx().send_viewport_cmd(ViewportCommand::Close);
                }
            }
        }
        if self.scrolling.is_some() {
            ui.ctx().request_repaint();
        }
        if let Some(id) = self.library.show(ui) {
            self.open_by_id(id, &ui.ctx().clone());
        }
    }

    fn develop_page(&mut self, ui: &mut Ui) {
        let window = ui.ctx().clone();
        let strip = egui::Frame::new().fill(theme::PANEL);
        let clicked = Panel::bottom("filmstrip")
            .exact_size(Library::STRIP_HEIGHT)
            .resizable(false)
            .frame(strip)
            .show(ui, |ui| self.library.strip(ui, self.current))
            .inner;
        if let Some(id) = clicked {
            self.open_by_id(id, &window);
        }
        if !self.editor.is_asking()
            && let Some(id) = self.library.strip_keys(&window, self.current)
        {
            self.next = Some((id, Instant::now() + SETTLE));
        }
        if let Some((id, when)) = self.next {
            match when.checked_duration_since(Instant::now()) {
                Some(wait) if !wait.is_zero() => window.request_repaint_after(wait),
                _ => self.open_by_id(id, &window),
            }
        }
        let side = egui::Frame::new().fill(theme::PANEL).inner_margin(10.0);
        Panel::right("develop")
            .exact_size(PANEL_WIDTH)
            .resizable(false)
            .frame(side)
            .show(ui, |ui| {
                ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                    self.editor.show(ui, self.preview.tones.as_ref());
                });
            });
        CentralPanel::no_frame().show(ui, |ui| self.canvas(ui));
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
                    self.view = PhotoView::default();
                    let lens = lens_of(&opened.metadata);
                    self.editor.open(self.current, lens.clone());
                    if self.denoise_on_open
                        && let Some(edits) = self.editor.edits()
                    {
                        let mut edits = edits.clone();
                        edits.denoise_enabled = true;
                        self.editor.try_out(edits);
                    }
                    self.photo = Some(Open {
                        id: self.current,
                        size: vec2(opened.photo.width as f32, opened.photo.height as f32),
                        path: opened.path,
                        metadata: opened.metadata,
                    });
                    self.preview.open(opened.photo, lens);
                }
            }
        }
    }

    /// Starts denoising the open photo once denoise is on, and shows each blend as it comes.
    fn denoise(&mut self, window: &Context) {
        let edits = self.editor.edits();
        let (Some(photo), Some(edits)) = (&self.photo, edits) else {
            self.denoising = None;
            self.editor.denoise_note = None;
            return;
        };
        let (enabled, amount) = (edits.denoise_enabled, edits.denoise_amount);
        if self
            .denoising
            .as_ref()
            .is_some_and(|denoising| denoising.path != photo.path)
        {
            // Another photo: the old one's blends are of no use.
            self.denoising = None;
        }
        if enabled && self.denoising.is_none() {
            let tools = self.tools.clone();
            let started = Denoising::start(photo.path.clone(), tools, window.clone());
            self.denoising = Some(started);
        }
        let Some(denoising) = &mut self.denoising else {
            self.editor.denoise_note = None;
            return;
        };
        if enabled {
            denoising.ask(amount);
        }
        if let Some((_, blended)) = denoising.receive() {
            self.preview.set_denoised(Some(blended));
        }
        self.editor.denoise_note = denoising.note().filter(|_| enabled);
    }

    fn canvas(&mut self, ui: &mut Ui) {
        // Again after the panels, so that a moved slider is asked for in the same frame.
        self.denoise(&ui.ctx().clone());
        let (canvas, response) =
            ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
        ui.painter().rect_filled(canvas, 0.0, theme::CANVAS);
        let Some(photo) = &self.photo else {
            let text = if self.loading.is_some() {
                "Opening..."
            } else {
                "Choose a photo in the Library, or drop a CR2 or CR3 file here"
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
        if let Some(id) = photo.id {
            response.context_menu(|ui| self.library.menu(ui, &[id]));
        }
        if response.dragged() && !response.dragged_by(egui::PointerButton::Secondary) {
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
        let edits = self.editor.shown();
        let start = Instant::now();
        if let Some(wait) = self.preview.update(&edits, wanted, fitted) {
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
            if self.editor.shows_before {
                let corner = canvas.min + vec2(14.0, 10.0);
                let font = egui::FontId::proportional(14.0);
                let text = ui
                    .painter()
                    .layout_no_wrap("Before".into(), font, theme::TEXT);
                let back = Rect::from_min_size(corner, text.size()).expand2(vec2(8.0, 4.0));
                ui.painter()
                    .rect_filled(back, 3.0, Color32::from_black_alpha(170));
                ui.painter().galley(corner, text, theme::TEXT);
            }
        }
        let denoised = self.denoising.as_ref().is_none_or(Denoising::is_settled);
        if self.preview.is_finished(&edits, wanted) && denoised {
            self.photograph_the_window(ui.ctx());
        }
        self.run_timings(ui, canvas, wanted, density);
    }

    fn status(&self, ui: &mut Ui) {
        ui.horizontal_centered(|ui| {
            if self.page == Page::Library {
                ui.label(self.library.count());
                if let Some(text) = &self.library.message {
                    ui.label(RichText::new(text).color(theme::TEXT_DIM));
                }
                if let Some(text) = &self.editor.message {
                    let warning = self.editor.is_warning;
                    ui.colored_label(
                        if warning {
                            theme::WARNING
                        } else {
                            theme::TEXT_DIM
                        },
                        text,
                    );
                }
                if let Some(text) = &self.message {
                    ui.colored_label(theme::WARNING, text);
                }
                return;
            }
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
            } else if let Some(text) = &self.editor.message {
                let warning = self.editor.is_warning;
                ui.colored_label(
                    if warning {
                        theme::WARNING
                    } else {
                        theme::TEXT_DIM
                    },
                    text,
                );
            } else if let Some(text) = &self.library.message {
                ui.label(RichText::new(text).color(theme::TEXT_DIM));
            }
            if let Some(photo) = &self.photo {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    let frame = Frame {
                        canvas: self.last_canvas * ui.pixels_per_point(),
                        photo: photo.size,
                    };
                    ui.label(format!("{:.0}%", self.view.zoom(&frame) * 100.0));
                    if !self.editor.is_kept() && self.timings.is_none() {
                        let note = "Not in the library, so edits are not kept";
                        ui.colored_label(theme::WARNING, note);
                    }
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
            self.editor.try_out(edits);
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

impl Drop for App {
    fn drop(&mut self) {
        self.editor.flush();
    }
}

impl eframe::App for App {
    fn logic(&mut self, context: &Context, _: &mut eframe::Frame) {
        self.receive();
        self.denoise(context);
        let dropped = context.input(|input| {
            let first = input.raw.dropped_files.first();
            first.map(|file| file.path().to_path_buf())
        });
        if let Some(path) = dropped {
            if path.is_dir() {
                self.go_to(Page::Library);
                self.library.add_folder(path, true, context);
            } else {
                self.open(path, context);
            }
        }
        self.library.receive(context);
        self.close_deleted(context);
        self.keys(context);
        self.requests();
        self.editor.settle(context);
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
        let tabs = egui::Frame::new()
            .fill(theme::PANEL)
            .inner_margin(vec2(10.0, 0.0));
        Panel::top("pages")
            .exact_size(32.0)
            .resizable(false)
            .frame(tabs)
            .show(ui, |ui| self.pages(ui));
        let pixels = Library::thumbnail_pixels(ui.pixels_per_point());
        self.library.thumbs.begin(ui.ctx(), pixels);
        match self.page {
            Page::Library => self.library_page(ui),
            Page::Develop => self.develop_page(ui),
        }
        self.editor.ask(ui.ctx());
        self.library.ask(ui.ctx());
        self.library.thumbs.end();
        if self.page == Page::Library && self.library.thumbs.is_idle() && !self.library.is_busy() {
            self.photograph_the_window(ui.ctx());
        }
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

#[cfg(test)]
mod tests;
