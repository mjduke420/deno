//! The library: folders and filters beside a grid of photos, for looking through and rating.

use std::collections::HashMap;
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::thread;

use deno_core::catalog::{Catalog, ColorLabel, Flag, MAX_RATING, Photo, PhotoFilter};
use deno_core::scan::{Outcome, scan};
use deno_core::thumbnails;
use eframe::egui::{
    self, CentralPanel, CollapsingHeader, Color32, ComboBox, Context, Key, Modal, Modifiers, Panel,
    Pos2, ProgressBar, Rect, Response, RichText, ScrollArea, Sense, Stroke, StrokeKind, Ui, vec2,
};

use crate::folders::{Node, tree};
use crate::grid::{Cells, Emphasis, THUMB, paint};
use crate::marks::{self, Mark};
use crate::selection::{Click, Selection};
use crate::thumbs::Thumbs;
use crate::{reading, theme};

const SIDE: f32 = 270.0;
const STRIP: f32 = 104.0;

pub struct Library {
    catalog: Arc<Catalog>,
    thumbs_folder: PathBuf,
    pub thumbs: Thumbs,
    tree: Vec<Node>,
    /// The folder chosen in the tree, or None for all.
    place: Option<Node>,
    min_rating: u8,
    flag: Option<Flag>,
    label: Option<ColorLabel>,
    photos: Vec<Photo>,
    /// The same photos' ids, in the order shown.
    shown: Vec<i64>,
    total: usize,
    pub selection: Selection,
    scroll_to: Option<i64>,
    /// Where a box was begun, from the first cell's corner, and what it adds to.
    boxing: Option<(Pos2, Option<Selection>)>,
    scanning: Option<Scanning>,
    picking: Option<Receiver<Option<PathBuf>>>,
    removing: Option<Node>,
    /// The last thing that happened, for the line at the bottom.
    pub message: Option<String>,
    /// Set by `--timings`.
    pub scroll: Option<f32>,
}

struct Scanning {
    name: String,
    done: Arc<AtomicUsize>,
    of: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    outcome: Receiver<Result<Outcome, String>>,
}

impl Library {
    pub fn new(catalog: Arc<Catalog>, thumbs_folder: PathBuf, window: &Context) -> Self {
        let mut library = Self {
            catalog,
            thumbs: Thumbs::new(thumbs_folder.clone(), window),
            thumbs_folder,
            tree: Vec::new(),
            place: None,
            min_rating: 0,
            flag: None,
            label: None,
            photos: Vec::new(),
            shown: Vec::new(),
            total: 0,
            selection: Selection::default(),
            scroll_to: None,
            boxing: None,
            scanning: None,
            picking: None,
            removing: None,
            message: None,
            scroll: None,
        };
        library.reload_folders();
        library.reload();
        library
    }

    // ---------- what is shown ----------

    fn try_reload(&mut self) -> deno_core::catalog::Result<()> {
        self.photos = self.catalog.photos(&PhotoFilter {
            folder_id: self.place.as_ref().map(|place| place.folder_id),
            directory: self.place.as_ref().map(|place| place.path.clone()),
            min_rating: self.min_rating,
            flag: self.flag,
            color_label: self.label,
            ..Default::default()
        })?;
        self.total = self.catalog.count()?;
        Ok(())
    }

    /// Ask the catalog again. Photos that no longer pass the filter go now, and not the moment
    /// they are rated, which would pull the grid from under the mouse.
    pub fn reload(&mut self) {
        if let Err(error) = self.try_reload() {
            self.message = Some(error.to_string());
        }
        self.shown = self.photos.iter().map(|photo| photo.id).collect();
        self.selection.keep_shown(&self.shown);
    }

    fn reload_folders(&mut self) {
        let found = self
            .catalog
            .folders()
            .and_then(|folders| Ok(tree(&folders, &self.catalog.directories()?)));
        match found {
            Ok(tree) => self.tree = tree,
            Err(error) => self.message = Some(error.to_string()),
        }
        let still_there = |place: &Node| {
            fn has(nodes: &[Node], path: &str) -> bool {
                nodes
                    .iter()
                    .any(|node| node.path == path || has(&node.children, path))
            }
            has(&self.tree, &place.path)
        };
        self.place = self.place.take().filter(still_there);
    }

    pub fn photo(&self, id: i64) -> Option<&Photo> {
        self.photos.iter().find(|photo| photo.id == id)
    }

    /// Fresh from the catalog, whether or not it is shown.
    pub fn stored(&self, path: &Path) -> Option<Photo> {
        self.catalog.photo_by_path(path).ok().flatten()
    }

    pub fn count(&self) -> String {
        match self.selection.len() {
            0 => format!("{} of {} photos", self.shown.len(), self.total),
            chosen => format!(
                "{} of {} photos, {chosen} selected",
                self.shown.len(),
                self.total
            ),
        }
    }

    /// Select a photo and bring it into view.
    pub fn show_photo(&mut self, id: i64) {
        if self.shown.contains(&id) {
            self.selection.only(id);
            self.scroll_to = Some(id);
        }
    }

    // ---------- rating ----------

    pub fn mark(&mut self, ids: &[i64], mark: Mark) {
        if ids.is_empty() {
            return;
        }
        match mark.save(&self.catalog, ids) {
            Ok(changed) => {
                let ids: std::collections::HashSet<_> = ids.iter().collect();
                let marked = self
                    .photos
                    .iter_mut()
                    .filter(|photo| ids.contains(&photo.id));
                marked.for_each(|photo| mark.put_on(photo));
                let photos = if changed == 1 { "photo" } else { "photos" };
                self.message = Some(format!("{changed} {photos}: {}", mark.describe()));
            }
            Err(error) => self.message = Some(format!("Not saved: {error}")),
        }
    }

    fn mark_selected(&mut self, mark: Mark) {
        self.mark(&self.selection.in_order(&self.shown), mark);
    }

    // ---------- folders ----------

    pub fn ask_for_folder(&mut self, window: &Context) {
        if self.picking.is_some() || self.scanning.is_some() {
            return;
        }
        let (sender, receiver) = channel();
        let window = window.clone();
        thread::spawn(move || {
            let dialog = rfd::FileDialog::new().set_title("Add a folder of photos");
            let _ = sender.send(dialog.pick_folder());
            window.request_repaint();
        });
        self.picking = Some(receiver);
    }

    pub fn add_folder(&mut self, folder: PathBuf, window: &Context) {
        if self.scanning.is_some() {
            self.message = Some("Wait for the scan to finish first".into());
            return;
        }
        let (sender, outcome) = channel();
        let scanning = Scanning {
            name: folder
                .file_name()
                .unwrap_or(folder.as_os_str())
                .to_string_lossy()
                .into_owned(),
            done: Arc::default(),
            of: Arc::default(),
            stop: Arc::default(),
            outcome,
        };
        let (done, of) = (scanning.done.clone(), scanning.of.clone());
        let (stop, catalog, window) = (scanning.stop.clone(), self.catalog.clone(), window.clone());
        thread::spawn(move || {
            let outcome = scan(&catalog, &folder, reading::file_info, |now, all| {
                done.store(now, Ordering::Relaxed);
                of.store(all, Ordering::Relaxed);
                window.request_repaint();
                if stop.load(Ordering::Relaxed) {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            });
            let _ = sender.send(outcome.map_err(|error| error.to_string()));
            window.request_repaint();
        });
        self.scanning = Some(scanning);
    }

    /// Hear from what runs in the background.
    pub fn receive(&mut self, window: &Context) {
        if let Some(Ok(answer)) = self.picking.as_ref().map(Receiver::try_recv) {
            self.picking = None;
            if let Some(folder) = answer {
                self.add_folder(folder, window);
            }
        }
        if let Some(Ok(outcome)) = self.scanning.as_ref().map(|scan| scan.outcome.try_recv()) {
            let name = self
                .scanning
                .take()
                .map(|scan| scan.name)
                .unwrap_or_default();
            self.message = Some(match outcome {
                Ok(outcome) => format!("{name}: {}", describe(&outcome)),
                Err(error) => error,
            });
            self.thumbs.retry();
            self.reload_folders();
            self.reload();
        }
    }

    fn remove_folder(&mut self, folder: &Node) {
        let everything = PhotoFilter {
            folder_id: Some(folder.folder_id),
            ..Default::default()
        };
        let photos = self.catalog.photos(&everything);
        let removed = photos.and_then(|photos| {
            self.catalog.remove_folder(folder.folder_id)?;
            Ok(photos)
        });
        match removed {
            Ok(photos) => {
                for photo in &photos {
                    thumbnails::discard(&self.thumbs_folder, Path::new(&photo.path));
                }
                self.message = Some(format!(
                    "{} is no longer in deno. Its files are untouched.",
                    folder.name
                ));
            }
            Err(error) => self.message = Some(error.to_string()),
        }
        self.reload_folders();
        self.reload();
    }

    // ---------- the page ----------

    /// Returns the photo to open in Develop.
    pub fn show(&mut self, ui: &mut Ui) -> Option<i64> {
        // Asked first: the key that closes a menu or the question must not do anything else.
        let has_keys = self.removing.is_none() && !egui::Popup::is_any_open(ui.ctx());
        let side = egui::Frame::new().fill(theme::PANEL).inner_margin(10.0);
        Panel::left("folders")
            .exact_size(SIDE)
            .resizable(false)
            .frame(side)
            .show(ui, |ui| self.side(ui));
        if self.selection.len() > 1 {
            let bar = egui::Frame::new()
                .fill(theme::RAISED)
                .inner_margin(vec2(10.0, 6.0));
            Panel::bottom("selection")
                .resizable(false)
                .frame(bar)
                .show(ui, |ui| self.bar(ui));
        }
        let canvas = egui::Frame::new().fill(theme::CANVAS);
        let mut open = CentralPanel::no_frame()
            .frame(canvas)
            .show(ui, |ui| self.grid(ui))
            .inner;
        self.confirm_removal(ui.ctx());
        if has_keys {
            open = self.keys(ui.ctx()).or(open);
        }
        open
    }

    fn side(&mut self, ui: &mut Ui) {
        let window = ui.ctx().clone();
        egui::Panel::bottom("filters")
            .resizable(false)
            .frame(egui::Frame::new())
            .show_separator_line(false)
            .show(ui, |ui| self.filters(ui));
        ui.horizontal(|ui| {
            ui.label(RichText::new("Folders").strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let free = self.scanning.is_none() && self.picking.is_none();
                let button = egui::Button::new("Add Folder...");
                if ui
                    .add_enabled(free, button)
                    .on_hover_text("Ctrl+O")
                    .clicked()
                {
                    self.ask_for_folder(&window);
                }
            });
        });
        ui.add_space(4.0);
        let mut chosen = None;
        ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            if ui
                .selectable_label(self.place.is_none(), "All folders")
                .clicked()
            {
                chosen = Some(Chosen::Show(None));
            }
            let here = self.place.as_ref().map(|place| place.path.as_str());
            for root in &self.tree {
                branch(ui, root, here, true, &mut chosen);
            }
        });
        match chosen {
            Some(Chosen::Show(place)) => {
                self.place = place;
                self.reload();
                self.scroll_to = self.shown.first().copied();
            }
            Some(Chosen::Scan(node)) => self.add_folder(node.path.into(), &window),
            Some(Chosen::Remove(node)) => self.removing = Some(node),
            None => {}
        }
    }

    fn filters(&mut self, ui: &mut Ui) {
        let before = (self.min_rating, self.flag, self.label);
        ui.add_space(8.0);
        CollapsingHeader::new(RichText::new("Filter").strong())
            .default_open(true)
            .show_unindented(ui, |ui| {
                egui::Grid::new("filter")
                    .num_columns(2)
                    .spacing([12.0, 6.0])
                    .show(ui, |ui| {
                        let named = |rating: u8| match rating {
                            0 => "Any".to_owned(),
                            MAX_RATING => format!("{MAX_RATING} stars"),
                            1 => "1 star or more".to_owned(),
                            stars => format!("{stars} stars or more"),
                        };
                        choose(ui, "Rating", &mut self.min_rating, 0..=MAX_RATING, named);
                        let flags = [None, Some(Flag::Pick), Some(Flag::Reject), Some(Flag::None)];
                        let named =
                            |flag: Option<Flag>| flag.map_or("Any", marks::flag_name).to_owned();
                        choose(ui, "Flag", &mut self.flag, flags, named);
                        let labels = [None].into_iter().chain(ColorLabel::ALL.map(Some));
                        let named = |label: Option<ColorLabel>| match label {
                            None => "Any".to_owned(),
                            label => marks::label_name(label),
                        };
                        choose(ui, "Colour", &mut self.label, labels, named);
                    });
            });
        if before != (self.min_rating, self.flag, self.label) {
            self.reload();
        }
        ui.add_space(6.0);
        if let Some(scan) = &self.scanning {
            let (done, of) = (
                scan.done.load(Ordering::Relaxed),
                scan.of.load(Ordering::Relaxed),
            );
            ui.label(format!("Scanning {}: {done} of {of}", scan.name));
            ui.horizontal(|ui| {
                let share = done as f32 / of.max(1) as f32;
                ui.add(
                    ProgressBar::new(share)
                        .desired_width(170.0)
                        .desired_height(8.0),
                );
                if ui.button("Stop").clicked() {
                    scan.stop.store(true, Ordering::Relaxed);
                }
            });
        }
    }

    fn bar(&mut self, ui: &mut Ui) {
        let mut chosen = None;
        ui.horizontal_wrapped(|ui| {
            ui.label(RichText::new(format!("{} selected", self.selection.len())).strong());
            ui.separator();
            chosen = marks::bar(ui);
        });
        if let Some(mark) = chosen {
            self.mark_selected(mark);
        }
    }

    fn grid(&mut self, ui: &mut Ui) -> Option<i64> {
        if self.shown.is_empty() {
            let text = if self.total == 0 {
                "Add a folder of photos to begin"
            } else {
                "No photos match the filter"
            };
            ui.centered_and_justified(|ui| {
                ui.label(RichText::new(text).size(16.0).color(theme::TEXT_DIM))
            });
            return None;
        }
        let mut open = None;
        let mut area = ScrollArea::vertical().id_salt("photos").auto_shrink(false);
        if let Some(offset) = self.scroll {
            area = area.vertical_scroll_offset(offset);
        }
        area.show_viewport(ui, |ui, view| {
            let cells = Cells::grid(ui.available_width(), self.shown.len());
            let corner = ui.min_rect().min;
            ui.set_min_size(cells.total());
            if let Some(index) = self.scroll_to.take().and_then(|id| self.index_of(id)) {
                ui.scroll_to_rect(cells.rect(index).translate(corner.to_vec2()), None);
            }
            let seen = ui.clip_rect();
            let response = ui.interact(seen, ui.scope_id().with("photos"), Sense::click_and_drag());
            response.widget_info(|| egui::WidgetInfo::labeled(egui::Role::ListBox, true, "Photos"));

            open = self.point(ui, &response, &cells, corner);
            for index in cells.covered(view) {
                self.paint(ui, index, &cells, corner);
            }
            // A screenful either way, ready before it is scrolled to.
            for ahead in [
                view.translate(vec2(0.0, view.height())),
                view.translate(vec2(0.0, -view.height())),
            ] {
                for index in cells.covered(ahead) {
                    self.thumbs.soon(&self.photos[index].path);
                }
            }
            if let (Some((start, _)), Some(now)) = (&self.boxing, ui.ctx().pointer_latest_pos()) {
                let drawn = Rect::from_two_pos(*start + corner.to_vec2(), now);
                let painter = ui.painter();
                painter.rect_filled(
                    drawn,
                    0.0,
                    Color32::from_rgba_unmultiplied(0x4a, 0x90, 0xd9, 40),
                );
                painter.rect_stroke(
                    drawn,
                    0.0,
                    Stroke::new(1.0, theme::ACCENT),
                    StrokeKind::Inside,
                );
            }
        });
        open
    }

    fn index_of(&self, id: i64) -> Option<usize> {
        self.shown.iter().position(|shown| *shown == id)
    }

    fn paint(&mut self, ui: &Ui, index: usize, cells: &Cells, corner: Pos2) {
        let photo = &self.photos[index];
        let emphasis = Emphasis {
            selected: self.selection.contains(photo.id),
            current: self.selection.current() == Some(photo.id),
        };
        let cell = cells.rect(index).translate(corner.to_vec2());
        paint(ui.painter(), cell, photo, &mut self.thumbs, emphasis);
    }

    /// Everything the mouse does in the grid.
    fn point(
        &mut self,
        ui: &mut Ui,
        response: &Response,
        cells: &Cells,
        corner: Pos2,
    ) -> Option<i64> {
        let mut open = None;
        let mouse = response.interact_pointer_pos().or(response.hover_pos());
        let under = mouse.and_then(|mouse| cells.at(mouse - corner.to_vec2()));
        let under = under.map(|index| self.shown[index]);
        let keys = ui.input(|input| input.modifiers);

        if response.clicked() {
            match under {
                Some(id) => {
                    let how = match keys {
                        keys if keys.shift => Click::Range,
                        keys if keys.command => Click::Toggle,
                        _ => Click::Only,
                    };
                    self.selection.click(&self.shown, id, how);
                }
                None if !keys.command && !keys.shift => self.selection.clear(),
                None => {}
            }
        }
        if response.double_clicked() {
            open = under;
        }
        if response.secondary_clicked() {
            match under {
                Some(id) => self.selection.right_click(id),
                None => self.selection.clear(),
            }
        }
        if response.drag_started_by(egui::PointerButton::Primary) {
            let start = ui.input(|input| input.pointer.press_origin()).or(mouse);
            let before = keys.command.then(|| self.selection.clone());
            self.boxing = start.map(|start| (start - corner.to_vec2(), before));
        }
        if let Some((start, before)) = &self.boxing {
            if response.dragged()
                && let Some(mouse) = mouse
            {
                let drawn = Rect::from_two_pos(*start, mouse - corner.to_vec2());
                let covered = cells
                    .covered(drawn)
                    .into_iter()
                    .map(|index| self.shown[index]);
                self.selection
                    .boxed(before.as_ref(), &covered.collect::<Vec<_>>());
                // At the edge, the grid moves along.
                let past = (response.rect.top() - mouse.y).max(0.0)
                    - (mouse.y - response.rect.bottom()).max(0.0);
                if past != 0.0 {
                    ui.scroll_with_delta(vec2(0.0, past.clamp(-40.0, 40.0)));
                    ui.ctx().request_repaint();
                }
            } else {
                self.boxing = None;
            }
        }

        let menu = response.context_menu(|ui| {
            let ids = self.selection.in_order(&self.shown);
            if ids.is_empty() {
                ui.close();
                return;
            }
            if ids.len() == 1 {
                if ui.button("Open in Develop").clicked() {
                    open = ids.first().copied();
                }
            } else {
                ui.label(RichText::new(format!("{} photos", ids.len())).strong());
            }
            ui.separator();
            self.menu(ui, &ids);
        });
        if menu.is_none()
            && self.boxing.is_none()
            && let Some(photo) = under.and_then(|id| self.photo(id))
        {
            let text = notes(photo);
            response.clone().on_hover_text_at_pointer(text);
        }
        open
    }

    /// The marks for these photos, in a right-click menu.
    pub fn menu(&mut self, ui: &mut Ui, ids: &[i64]) {
        let photos: HashMap<i64, &Photo> =
            self.photos.iter().map(|photo| (photo.id, photo)).collect();
        let photos: Vec<&Photo> = ids
            .iter()
            .filter_map(|id| photos.get(id).copied())
            .collect();
        if let Some(mark) = marks::menu(ui, &photos) {
            self.mark(ids, mark);
        }
    }

    fn keys(&mut self, context: &Context) -> Option<i64> {
        if context.text_edit_focused() {
            return None;
        }
        if let Some(mark) = Mark::pressed(context) {
            self.mark_selected(mark);
        }
        let (all, none, enter) = context.input_mut(|input| {
            (
                input.consume_key(Modifiers::COMMAND, Key::A),
                input.key_pressed(Key::Escape),
                input.key_pressed(Key::Enter),
            )
        });
        if all {
            self.selection.all(&self.shown);
        }
        if none {
            self.selection.clear();
        }
        let columns = Cells::grid(context.content_rect().width() - SIDE, 0).columns;
        self.step_by_keys(context, columns);
        // Enter also presses whatever button has the focus.
        let free = context.memory(|memory| memory.focused().is_none());
        (enter && free).then(|| self.selection.current()).flatten()
    }

    fn step_by_keys(&mut self, context: &Context, columns: usize) -> Option<i64> {
        let row = columns as isize;
        let (by, extend) = context.input(|input| {
            let presses = |key| input.num_presses(key) as isize;
            let sideways = presses(Key::ArrowRight) - presses(Key::ArrowLeft);
            let rows = presses(Key::ArrowDown) - presses(Key::ArrowUp);
            (sideways + rows * row, input.modifiers.shift)
        });
        if by == 0 {
            return None;
        }
        let to = self.selection.step(&self.shown, by, extend);
        self.scroll_to = to;
        to
    }

    fn confirm_removal(&mut self, context: &Context) {
        let Some(folder) = self.removing.clone() else {
            return;
        };
        let modal = Modal::new(egui::Id::unique("remove folder")).show(context, |ui| {
            ui.set_width(380.0);
            ui.heading(format!("Remove {} from deno?", folder.name));
            ui.add_space(6.0);
            ui.label("Its stars, flags, labels and edits are forgotten. The photos themselves stay where they are.");
            ui.add_space(12.0);
            ui.horizontal(|ui| {
                let cancel = ui.button("Cancel");
                if ui.memory(|memory| memory.focused().is_none()) {
                    cancel.request_focus();
                }
                if cancel.clicked() {
                    self.removing = None;
                }
                if ui.button("Remove").clicked() {
                    self.removing = None;
                    self.remove_folder(&folder);
                }
            });
        });
        if modal.should_close() {
            self.removing = None;
        }
    }

    // ---------- the strip under a photo ----------

    /// The same photos in one row. Returns the one to open.
    pub fn strip(&mut self, ui: &mut Ui, open: Option<i64>) -> Option<i64> {
        let mut chosen = None;
        ui.style_mut().always_scroll_the_only_direction = true;
        ScrollArea::horizontal()
            .id_salt("strip")
            .auto_shrink(false)
            .show_viewport(ui, |ui, view| {
                let cells = Cells::strip(STRIP, self.shown.len());
                let corner = ui.min_rect().min;
                ui.set_min_size(cells.total());
                if let Some(index) = self.scroll_to.take().and_then(|id| self.index_of(id)) {
                    let cell = cells.rect(index).translate(corner.to_vec2());
                    ui.scroll_to_rect(cell, Some(egui::Align::Center));
                }
                let response =
                    ui.interact(ui.clip_rect(), ui.scope_id().with("strip"), Sense::click());
                response.widget_info(|| {
                    egui::WidgetInfo::labeled(egui::Role::ListBox, true, "Filmstrip")
                });
                let mouse = response.interact_pointer_pos().or(response.hover_pos());
                let under = mouse.and_then(|mouse| cells.at(mouse - corner.to_vec2()));
                let under = under.map(|index| self.shown[index]);
                if response.clicked()
                    && let Some(id) = under
                {
                    self.selection.only(id);
                    chosen = Some(id);
                }
                if response.secondary_clicked()
                    && let Some(id) = under
                {
                    self.selection.only(id);
                }
                response.context_menu(|ui| {
                    if let Some(id) = self.selection.current() {
                        self.menu(ui, &[id]);
                    }
                });
                for index in cells.covered(view) {
                    let photo = &self.photos[index];
                    let emphasis = Emphasis {
                        selected: self.selection.contains(photo.id),
                        current: open == Some(photo.id),
                    };
                    let cell = cells.rect(index).translate(corner.to_vec2());
                    paint(ui.painter(), cell, photo, &mut self.thumbs, emphasis);
                }
            });
        chosen
    }

    /// Left and right in Develop, and the rating keys for the open photo.
    pub fn strip_keys(&mut self, context: &Context, open: Option<i64>) -> Option<i64> {
        if context.text_edit_focused() || egui::Popup::is_any_open(context) {
            return None;
        }
        if let (Some(mark), Some(id)) = (Mark::pressed(context), open) {
            self.mark(&[id], mark);
        }
        // A slider that was just used has the arrow keys.
        if context.memory(|memory| memory.focused().is_some()) {
            return None;
        }
        self.step_by_keys(context, 0)
    }

    pub const STRIP_HEIGHT: f32 = STRIP + 14.0;

    pub fn thumbnail_pixels(density: f32) -> usize {
        ((THUMB * density).ceil() as usize).min(thumbnails::SIZE)
    }

    pub fn is_busy(&self) -> bool {
        self.scanning.is_some()
    }

    /// How far down the grid goes, for `--timings`.
    pub fn grid_height(&self, width: f32) -> f32 {
        Cells::grid(width - SIDE, self.shown.len()).total().y
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        if let Some(scan) = &self.scanning {
            scan.stop.store(true, Ordering::Relaxed);
        }
    }
}

enum Chosen {
    Show(Option<Node>),
    Scan(Node),
    Remove(Node),
}

fn branch(ui: &mut Ui, node: &Node, here: Option<&str>, root: bool, chosen: &mut Option<Chosen>) {
    let mut name = |ui: &mut Ui| {
        let response = ui.selectable_label(here == Some(&node.path), &node.name);
        let response = response.on_hover_text(&node.path);
        if response.clicked() {
            *chosen = Some(Chosen::Show(Some(node.clone())));
        }
        response.context_menu(|ui| {
            if ui.button("Look for new photos").clicked() {
                *chosen = Some(Chosen::Scan(node.clone()));
            }
            if root && ui.button("Remove from deno...").clicked() {
                *chosen = Some(Chosen::Remove(node.clone()));
            }
        });
    };
    if node.children.is_empty() {
        ui.horizontal(|ui| {
            ui.add_space(ui.spacing().indent);
            name(ui);
        });
        return;
    }
    let id = ui.make_persistent_id(&node.path);
    let state =
        egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, root);
    state.show_header(ui, name).body(|ui| {
        for child in &node.children {
            branch(ui, child, here, false, chosen);
        }
    });
}

fn choose<T: Copy + PartialEq>(
    ui: &mut Ui,
    name: &str,
    value: &mut T,
    choices: impl IntoIterator<Item = T>,
    named: impl Fn(T) -> String,
) {
    let label = ui.label(name);
    let combo = ComboBox::from_id_salt(name)
        .width(150.0)
        .selected_text(named(*value));
    let shown = combo.show_ui(ui, |ui| {
        for choice in choices {
            ui.selectable_value(value, choice, named(choice));
        }
    });
    shown.response.labelled_by(label.id);
    ui.end_row();
}

fn describe(outcome: &Outcome) -> String {
    let parts = [
        (outcome.added, "new"),
        (outcome.updated, "changed"),
        (outcome.missing, "missing"),
        (outcome.failed, "could not be read"),
    ];
    let parts: Vec<String> = parts
        .iter()
        .filter(|(count, _)| *count > 0)
        .map(|(count, what)| format!("{count} {what}"))
        .collect();
    let stopped = if outcome.cancelled {
        ", stopped early"
    } else {
        ""
    };
    if parts.is_empty() {
        format!("nothing new{stopped}")
    } else {
        parts.join(", ") + stopped
    }
}

fn notes(photo: &Photo) -> String {
    let info = &photo.info;
    let exposure = [
        info.focal_length_mm.map(|length| format!("{length:.0} mm")),
        info.aperture.map(|stop| format!("f/{stop:.1}")),
        info.iso.map(|iso| format!("ISO {iso:.0}")),
    ];
    let exposure: Vec<String> = exposure.into_iter().flatten().collect();
    let lines = [
        Some(photo.filename.clone()),
        info.captured_at.clone(),
        info.lens_model.clone(),
        (!exposure.is_empty()).then(|| exposure.join("   ")),
    ];
    let lines: Vec<String> = lines.into_iter().flatten().collect();
    lines.join("\n")
}

#[cfg(test)]
mod tests;
