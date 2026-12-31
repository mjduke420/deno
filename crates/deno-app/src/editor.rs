//! What is done to the open photo: its settings, saved as they change, with undo, presets, and
//! copying to other photos. Knows nothing of how it looks.

use std::sync::Arc;
use std::time::{Duration, Instant};

use deno_core::catalog::{Catalog, Error, Preset};
use deno_core::presets::seed_builtin;
use deno_core::settings::{ENGINE_CURRENT, EditState};
use deno_engine::{Lens, Tones};
use eframe::egui::{Button, ComboBox, Context, Key, Modifiers, Ui};

use crate::ask::{self, Named};
use crate::history::History;
use crate::panels::{Pages, basic, color, curve, denoise, detail, histogram, section};

/// How long to wait after the catalog could not be written.
const RETRY: Duration = Duration::from_secs(2);

pub struct Editor {
    catalog: Arc<Catalog>,
    open: Option<Open>,
    pub shows_before: bool,
    pages: Pages,
    presets: Vec<Preset>,
    preset: Option<i64>,
    question: Option<Question>,
    copied: Option<EditState>,
    pub message: Option<String>,
    /// Something went wrong, and not just happened.
    pub is_warning: bool,
    /// What the denoiser is doing for the open photo, or why it can't, shown in its panel.
    pub denoise_note: Option<String>,
}

struct Open {
    /// None if it is not in the catalog, which keeps the edits.
    id: Option<i64>,
    lens: Lens,
    history: History,
    saved: EditState,
    retry: Option<Instant>,
}

enum Question {
    NamePreset(String),
    DeletePreset(Preset),
}

impl Editor {
    pub fn new(catalog: Arc<Catalog>) -> Self {
        let mut editor = Self {
            catalog,
            open: None,
            shows_before: false,
            pages: Pages::default(),
            presets: Vec::new(),
            preset: None,
            question: None,
            copied: None,
            message: None,
            is_warning: false,
            denoise_note: None,
        };
        if let Err(error) = seed_builtin(&editor.catalog) {
            editor.warn(error.to_string());
        }
        editor.reload_presets();
        editor
    }

    fn say(&mut self, text: impl Into<String>) {
        self.message = Some(text.into());
        self.is_warning = false;
    }

    fn warn(&mut self, text: impl Into<String>) {
        self.message = Some(text.into());
        self.is_warning = true;
    }

    // ---------- the open photo ----------

    /// Go on to another photo, which starts with the edits it has in the catalog.
    pub fn open(&mut self, id: Option<i64>, lens: Lens) {
        self.close();
        self.message = None;
        let stored = id.map_or(Ok(EditState::default()), |id| self.catalog.edits(id));
        let mut id = id;
        let mut edits = stored.unwrap_or_else(|error| {
            // Without knowing them, saving would overwrite them.
            id = None;
            self.warn(format!("Its edits could not be read: {error}"));
            EditState::default()
        });
        if edits.tone.engine != ENGINE_CURRENT {
            edits.tone.engine = ENGINE_CURRENT;
            self.warn("Edited with an older engine, so it looks different here");
        }
        self.open = Some(Open {
            id,
            lens,
            saved: edits.clone(),
            history: History::new(edits),
            retry: None,
        });
    }

    pub fn close(&mut self) {
        self.flush();
        self.open = None;
        self.preset = None;
        self.shows_before = false;
        if matches!(self.question, Some(Question::NamePreset(_))) {
            self.question = None;
        }
    }

    /// The photo is no longer in the catalog, and its edits are forgotten.
    pub fn forget(&mut self) {
        if let Some(open) = &mut self.open {
            open.id = None;
        }
        self.close();
    }

    pub fn photo(&self) -> Option<i64> {
        self.open.as_ref()?.id
    }

    pub fn is_kept(&self) -> bool {
        self.open.as_ref().is_none_or(|open| open.id.is_some())
    }

    /// The settings to show the photo with.
    pub fn shown(&self) -> EditState {
        match &self.open {
            Some(open) if !self.shows_before => open.history.edits.clone(),
            _ => EditState::default(),
        }
    }

    /// The open photo's edits, even while the photo is shown as it was before them.
    pub fn edits(&self) -> Option<&EditState> {
        Some(&self.open.as_ref()?.history.edits)
    }

    /// For `--timings`: other edits, which are never saved.
    pub fn try_out(&mut self, edits: EditState) {
        if let Some(open) = &mut self.open {
            open.id = None;
            open.history.edits = edits;
        }
    }

    /// To be called every frame: keeps a change once it has come to rest.
    pub fn settle(&mut self, window: &Context) {
        let Some(open) = &mut self.open else {
            return;
        };
        let held = window.input(|input| input.pointer.any_down());
        if let Some(wait) = open.history.settle(Instant::now(), held) {
            window.request_repaint_after(wait);
            return;
        }
        match open.retry {
            Some(at) if at > Instant::now() => window.request_repaint_after(RETRY),
            _ => self.save(),
        }
    }

    /// Save now, for instance because the photo is about to be closed.
    pub fn flush(&mut self) {
        if let Some(open) = &mut self.open {
            open.history.record();
        }
        self.save();
    }

    fn save(&mut self) {
        let Some(open) = &mut self.open else {
            return;
        };
        let Some(id) = open.id.filter(|_| open.history.edits != open.saved) else {
            return;
        };
        match self.catalog.save_edits(id, &open.history.edits) {
            Ok(()) => {
                open.saved = open.history.edits.clone();
                if open.retry.take().is_some() {
                    self.say("Edits saved");
                }
            }
            Err(error) => {
                if matches!(error, Error::NoSuchPhoto(_)) {
                    open.id = None; // trying again would not help
                }
                open.retry = Some(Instant::now() + RETRY);
                self.warn(format!("Edits not saved: {error}"));
            }
        }
    }

    fn change(&mut self, edits: EditState) {
        if let Some(open) = &mut self.open {
            open.history.change(edits);
            self.shows_before = false;
            self.save();
        }
    }

    /// Back to how the photo first opened. Undo brings the edits back.
    pub fn reset(&mut self) {
        self.change(EditState::default());
    }

    pub fn undo(&mut self) {
        if let Some(open) = &mut self.open {
            open.history.undo();
            self.save();
        }
    }

    pub fn redo(&mut self) {
        if let Some(open) = &mut self.open {
            open.history.redo();
            self.save();
        }
    }

    // ---------- copying ----------

    /// Copy the settings of a photo in the catalog, or None for the open one that isn't in it.
    pub fn copy(&mut self, id: Option<i64>) {
        self.flush();
        let edits = match (&self.open, id) {
            (Some(open), id) if open.id == id => Ok(open.history.edits.clone()),
            (_, Some(id)) => self.catalog.edits(id),
            (None, None) => return self.say("Select the photo to copy settings from"),
            (Some(_), None) => return,
        };
        match edits {
            Ok(edits) => {
                self.copied = Some(edits);
                self.say("Settings copied");
            }
            Err(error) => self.warn(error.to_string()),
        }
    }

    pub fn can_paste(&self) -> bool {
        self.copied.is_some()
    }

    /// Give photos the copied look. Whether they are denoised stays their own.
    pub fn paste(&mut self, ids: &[i64], with_open: bool) {
        let Some(copied) = self.copied.clone() else {
            return self.say("Copy settings from a photo first");
        };
        if ids.is_empty() && !with_open {
            return self.say("Select the photos to paste onto");
        }
        self.flush();
        let engine = copied.tone.engine;
        let onto = |old: &EditState| {
            let mut new = copied.merged_with(old);
            new.tone.engine = engine;
            new
        };
        let open = self.photo();
        let others = ids.iter().filter(|id| Some(**id) != open);
        let others: Result<Vec<_>, _> = others
            .map(|id| Ok((*id, onto(&self.catalog.edits(*id)?))))
            .collect();
        if let Err(error) = others.and_then(|others| self.catalog.save_all_edits(&others)) {
            return self.warn(format!("Nothing pasted: {error}"));
        }
        let count = ids.len().max(1);
        let photos = if count == 1 { "photo" } else { "photos" };
        self.say(format!("Settings pasted onto {count} {photos}"));
        if (with_open || ids.iter().any(|id| Some(*id) == open))
            && let Some(open) = &self.open
        {
            self.change(onto(&open.history.edits));
        }
    }

    // ---------- presets ----------

    fn reload_presets(&mut self) {
        match self.catalog.presets() {
            Ok(presets) => self.presets = presets,
            Err(error) => self.warn(error.to_string()),
        }
        let known = |id: &i64| self.presets.iter().any(|preset| preset.id == *id);
        self.preset = self.preset.filter(known);
    }

    fn apply_preset(&mut self, id: i64) {
        self.preset = Some(id);
        let preset = self.presets.iter().find(|preset| preset.id == id);
        if let (Some(preset), Some(open)) = (preset, &self.open) {
            let edits = preset.edits().merged_with(&open.history.edits);
            self.change(edits);
        }
    }

    fn save_preset(&mut self, name: &str) {
        let Some(open) = &self.open else {
            return;
        };
        match self.catalog.save_preset(name, &open.history.edits) {
            Ok(id) => {
                self.reload_presets();
                self.preset = Some(id);
                self.say(format!("Preset {name} saved"));
            }
            Err(error) => self.warn(error.to_string()),
        }
    }

    pub fn is_asking(&self) -> bool {
        self.question.is_some()
    }

    /// The question on screen, if there is one.
    pub fn ask(&mut self, window: &Context) {
        match &mut self.question {
            None => {}
            Some(Question::NamePreset(text)) => {
                let presets = &self.presets;
                let known = |name: &str| {
                    let same = |preset: &Preset| preset.name.eq_ignore_ascii_case(name);
                    let known = presets.iter().any(same);
                    known.then_some("Replaces the preset with this name.")
                };
                match ask::name(window, "Save the current settings as a preset", text, known) {
                    None => {}
                    Some(Named::Cancelled) => self.question = None,
                    Some(Named::Name(name)) => {
                        self.question = None;
                        self.save_preset(&name);
                    }
                }
            }
            Some(Question::DeletePreset(preset)) => {
                let preset = preset.clone();
                let answer = ask::ask(
                    window,
                    &format!("Delete the preset {}?", preset.name),
                    |ui| {
                        ui.label("Photos it was used on keep their settings.");
                    },
                    &["Cancel", "Delete"],
                );
                if answer.is_some() {
                    self.question = None;
                }
                if answer == Some(1) {
                    match self.catalog.delete_preset(preset.id) {
                        Ok(()) => self.say(format!("Preset {} deleted", preset.name)),
                        Err(error) => self.warn(error.to_string()),
                    }
                    self.reload_presets();
                }
            }
        }
    }

    // ---------- the panels ----------

    pub fn show(&mut self, ui: &mut Ui, tones: Option<&Tones>) {
        histogram::show(ui, tones);
        ui.add_space(4.0);
        ui.add_enabled_ui(self.open.is_some(), |ui| {
            self.preset_panel(ui);
            let Some(open) = &mut self.open else {
                // As they will be, to look at.
                let mut edits = EditState::default();
                panels(ui, &mut edits, &Lens::default(), &mut self.pages, None);
                return;
            };
            let before = open.history.edits.clone();
            let note = self.denoise_note.as_deref();
            panels(
                ui,
                &mut open.history.edits,
                &open.lens,
                &mut self.pages,
                note,
            );
            if open.history.edits != before {
                self.shows_before = false;
            }
        });
    }

    fn preset_panel(&mut self, ui: &mut Ui) {
        let mut apply = None;
        section(ui, "Presets", true, |ui| {
            let chosen = self
                .presets
                .iter()
                .find(|preset| Some(preset.id) == self.preset)
                .cloned();
            let name = chosen.as_ref().map_or("None", |preset| &preset.name);
            let combo = ComboBox::from_id_salt("preset").width(ui.available_width());
            let combo = combo.selected_text(name).show_ui(ui, |ui| {
                for preset in &self.presets {
                    let is_chosen = Some(preset.id) == self.preset;
                    if ui.selectable_label(is_chosen, &preset.name).clicked() {
                        apply = Some(preset.id);
                    }
                }
            });
            ui.ctx()
                .accesskit_node_builder(combo.response.id, |node| node.set_label("Preset"));
            ui.horizontal(|ui| {
                if ui.button("Save Preset...").clicked() {
                    self.question = Some(Question::NamePreset(String::new()));
                }
                let delete = ui.add_enabled(chosen.is_some(), Button::new("Delete Preset..."));
                if delete.clicked() {
                    self.question = chosen.map(Question::DeletePreset);
                }
            });
        });
        if let Some(id) = apply {
            self.apply_preset(id);
        }
        let edits = self.open.as_ref().map(|open| &open.history.edits);
        let can_reset = edits.is_some_and(|edits| !edits.is_default());
        let reset = Button::new("Reset").min_size([ui.available_width(), 24.0].into());
        let reset = ui.add_enabled(can_reset, reset);
        if reset
            .on_hover_text("Put back every setting (Ctrl+Shift+R). Ctrl+Z brings them back.")
            .clicked()
        {
            self.reset();
            self.preset = None;
        }
        ui.add_space(4.0);
    }

    /// The keys that work on the open photo.
    pub fn keys(&mut self, context: &Context) {
        if self.open.is_none() {
            return;
        }
        let shifted = Modifiers::COMMAND | Modifiers::SHIFT;
        // With Shift first: the other pattern would match it too.
        let (redo, undo, reset, before) = context.input_mut(|input| {
            (
                input.consume_key(shifted, Key::Z) || input.consume_key(Modifiers::COMMAND, Key::Y),
                input.consume_key(Modifiers::COMMAND, Key::Z),
                input.consume_key(shifted, Key::R),
                input.consume_key(Modifiers::NONE, Key::Backslash),
            )
        });
        if undo {
            self.undo();
        }
        if redo {
            self.redo();
        }
        if reset {
            self.reset();
        }
        if before {
            self.shows_before = !self.shows_before;
        }
    }
}

fn panels(ui: &mut Ui, edits: &mut EditState, lens: &Lens, pages: &mut Pages, note: Option<&str>) {
    basic::show(ui, &mut edits.tone);
    curve::show(ui, &mut edits.look, &mut pages.channel);
    color::mixer(ui, &mut edits.look, &mut pages.mixer);
    color::grading(ui, &mut edits.look, &mut pages.zone);
    detail::detail(ui, &mut edits.look);
    let (enabled, amount) = (&mut edits.denoise_enabled, &mut edits.denoise_amount);
    denoise::show(ui, enabled, amount, note);
    detail::lens(ui, &mut edits.lens, lens);
    color::calibration(ui, &mut edits.look);
}

#[cfg(test)]
mod tests;
