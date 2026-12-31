//! A question over the window.

use eframe::egui::{Context, Id, Key, Modal, TextEdit, Ui};

/// Returns which button was pressed. The first one changes nothing: it has the focus, so a stray
/// Enter picks it, and so do Esc and a click beside the question.
pub fn ask(
    window: &Context,
    heading: &str,
    body: impl FnOnce(&mut Ui),
    buttons: &[&str],
) -> Option<usize> {
    let id = Id::unique(("question", heading));
    let frame = window.cumulative_frame_nr();
    // On screen for the first time, whatever had the focus before.
    let last = window.data_mut(|data| std::mem::replace(data.get_temp_mut_or(id, 0), frame));
    let is_new = last + 1 < frame;
    let mut answer = None;
    let modal = Modal::new(id).show(window, |ui| {
        ui.set_width(400.0);
        ui.heading(heading);
        ui.add_space(6.0);
        body(ui);
        ui.add_space(12.0);
        ui.horizontal(|ui| {
            for (index, name) in buttons.iter().enumerate() {
                let button = ui.button(*name);
                let unfocused = ui.memory(|memory| memory.focused().is_none());
                if index == 0 && (is_new || unfocused) {
                    button.request_focus();
                }
                if button.clicked() {
                    answer = Some(index);
                }
            }
        });
    });
    answer.or(modal.should_close().then_some(0))
}

pub enum Named {
    Cancelled,
    /// Trimmed, and not empty.
    Name(String),
}

/// Ask for a name. `note` says something about the one typed so far.
pub fn name(
    window: &Context,
    heading: &str,
    text: &mut String,
    note: impl Fn(&str) -> Option<&'static str>,
) -> Option<Named> {
    let mut answer = None;
    let modal = Modal::new(Id::unique(("name", heading))).show(window, |ui| {
        ui.set_width(320.0);
        ui.heading(heading);
        ui.add_space(6.0);
        let field = ui.add(TextEdit::singleline(text).desired_width(f32::INFINITY));
        ui.ctx()
            .accesskit_node_builder(field.id, |node| node.set_label("Name"));
        let entered = field.lost_focus() && ui.input(|input| input.key_pressed(Key::Enter));
        if !entered && ui.memory(|memory| memory.focused().is_none()) {
            field.request_focus();
        }
        let typed = text.trim();
        ui.label(note(typed).unwrap_or_default());
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui.button("Cancel").clicked() {
                answer = Some(Named::Cancelled);
            }
            let save = ui.add_enabled_ui(!typed.is_empty(), |ui| ui.button("Save").clicked());
            if (save.inner || entered) && !typed.is_empty() {
                answer = Some(Named::Name(typed.to_owned()));
            }
        });
    });
    answer.or(modal.should_close().then_some(Named::Cancelled))
}
