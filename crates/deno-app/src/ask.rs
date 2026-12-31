//! A question over the window.

use eframe::egui::{Context, Id, Modal, Ui};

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
