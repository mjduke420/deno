use super::*;
use deno_core::catalog::{FileInfo, PhotoFilter};
use eframe::egui::accesskit::Role;
use eframe::egui::{Event, PointerButton, Pos2, ScrollArea, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::{NodeT, Queryable};
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::Path;

fn catalog(count: usize) -> (Arc<Catalog>, Vec<i64>) {
    let catalog = Arc::new(Catalog::in_memory().unwrap());
    let shoot = catalog.add_folder(Path::new("/library")).unwrap();
    let add = |n| {
        let path = format!("/library/{n}.CR3");
        let info = FileInfo::default();
        catalog
            .upsert_photo(shoot, Path::new(&path), &info)
            .unwrap()
    };
    let ids = (0..count).map(add).collect();
    (catalog, ids)
}

fn brighter(by: f64) -> EditState {
    let mut edits = EditState::default();
    edits.tone.exposure = by;
    edits
}

/// Every panel at full height, with the first photo open.
fn harness(catalog: &Arc<Catalog>, id: i64) -> Harness<'static, Editor> {
    let mut editor = Editor::new(catalog.clone());
    editor.open(Some(id), Lens::default());
    let mut harness = Harness::builder()
        .with_size(vec2(500.0, 3000.0)) // room for the questions
        .with_step_dt(1.0 / 60.0)
        .build_ui_state(
            |ui, editor: &mut Editor| {
                editor.settle(&ui.ctx().clone());
                editor.keys(&ui.ctx().clone());
                ScrollArea::vertical().show(ui, |ui| editor.show(ui, None));
                editor.ask(ui.ctx());
            },
            editor,
        );
    for closed in ["Color Grading", "Detail", "Calibration"] {
        // The heading comes before the slider of the same name.
        let heading = harness.get_all_by_label(closed).next().unwrap();
        heading.click();
        harness.run_steps(30);
    }
    harness
}

fn button(harness: &mut Harness<Editor>, pos: Pos2, pressed: bool) {
    harness.event(Event::PointerMoved(pos));
    harness.event(Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Default::default(),
    });
    harness.step();
}

fn drag(harness: &mut Harness<Editor>, from: Pos2, to: Pos2) {
    button(harness, from, true);
    harness.event(Event::PointerMoved(to));
    harness.step();
    button(harness, to, false);
}

fn click(harness: &mut Harness<Editor>, label: &str) {
    harness.get_by_label(label).click();
    harness.run_steps(3);
}

/// Time for a change to come to rest. The clock is the real one.
fn rest(harness: &mut Harness<Editor>) {
    std::thread::sleep(Duration::from_millis(420));
    harness.run_steps(2);
}

fn edits(editor: &Editor) -> &EditState {
    &editor.open.as_ref().unwrap().history.edits
}

/// Names of the settings that are not at their default.
fn changed(edits: &EditState) -> BTreeSet<String> {
    fn compare(name: &str, ours: &Value, start: &Value, found: &mut BTreeSet<String>) {
        match (ours, start) {
            (Value::Object(ours), Value::Object(start)) => {
                for (key, value) in ours {
                    compare(&format!("{name}.{key}"), value, &start[key], found);
                }
            }
            (Value::Array(ours), Value::Array(start)) if !name.contains(".curve_") => {
                for (index, (ours, start)) in ours.iter().zip(start).enumerate() {
                    compare(&format!("{name}.{index}"), ours, start, found);
                }
            }
            _ if ours != start => _ = found.insert(name.to_owned()),
            _ => {}
        }
    }
    let json = |edits: &EditState| serde_json::from_str(&edits.to_json()).unwrap();
    let mut found = BTreeSet::new();
    compare("", &json(edits), &json(&EditState::default()), &mut found);
    found
}

/// Every setting there is, by name.
fn all_settings() -> BTreeSet<String> {
    fn names(name: &str, value: &Value, found: &mut BTreeSet<String>) {
        match value {
            Value::Object(fields) => fields
                .iter()
                .for_each(|(key, value)| names(&format!("{name}.{key}"), value, found)),
            Value::Array(items) if !name.contains(".curve_") => items
                .iter()
                .enumerate()
                .for_each(|(index, value)| names(&format!("{name}.{index}"), value, found)),
            _ => _ = found.insert(name.to_owned()),
        }
    }
    let mut found = BTreeSet::new();
    let edits = serde_json::from_str(&EditState::default().to_json()).unwrap();
    names("", &edits, &mut found);
    found
}

#[test]
fn every_setting_has_a_control_that_moves_only_it() {
    let (catalog, ids) = catalog(1);
    let mut harness = harness(&catalog, ids[0]);
    let mut reached = BTreeSet::new();
    let tabs = [
        ("Hue", "Shadows", "RGB"),
        ("Saturation", "Mids", "Red"),
        ("Luminance", "Highs", "Green"),
        ("Luminance", "Global", "Blue"),
    ];
    for (mixer, zone, channel) in tabs {
        for tab in [mixer, zone, channel] {
            // Tabs are the only ones of these names that are buttons.
            let tab = harness
                .get_all_by_label(tab)
                .find(|node| node.accesskit_node().role() == Role::Button)
                .unwrap();
            tab.click();
            harness.run_steps(3);
        }
        let sliders: Vec<(String, Pos2)> = harness
            .get_all_by_role(Role::Slider)
            .map(|node| {
                let label = node.accesskit_node().label().unwrap_or_default();
                (label, node.rect().center())
            })
            .collect();
        for (label, middle) in &sliders {
            if label.starts_with("Color wheel") {
                drag(&mut harness, *middle, *middle + vec2(-20.0, 30.0));
                let found = changed(edits(harness.state()));
                assert_eq!(found.len(), 2, "{label}: {found:?}");
                reached.extend(found);
            } else {
                drag(&mut harness, *middle, *middle + vec2(25.0, 0.0));
                let found = changed(edits(harness.state()));
                assert_eq!(found.len(), 1, "{label}: {found:?}");
                reached.extend(found);
            }
            harness.state_mut().reset();
            harness.run_steps(30); // so that the next one is no double-click
        }
        let curve = harness.get_by_label("Curve").rect().center();
        drag(&mut harness, curve, curve - vec2(0.0, 30.0));
        let found = changed(edits(harness.state()));
        assert_eq!(found.len(), 1, "{found:?}");
        reached.extend(found);
        harness.state_mut().reset();
        harness.run_steps(30);
    }
    click(&mut harness, "Remove Chromatic Aberration");
    reached.extend(changed(edits(harness.state())));
    harness.state_mut().reset();
    harness.run_steps(30);
    click(&mut harness, "Enable Denoise");
    reached.extend(changed(edits(harness.state())));

    let missing: Vec<_> = all_settings().difference(&reached).cloned().collect();
    // The profile switch is for lenses with a profile, tested below.
    let expected = [".lens.use_profile", ".tone.engine"];
    assert_eq!(missing, expected);
}

#[test]
fn the_profile_switch_is_for_known_lenses() {
    let (catalog, ids) = catalog(1);
    let mut harness = harness(&catalog, ids[0]);
    click(&mut harness, "Enable Profile Corrections");
    assert!(edits(harness.state()).is_default());
    let lens = Lens {
        model: Some("RF50mm F1.8 STM".into()),
        ..Default::default()
    };
    assert!(lens.has_profile());
    harness.state_mut().open(Some(ids[0]), lens);
    harness.run_steps(3);
    click(&mut harness, "Enable Profile Corrections");
    assert!(!edits(harness.state()).lens.use_profile);
}

#[test]
fn a_change_is_saved_once_it_rests_and_there_after_a_restart() {
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("catalog.db");
    let (id, moved) = {
        let catalog = Arc::new(Catalog::open(&file).unwrap());
        let shoot = catalog.add_folder(Path::new("/library")).unwrap();
        let path = Path::new("/library/a.CR3");
        let id = catalog
            .upsert_photo(shoot, path, &FileInfo::default())
            .unwrap();
        let mut harness = harness(&catalog, id);
        let slider = harness.get_by(|node| {
            node.role() == Role::Slider && node.label().as_deref() == Some("Exposure")
        });
        let from = slider.rect().center();
        button(&mut harness, from, true);
        harness.event(Event::PointerMoved(from + vec2(30.0, 0.0)));
        harness.step();
        rest(&mut harness);
        // Still held: not every move of a drag is worth a write.
        assert!(catalog.edits(id).unwrap().is_default());
        button(&mut harness, from + vec2(30.0, 0.0), false);
        rest(&mut harness);
        let moved = edits(harness.state()).clone();
        assert!(moved.tone.exposure > 0.5);
        assert_eq!(catalog.edits(id).unwrap(), moved);
        (id, moved)
    };
    let catalog = Arc::new(Catalog::open(&file).unwrap());
    let mut editor = Editor::new(catalog);
    editor.open(Some(id), Lens::default());
    assert_eq!(editor.shown(), moved);
}

#[test]
fn going_on_to_another_photo_keeps_each_ones_edits() {
    let (catalog, ids) = catalog(2);
    let mut editor = Editor::new(catalog.clone());
    editor.open(Some(ids[0]), Lens::default());
    editor.open.as_mut().unwrap().history.edits = brighter(1.0);
    // At once, without waiting for it to rest.
    editor.open(Some(ids[1]), Lens::default());
    assert!(edits(&editor).is_default());
    editor.undo();
    assert!(edits(&editor).is_default());
    assert_eq!(catalog.edits(ids[0]).unwrap(), brighter(1.0));
    assert!(catalog.edits(ids[1]).unwrap().is_default());
    // Opening a photo writes nothing.
    let photos = catalog.photos(&PhotoFilter::default()).unwrap();
    assert_eq!(photos[1].edits_json, None);
}

#[test]
fn reset_keeps_the_rating_and_one_undo_brings_everything_back() {
    let (catalog, ids) = catalog(1);
    let mut all = brighter(1.5);
    all.look.hue[2] = 30.0;
    all.look.curve_red = deno_core::settings::Curve::new([(0.0, 20.0), (255.0, 230.0)]).unwrap();
    all.lens.vignetting = 12.0;
    all.denoise_enabled = true;
    catalog.save_edits(ids[0], &all).unwrap();
    catalog.set_rating(&ids, 4).unwrap();
    let mut harness = harness(&catalog, ids[0]);
    click(&mut harness, "Reset");
    // The same settings as a photo that was never edited, so the same picture.
    assert_eq!(harness.state().shown(), EditState::default());
    assert!(catalog.edits(ids[0]).unwrap().is_default());
    assert_eq!(catalog.photo(ids[0]).unwrap().unwrap().rating, 4);
    // Greyed out now.
    assert!(harness.get_by_label("Reset").accesskit_node().is_disabled());
    harness.key_press_modifiers(Modifiers::COMMAND, Key::Z);
    harness.run_steps(2);
    assert_eq!(harness.state().shown(), all);
    assert_eq!(catalog.edits(ids[0]).unwrap(), all);
    harness.key_press_modifiers(Modifiers::COMMAND | Modifiers::SHIFT, Key::Z);
    harness.run_steps(2);
    assert_eq!(harness.state().shown(), EditState::default());
    harness.key_press_modifiers(Modifiers::COMMAND, Key::Z);
    harness.key_press_modifiers(Modifiers::COMMAND | Modifiers::SHIFT, Key::R);
    harness.run_steps(2);
    assert_eq!(harness.state().shown(), EditState::default());
}

#[test]
fn before_shows_the_untouched_photo_until_something_moves() {
    let (catalog, ids) = catalog(1);
    catalog.save_edits(ids[0], &brighter(1.0)).unwrap();
    let mut harness = harness(&catalog, ids[0]);
    harness.key_press(Key::Backslash);
    harness.run_steps(2);
    assert!(harness.state().shown().is_default());
    assert_eq!(*edits(harness.state()), brighter(1.0));
    harness.state_mut().undo();
    click(&mut harness, "Remove Chromatic Aberration");
    assert_eq!(harness.state().shown().tone.exposure, 1.0);
    harness.state_mut().close();
    assert_eq!(catalog.edits(ids[0]).unwrap().tone.exposure, 1.0);
}

#[test]
fn settings_are_pasted_onto_the_open_photo_and_others() {
    let (catalog, ids) = catalog(4);
    catalog.save_edits(ids[0], &brighter(1.0)).unwrap();
    let mut noisy = brighter(-2.0);
    noisy.denoise_enabled = true;
    catalog.save_edits(ids[2], &noisy).unwrap();
    let mut editor = Editor::new(catalog.clone());
    editor.open(Some(ids[1]), Lens::default());
    editor.paste(&ids[1..3], false);
    assert_eq!(catalog.edits(ids[2]).unwrap(), noisy);

    editor.copy(Some(ids[0]));
    editor.paste(&ids[1..3], false);
    assert_eq!(*edits(&editor), brighter(1.0));
    assert_eq!(catalog.edits(ids[1]).unwrap(), brighter(1.0));
    let pasted = catalog.edits(ids[2]).unwrap();
    assert!(pasted.denoise_enabled && pasted.tone.exposure == 1.0);
    assert!(catalog.edits(ids[3]).unwrap().is_default());
    editor.undo();
    assert!(catalog.edits(ids[1]).unwrap().is_default());
}

#[test]
fn presets_are_saved_applied_replaced_and_deleted() {
    let (catalog, ids) = catalog(1);
    let mut start = brighter(1.0);
    start.denoise_enabled = true;
    catalog.save_edits(ids[0], &start).unwrap();
    let mut harness = harness(&catalog, ids[0]);
    let count = catalog.presets().unwrap().len(); // the built-in one
    for exposure in [1.0, 2.0] {
        harness.state_mut().change(brighter(exposure));
        click(&mut harness, "Save Preset...");
        harness.run_steps(3);
        harness.event(Event::Text(" Mine ".into()));
        harness.run_steps(2);
        if exposure == 2.0 {
            harness.get_by_label("Replaces the preset with this name.");
        }
        harness.key_press(Key::Enter);
        harness.run_steps(3);
        assert!(!harness.state().is_asking());
    }
    assert_eq!(catalog.presets().unwrap().len(), count + 1);
    let mine = catalog.preset_by_name("mine").unwrap().unwrap();
    assert_eq!((mine.name.as_str(), mine.edits()), ("Mine", brighter(2.0)));

    harness.state_mut().change(start);
    harness.state_mut().apply_preset(mine.id);
    let applied = edits(harness.state());
    assert!(applied.tone.exposure == 2.0 && applied.denoise_enabled);

    for (answer, left) in [("Cancel", count + 1), ("Delete", count)] {
        click(&mut harness, "Delete Preset...");
        click(&mut harness, answer);
        assert_eq!(catalog.presets().unwrap().len(), left, "{answer}");
    }
    assert_eq!(edits(harness.state()).tone.exposure, 2.0);
}

#[test]
fn a_photo_that_was_deleted_is_not_written_back() {
    let (catalog, ids) = catalog(2);
    let mut editor = Editor::new(catalog.clone());
    editor.open(Some(ids[0]), Lens::default());
    editor.open.as_mut().unwrap().history.edits = brighter(1.0);
    let photo = catalog.photo(ids[0]).unwrap().unwrap();
    catalog.remove_photo(&photo, false).unwrap();
    editor.forget();
    assert!(editor.message.is_none());
    assert_eq!(catalog.count().unwrap(), 1);

    // And if nobody said so, it is not tried for ever.
    editor.open(Some(ids[1]), Lens::default());
    let photo = catalog.photo(ids[1]).unwrap().unwrap();
    catalog.remove_photo(&photo, false).unwrap();
    editor.change(brighter(1.0));
    assert!(editor.is_warning && !editor.is_kept());
}

#[test]
fn trying_out_settings_never_saves_them() {
    let (catalog, ids) = catalog(1);
    let mut editor = Editor::new(catalog.clone());
    editor.open(Some(ids[0]), Lens::default());
    editor.try_out(brighter(3.0));
    editor.close();
    assert!(catalog.edits(ids[0]).unwrap().is_default());
}

#[test]
fn denoise_is_saved_and_undone_like_any_setting() {
    let (catalog, ids) = catalog(1);
    let mut harness = harness(&catalog, ids[0]);
    click(&mut harness, "Enable Denoise");
    rest(&mut harness);
    let strength = harness.get_by_label("Strength value").rect().center();
    let track = strength - vec2(120.0, 0.0);
    drag(&mut harness, track, track - vec2(40.0, 0.0));
    rest(&mut harness);
    let stored = catalog.edits(ids[0]).unwrap();
    assert!(stored.denoise_enabled);
    assert!(stored.denoise_amount < 0.75, "{}", stored.denoise_amount);
    harness.state_mut().undo();
    assert_eq!(edits(harness.state()).denoise_amount, 0.75);
    assert!(edits(harness.state()).denoise_enabled);
    harness.state_mut().undo();
    assert!(!edits(harness.state()).denoise_enabled);
    harness.state_mut().close();
    assert!(!catalog.edits(ids[0]).unwrap().denoise_enabled);
}
