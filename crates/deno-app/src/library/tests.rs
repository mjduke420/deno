use super::*;
use deno_core::catalog::FileInfo;
use eframe::egui::{Event, PointerButton, pos2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use std::time::{Duration, Instant};

const WINDOW: egui::Vec2 = vec2(1200.0, 700.0);

struct Page {
    harness: Harness<'static, Library>,
    catalog: Arc<Catalog>,
    opened: Arc<std::sync::Mutex<Option<i64>>>,
    _folder: tempfile::TempDir,
}

/// A library of made-up photos, which have no files.
fn page(count: usize) -> Page {
    let folder = tempfile::tempdir().unwrap();
    let catalog = Arc::new(Catalog::in_memory().unwrap());
    let shoot = catalog.add_folder(Path::new("/library")).unwrap();
    for n in 0..count {
        let path = format!("/library/{}/{n:04}.CR3", if n < 6 { "one" } else { "two" });
        let info = FileInfo::default();
        catalog
            .upsert_photo(shoot, Path::new(&path), &info)
            .unwrap();
    }
    let window = Context::default();
    let library = Library::new(catalog.clone(), folder.path().into(), &window);
    let opened = Arc::new(std::sync::Mutex::new(None));
    let open = opened.clone();
    let harness = Harness::builder()
        .with_size(WINDOW)
        .with_step_dt(1.0 / 60.0)
        .build_ui_state(
            move |ui, library: &mut Library| {
                library.thumbs.begin(ui.ctx(), 220);
                if let Some(id) = library.show(ui) {
                    *open.lock().unwrap() = Some(id);
                }
                library.thumbs.end();
            },
            library,
        );
    Page {
        harness,
        catalog,
        opened,
        _folder: folder,
    }
}

impl Page {
    /// The middle of the photo at a place in the grid.
    fn photo(&self, index: usize) -> Pos2 {
        let grid = self.harness.get_by_label("Photos").rect();
        let cells = Cells::grid(grid.width(), self.harness.state().shown.len());
        cells.rect(index).center() + grid.min.to_vec2()
    }

    fn button(&mut self, pos: Pos2, button: PointerButton, pressed: bool, modifiers: Modifiers) {
        self.harness.event(Event::ModifiersChanged(modifiers));
        self.harness.event(Event::PointerMoved(pos));
        self.harness.event(Event::PointerButton {
            pos,
            button,
            pressed,
            modifiers,
        });
        self.harness.step();
    }

    fn click(&mut self, index: usize, modifiers: Modifiers) {
        self.press(index, PointerButton::Primary, modifiers);
        // Far enough from the next one not to make a double-click.
        self.harness.run_steps(40);
    }

    fn press(&mut self, index: usize, button: PointerButton, modifiers: Modifiers) {
        let pos = self.photo(index);
        self.button(pos, button, true, modifiers);
        self.button(pos, button, false, modifiers);
        self.harness.event(Event::ModifiersChanged(Modifiers::NONE));
        self.harness.step();
    }

    fn key(&mut self, key: Key) {
        self.harness.key_press(key);
        self.harness.step();
        self.harness.step();
    }

    fn selected(&self) -> Vec<usize> {
        let library = self.harness.state();
        let places = 0..library.shown.len();
        places
            .filter(|place| library.selection.contains(library.shown[*place]))
            .collect()
    }

    /// From the catalog itself, not from what is on screen.
    fn stars(&self) -> Vec<u8> {
        let photos = self.catalog.photos(&PhotoFilter::default()).unwrap();
        photos.iter().map(|photo| photo.rating).collect()
    }
}

#[test]
fn several_photos_are_selected_and_rated_together() {
    let mut page = page(12);
    page.click(1, Modifiers::NONE);
    page.click(3, Modifiers::COMMAND);
    page.click(5, Modifiers::COMMAND);
    assert_eq!(page.selected(), [1, 3, 5]);
    page.harness.get_by_label("3 selected");
    page.key(Key::Num4);
    assert_eq!(page.stars(), [0, 4, 0, 4, 0, 4, 0, 0, 0, 0, 0, 0]);

    page.click(6, Modifiers::NONE);
    page.click(8, Modifiers::SHIFT);
    assert_eq!(page.selected(), [6, 7, 8]);
    page.harness.get_by_label("Pick").click();
    page.harness.run_steps(3);
    let picked = PhotoFilter {
        flag: Some(Flag::Pick),
        ..Default::default()
    };
    assert_eq!(page.catalog.photos(&picked).unwrap().len(), 3);
}

#[test]
fn a_right_click_outside_the_selection_changes_only_that_photo() {
    let mut page = page(12);
    page.click(0, Modifiers::NONE);
    page.click(2, Modifiers::SHIFT);
    page.press(7, PointerButton::Secondary, Modifiers::NONE);
    page.harness.run_steps(3);
    assert_eq!(page.selected(), [7]);
    page.harness.get_by_label("3 stars").click();
    page.harness.run_steps(3);
    assert_eq!(page.stars(), [0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0]);
}

#[test]
fn a_right_click_inside_the_selection_changes_all_of_it() {
    let mut page = page(12);
    page.click(0, Modifiers::NONE);
    page.click(2, Modifiers::SHIFT);
    page.press(1, PointerButton::Secondary, Modifiers::NONE);
    page.harness.run_steps(3);
    page.harness.get_by_label("3 photos");
    page.harness.get_by_label("1 star").click();
    page.harness.run_steps(3);
    assert_eq!(page.stars()[..4], [1, 1, 1, 0]);
}

#[test]
fn a_box_drawn_with_the_mouse_selects_what_it_touches() {
    let mut page = page(12);
    let (from, to) = (page.photo(0), page.photo(1));
    page.button(from, PointerButton::Primary, true, Modifiers::NONE);
    for step in 1..=5 {
        let pos = from.lerp(to, step as f32 / 5.0);
        page.harness.event(Event::PointerMoved(pos));
        page.harness.step();
    }
    assert_eq!(page.selected(), [0, 1]);
    page.button(to, PointerButton::Primary, false, Modifiers::NONE);
    page.harness.step();
    assert_eq!(page.selected(), [0, 1]);
}

#[test]
fn keys_select_move_open_and_clear() {
    let mut page = page(12);
    page.harness.key_press_modifiers(Modifiers::COMMAND, Key::A);
    page.harness.run_steps(2);
    assert_eq!(page.selected().len(), 12);
    page.key(Key::Escape);
    assert!(page.selected().is_empty());
    page.key(Key::ArrowRight);
    page.key(Key::ArrowRight);
    assert_eq!(page.selected(), [1]);
    page.key(Key::Enter);
    let wanted = page.harness.state().shown[1];
    assert_eq!(*page.opened.lock().unwrap(), Some(wanted));
}

#[test]
fn a_double_click_opens() {
    let mut page = page(12);
    page.press(4, PointerButton::Primary, Modifiers::NONE);
    page.press(4, PointerButton::Primary, Modifiers::NONE);
    let wanted = page.harness.state().shown[4];
    assert_eq!(*page.opened.lock().unwrap(), Some(wanted));
}

#[test]
fn a_photo_stays_until_the_filter_is_asked_again() {
    let mut page = page(12);
    page.catalog
        .set_rating(&page.harness.state().shown.clone()[..3], 5)
        .unwrap();
    page.harness.state_mut().min_rating = 5;
    page.harness.state_mut().reload();
    page.harness.run_steps(2);
    assert_eq!(page.harness.state().shown.len(), 3);
    page.click(0, Modifiers::NONE);
    page.key(Key::Num2);
    assert_eq!(page.harness.state().shown.len(), 3);
    page.harness.state_mut().reload();
    assert_eq!(page.harness.state().shown.len(), 2);
    // Gone from view, so gone from the selection too.
    assert!(page.selected().is_empty());
}

#[test]
fn a_folder_shows_only_its_own() {
    let mut page = page(12);
    page.harness.get_by_label("one").click();
    page.harness.run_steps(3);
    assert_eq!(page.harness.state().shown.len(), 6);
    page.harness.get_by_label("All folders").click();
    page.harness.run_steps(3);
    assert_eq!(page.harness.state().shown.len(), 12);
}

#[test]
fn removing_a_folder_asks_first() {
    let mut page = page(12);
    let root = page.harness.state().tree[0].clone();
    for (button, left) in [("Cancel", 12), ("Remove", 0)] {
        page.harness.state_mut().removing = Some(root.clone());
        page.harness.run_steps(3);
        page.harness.get_by_label(button).click();
        page.harness.run_steps(3);
        assert_eq!(page.catalog.count().unwrap(), left, "{button}");
        assert!(page.harness.state().removing.is_none());
    }
}

#[test]
fn rating_500_photos_is_quick() {
    let folder = tempfile::tempdir().unwrap();
    let catalog = Arc::new(Catalog::open(&folder.path().join("catalog.db")).unwrap());
    let shoot = catalog.add_folder(Path::new("/library")).unwrap();
    for n in 0..500 {
        let path = format!("/library/{n}.CR3");
        catalog
            .upsert_photo(shoot, Path::new(&path), &FileInfo::default())
            .unwrap();
    }
    let mut library = Library::new(catalog, folder.path().into(), &Context::default());
    library.selection.all(&library.shown);
    let start = Instant::now();
    library.mark_selected(Mark::Rating(5));
    assert!(
        start.elapsed() < Duration::from_millis(200),
        "{:?}",
        start.elapsed()
    );
    library.reload();
    assert!(library.photos.iter().all(|photo| photo.rating == 5));
}

#[test]
fn only_what_is_in_view_is_drawn() {
    let page = page(3000);
    let library = page.harness.state();
    let cells = Cells::grid(WINDOW.x - SIDE, library.shown.len());
    let view = Rect::from_min_size(pos2(0.0, 0.0), WINDOW);
    assert!(cells.covered(view).len() < 30);
    assert_eq!(library.thumbs.count(), 0);
}

#[test]
fn a_key_that_closes_something_does_nothing_else() {
    let mut page = page(12);
    page.click(0, Modifiers::NONE);
    page.click(2, Modifiers::SHIFT);
    page.press(1, PointerButton::Secondary, Modifiers::NONE);
    page.harness.run_steps(3);
    page.harness.get_by_label("3 photos");
    page.key(Key::Escape);
    assert!(page.harness.query_by_label("3 photos").is_none());
    assert_eq!(page.selected(), [0, 1, 2]);

    let root = page.harness.state().tree[0].clone();
    page.harness.state_mut().removing = Some(root);
    page.harness.run_steps(3);
    page.key(Key::Enter); // on Cancel, which has the focus
    assert!(page.harness.state().removing.is_none());
    assert_eq!(*page.opened.lock().unwrap(), None);
    assert_eq!(page.catalog.count().unwrap(), 12);
}

/// The strip under an open photo, with the first photo open.
fn strip(count: usize) -> Page {
    let Page {
        harness,
        catalog,
        opened,
        _folder,
    } = page(count);
    let mut library = harness.into_state();
    let first = library.shown[0];
    library.show_photo(first);
    let open = opened.clone();
    let harness = Harness::builder()
        .with_size(vec2(1200.0, Library::STRIP_HEIGHT))
        .with_step_dt(1.0 / 60.0)
        .build_ui_state(
            move |ui, library: &mut Library| {
                library.thumbs.begin(ui.ctx(), 220);
                let clicked = library.strip(ui, Some(first));
                let context = ui.ctx().clone();
                if let Some(id) = library.strip_keys(&context, Some(first)).or(clicked) {
                    *open.lock().unwrap() = Some(id);
                }
                library.thumbs.end();
            },
            library,
        );
    Page {
        harness,
        catalog,
        opened,
        _folder,
    }
}

#[test]
fn the_strip_opens_moves_and_rates() {
    let mut page = strip(100);
    let ids = page.harness.state().shown.clone();
    let strip = page.harness.get_by_label("Filmstrip").rect();
    let third = Cells::strip(STRIP, 100).rect(2).center() + strip.min.to_vec2();

    page.key(Key::Num3);
    page.key(Key::ArrowRight);
    assert_eq!(*page.opened.lock().unwrap(), Some(ids[1]));
    page.button(third, PointerButton::Primary, true, Modifiers::NONE);
    page.button(third, PointerButton::Primary, false, Modifiers::NONE);
    assert_eq!(*page.opened.lock().unwrap(), Some(ids[2]));
    let stars = |page: &Page| {
        ids[..3]
            .iter()
            .map(|id| page.harness.state().photo(*id).unwrap().rating)
            .collect::<Vec<_>>()
    };
    // The key is for the open photo, wherever the strip has gone.
    assert_eq!(stars(&page), [3, 0, 0]);
    assert_eq!(page.stars().iter().filter(|stars| **stars == 3).count(), 1);
}

/// Not a check: draws the real library, from a copy of its catalog, with a menu open.
/// DENO_PICTURE says where to put the picture.
#[test]
#[ignore = "needs Mat's library and a graphics card"]
fn a_picture_of_a_selection_and_its_menu() {
    let Some(file) = std::env::var_os("DENO_PICTURE") else {
        return;
    };
    let real = std::env::home_dir().unwrap().join("RawDenoise");
    let folder = tempfile::tempdir().unwrap();
    std::fs::copy(real.join("catalog.db"), folder.path().join("catalog.db")).unwrap();
    let catalog = Arc::new(Catalog::open_library(folder.path()).unwrap());
    let library = Library::new(catalog.clone(), folder.path().into(), &Context::default());
    let ids = library.shown.clone();
    catalog.set_rating(&ids[2..9], 4).unwrap();
    catalog.set_rating(&ids[9..12], 1).unwrap();
    catalog.set_flag(&ids[3..5], Flag::Pick).unwrap();
    catalog.set_flag(&ids[10..12], Flag::Reject).unwrap();
    for (label, id) in ColorLabel::ALL.into_iter().zip(&ids[5..]) {
        catalog.set_color_label(&[*id], Some(label)).unwrap();
    }
    let mut harness = Harness::builder()
        .with_size(vec2(1600.0, 900.0))
        .wgpu()
        .build_ui_state(
            |ui, library: &mut Library| {
                theme::apply(ui.ctx());
                library.thumbs.begin(ui.ctx(), 220);
                library.show(ui);
                library.thumbs.end();
            },
            library,
        );
    harness.state_mut().reload();
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(4) {
        harness.step();
        std::thread::sleep(Duration::from_millis(20));
    }
    let shown = harness.state().shown.clone();
    harness.state_mut().selection.boxed(None, &shown[2..9]);
    harness.step();
    let grid = harness.get_by_label("Photos").rect();
    let pos = Cells::grid(grid.width(), shown.len()).rect(8).center() + grid.min.to_vec2();
    for pressed in [true, false] {
        harness.event(Event::PointerMoved(pos));
        harness.event(Event::PointerButton {
            pos,
            button: PointerButton::Secondary,
            pressed,
            modifiers: Modifiers::NONE,
        });
        harness.step();
    }
    harness.run_steps(10);
    harness.render().unwrap().save(file).unwrap();
}
