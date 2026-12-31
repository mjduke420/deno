use super::*;
use deno_core::catalog::{Photo, PhotoFilter};
use eframe::egui::accesskit::Role;
use eframe::egui::{Event, PointerButton, Pos2, Vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;

struct Window {
    harness: Harness<'static, App>,
    folder: PathBuf,
    _scratch: tempfile::TempDir,
}

impl Window {
    /// The whole application, with copies of three of Mat's photos in a scratch library.
    fn new() -> Self {
        let scratch = tempfile::tempdir().unwrap();
        let folder = scratch.path().canonicalize().unwrap();
        for sub in ["raw", "trash", "deno"] {
            std::fs::create_dir(folder.join(sub)).unwrap();
        }
        let from = std::env::home_dir()
            .unwrap()
            .join("RAW/2026 August/2026_08_03");
        let mut photos: Vec<_> = std::fs::read_dir(from)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| is_photo(path))
            .collect();
        photos.sort();
        for photo in &photos[..3] {
            let to = folder.join("raw").join(photo.file_name().unwrap());
            std::fs::copy(photo, to).unwrap();
        }
        let options = Options {
            library: Some(folder.join("deno")),
            ..Default::default()
        };
        let harness = Harness::builder()
            .with_size(vec2(1600.0, 900.0))
            .with_step_dt(1.0 / 60.0)
            .wgpu_setup(crate::graphics(false).wgpu_setup)
            .build_eframe(|context| App::new(context, options).unwrap());
        let mut window = Self {
            harness,
            folder,
            _scratch: scratch,
        };
        let trash = window.folder.join("trash");
        let raw = window.folder.join("raw");
        let context = window.harness.ctx.clone();
        let library = &mut window.harness.state_mut().library;
        library.with_trash(Arc::new(move |path| {
            let to = trash.join(path.file_name().unwrap());
            std::fs::rename(path, to).map_err(|error| error.to_string())
        }));
        library.add_folder(raw, true, &context);
        window.wait(|app| !app.library.is_busy());
        window
    }

    fn wait(&mut self, done: impl Fn(&App) -> bool) {
        let start = Instant::now();
        loop {
            self.harness.step();
            if done(self.harness.state()) {
                break;
            }
            assert!(start.elapsed() < Duration::from_secs(20), "waited too long");
            std::thread::sleep(Duration::from_millis(5));
        }
        self.harness.run_steps(3);
    }

    /// Until the photo is up, with its histogram.
    fn wait_for(&mut self, id: i64) {
        self.wait(|app| {
            app.photo.as_ref().is_some_and(|photo| photo.id == Some(id))
                && app.loading.is_none()
                && app.preview.tones.is_some()
        });
        self.settle();
    }

    fn settle(&mut self) {
        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(600) {
            self.harness.step();
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn button(&mut self, pos: Pos2, button: PointerButton, pressed: bool) {
        self.harness.event(Event::PointerMoved(pos));
        self.harness.event(Event::PointerButton {
            pos,
            button,
            pressed,
            modifiers: Modifiers::NONE,
        });
        self.harness.step();
    }

    fn drag_slider(&mut self, label: &str, by: f32) {
        let slider = self
            .harness
            .get_by(|node| node.role() == Role::Slider && node.label().as_deref() == Some(label));
        let from = slider.rect().center();
        self.button(from, PointerButton::Primary, true);
        self.harness
            .event(Event::PointerMoved(from + vec2(by, 0.0)));
        self.harness.step();
        self.button(from + vec2(by, 0.0), PointerButton::Primary, false);
    }

    fn click(&mut self, label: &str) {
        self.harness.get_by_label(label).click();
        self.harness.run_steps(3);
    }

    fn photos(&self) -> Vec<Photo> {
        let catalog = Catalog::open(&self.folder.join("deno/catalog.db")).unwrap();
        catalog.photos(&PhotoFilter::default()).unwrap()
    }

    fn brightness(&self) -> f64 {
        let tones = self.harness.state().preview.tones.as_ref().unwrap();
        let (mut sum, mut count) = (0.0, 0.0);
        for (tone, pixels) in (0_u32..).zip(&tones.counts[1]) {
            sum += f64::from(tone) * f64::from(*pixels);
            count += f64::from(*pixels);
        }
        sum / count
    }

    fn files(&self, sub: &str) -> usize {
        std::fs::read_dir(self.folder.join(sub)).unwrap().count()
    }
}

#[test]
#[ignore = "needs Mat's photos and a graphics card"]
fn a_photo_is_edited_rated_and_deleted() {
    let mut window = Window::new();
    let photos = window.photos();
    let ids: Vec<i64> = photos.iter().map(|photo| photo.id).collect();
    assert_eq!(ids.len(), 3);
    let context = window.harness.ctx.clone();
    window.harness.state_mut().open_by_id(ids[0], &context);
    window.wait_for(ids[0]);
    let untouched = window.brightness();

    // A slider changes the picture, and is saved by itself.
    window.drag_slider("Exposure", 20.0);
    window.settle();
    let brighter = window.brightness();
    assert!(brighter > untouched + 10.0, "{untouched} to {brighter}");
    let saved = window.photos()[0].edits();
    assert!(saved.tone.exposure > 0.5);

    // Before and after.
    window.harness.key_press(Key::Backslash);
    window.settle();
    assert_eq!(window.brightness(), untouched);
    assert!(window.harness.state().editor.shows_before);
    window.harness.key_press(Key::Backslash);
    window.settle();
    assert_eq!(window.brightness(), brighter);

    // A rating from the photo's own menu. It stays open.
    let middle = window.harness.state().last_canvas.center();
    window.button(middle, PointerButton::Secondary, true);
    window.button(middle, PointerButton::Secondary, false);
    window.harness.run_steps(3);
    if let Some(file) = std::env::var_os("DENO_PICTURE") {
        let picture = window.harness.render().unwrap();
        picture.save(file).unwrap();
    }
    window.click("3 stars");
    window.harness.run_steps(20);
    assert_eq!(window.photos()[0].rating, 3);
    assert_eq!(window.harness.state().current, Some(ids[0]));

    // An edit right before going on is not lost, and the next photo has its own.
    window.drag_slider("Contrast", 20.0);
    window.harness.state_mut().open_by_id(ids[1], &context);
    window.wait_for(ids[1]);
    let stored = window.photos();
    assert!(stored[0].edits().tone.contrast > 10.0);
    assert!(window.harness.state().editor.shown().is_default());
    assert_eq!(stored[1].edits_json, None);

    // Settings from the first, by keys.
    window.harness.state_mut().open_by_id(ids[0], &context);
    window.wait_for(ids[0]);
    let shifted = Modifiers::COMMAND | Modifiers::SHIFT;
    window.harness.key_press_modifiers(shifted, Key::C);
    window.harness.run_steps(2);
    window.harness.state_mut().open_by_id(ids[2], &context);
    window.wait_for(ids[2]);
    window.harness.key_press_modifiers(shifted, Key::V);
    window.settle();
    let stored = window.photos();
    assert_eq!(stored[2].edits(), stored[0].edits());

    // Deleting the open photo opens the next one.
    window.harness.state_mut().open_by_id(ids[0], &context);
    window.wait_for(ids[0]);
    window.harness.key_press(Key::Delete);
    window.harness.run_steps(3);
    window.click("Move to Trash");
    window.wait_for(ids[1]);
    assert_eq!((window.files("raw"), window.files("trash")), (2, 1));
    let left: Vec<i64> = window.photos().iter().map(|photo| photo.id).collect();
    assert_eq!(left, ids[1..]);
    assert!(window.harness.state().editor.shown().is_default());

    // Taking the whole folder out closes the photo, and nothing is written back.
    window.drag_slider("Exposure", 20.0);
    window.harness.key_press(Key::G);
    window.harness.run_steps(3);
    let folder = window.harness.get_by_label("raw").rect().center();
    window.button(folder, PointerButton::Secondary, true);
    window.button(folder, PointerButton::Secondary, false);
    window.harness.run_steps(3);
    window.click("Remove from deno...");
    window.click("Remove");
    window.settle();
    assert!(window.harness.state().photo.is_none());
    assert!(window.photos().is_empty());
    assert_eq!(window.files("raw"), 2);
    assert!(!window.harness.state().editor.is_warning);
}

#[test]
#[ignore = "needs Mat's photos and a graphics card"]
fn closing_the_window_keeps_the_last_edit() {
    let mut window = Window::new();
    let id = window.photos()[1].id;
    let context = window.harness.ctx.clone();
    window.harness.state_mut().open_by_id(id, &context);
    window.wait_for(id);
    window.drag_slider("Exposure", 30.0);
    let Window {
        harness,
        folder,
        _scratch,
    } = window;
    drop(harness);
    let catalog = Catalog::open(&folder.join("deno/catalog.db")).unwrap();
    assert!(catalog.edits(id).unwrap().tone.exposure > 0.5);
}

/// Not a check: the lower panels, for looking at.
#[test]
#[ignore = "needs Mat's photos and a graphics card"]
fn a_picture_of_the_lower_panels() {
    let Some(file) = std::env::var_os("DENO_PICTURE") else {
        return;
    };
    let mut window = Window::new();
    let id = window.photos()[0].id;
    let context = window.harness.ctx.clone();
    window.harness.state_mut().open_by_id(id, &context);
    window.wait_for(id);
    for closed in ["Basic", "Tone Curve", "Presets"] {
        window.click(closed);
        window.settle();
    }
    for open in ["Color Grading", "Detail"] {
        let heading = window.harness.get_all_by_label(open).next().unwrap();
        heading.click();
        window.settle();
    }
    let panel = pos2(1450.0, 600.0);
    window.harness.event(Event::PointerMoved(panel));
    window.harness.event(Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        delta: Vec2::new(0.0, -60.0),
        phase: egui::TouchPhase::Move,
        modifiers: Modifiers::NONE,
        source: egui::MouseWheelSource::Unknown,
    });
    window.settle();
    let file = Path::new(&file).with_extension("panels.png");
    window.harness.render().unwrap().save(file).unwrap();
}
