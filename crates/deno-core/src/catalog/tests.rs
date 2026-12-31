use super::*;

fn with_folder() -> (Catalog, i64) {
    let catalog = Catalog::in_memory().unwrap();
    let folder = catalog.add_folder(Path::new("/library/shoot")).unwrap();
    (catalog, folder)
}

fn add(catalog: &Catalog, folder: i64, path: &str) -> i64 {
    catalog
        .upsert_photo(folder, Path::new(path), &FileInfo::default())
        .unwrap()
}

fn names(catalog: &Catalog, filter: PhotoFilter) -> Vec<String> {
    let photos = catalog.photos(&filter).unwrap();
    photos.into_iter().map(|photo| photo.filename).collect()
}

fn in_directory(directory: &str) -> PhotoFilter {
    PhotoFilter {
        directory: Some(directory.into()),
        ..Default::default()
    }
}

fn exposed(exposure: f64) -> EditState {
    let mut edits = EditState::default();
    edits.tone.exposure = exposure;
    edits
}

#[test]
fn adding_a_folder_twice_keeps_one() {
    let (catalog, folder) = with_folder();
    assert_eq!(
        catalog.add_folder(Path::new("/library/shoot/")).unwrap(),
        folder
    );
    assert_eq!(catalog.folders().unwrap().len(), 1);
}

#[test]
fn removing_a_folder_removes_its_photos() {
    let (catalog, folder) = with_folder();
    let photo = add(&catalog, folder, "/library/shoot/a.CR3");
    catalog.remove_folder(folder).unwrap();
    assert!(catalog.folders().unwrap().is_empty());
    assert!(catalog.photo(photo).unwrap().is_none());
}

#[test]
fn a_rescan_refreshes_the_file_and_keeps_the_work() {
    let (catalog, folder) = with_folder();
    let path = Path::new("/library/shoot/a.CR3");
    let mut info = FileInfo {
        iso: Some(800.0),
        lens_model: Some("RF50mm F1.8 STM".into()),
        ..Default::default()
    };
    let id = catalog.upsert_photo(folder, path, &info).unwrap();
    catalog.set_rating(&[id], 4).unwrap();
    catalog.set_flag(&[id], Flag::Pick).unwrap();
    catalog
        .set_color_label(&[id], Some(ColorLabel::Green))
        .unwrap();
    catalog.save_edits(id, &exposed(1.25)).unwrap();
    catalog.set_missing(&[id], true).unwrap();

    info.iso = Some(1600.0);
    assert_eq!(catalog.upsert_photo(folder, path, &info).unwrap(), id);

    let photo = catalog.photo_by_path(path).unwrap().unwrap();
    assert_eq!(photo.info, info);
    assert_eq!((photo.rating, photo.flag), (4, Flag::Pick));
    assert_eq!(photo.color_label, Some(ColorLabel::Green));
    assert_eq!(photo.edits(), exposed(1.25));
    assert!(photo.has_edits() && !photo.is_missing);
    assert_eq!(photo.directory.as_deref(), Some("/library/shoot"));
}

#[test]
fn a_whole_selection_is_rated_at_once() {
    let (catalog, folder) = with_folder();
    let mut ids: Vec<i64> = (0..500)
        .map(|n| add(&catalog, folder, &format!("/library/shoot/{n:03}.CR3")))
        .collect();
    let other = add(&catalog, folder, "/library/shoot/other.CR3");
    ids.push(99_999); // left the catalog meanwhile

    assert_eq!(catalog.set_rating(&ids, 4).unwrap(), 500);
    assert_eq!(catalog.set_flag(&ids, Flag::Reject).unwrap(), 500);
    assert_eq!(
        catalog
            .set_color_label(&ids, Some(ColorLabel::Blue))
            .unwrap(),
        500
    );

    let rejected = catalog
        .photos(&PhotoFilter {
            min_rating: 4,
            flag: Some(Flag::Reject),
            color_label: Some(ColorLabel::Blue),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(rejected.len(), 500);
    assert_eq!(catalog.photo(other).unwrap().unwrap().rating, 0);

    catalog.set_color_label(&ids, None).unwrap();
    assert_eq!(catalog.photo(ids[0]).unwrap().unwrap().color_label, None);
    assert_eq!(catalog.set_rating(&[], 5).unwrap(), 0);
    assert!(matches!(
        catalog.set_rating(&ids, 6),
        Err(Error::BadRating(6))
    ));
}

#[test]
fn edits_need_a_photo_to_belong_to() {
    let (catalog, _) = with_folder();
    assert!(matches!(
        catalog.save_edits(7, &exposed(1.0)),
        Err(Error::NoSuchPhoto(7))
    ));
    assert!(catalog.edits(7).unwrap().is_default());
}

#[test]
fn photos_are_in_the_order_they_were_taken() {
    let (catalog, folder) = with_folder();
    for (name, taken) in [
        ("undated", None),
        ("later", Some("2026-01-15 12:00:00")),
        ("earlier", Some("2026-01-15 09:00:00")),
    ] {
        let info = FileInfo {
            captured_at: taken.map(Into::into),
            ..Default::default()
        };
        let path = format!("/library/shoot/{name}.CR3");
        catalog
            .upsert_photo(folder, Path::new(&path), &info)
            .unwrap();
    }
    assert_eq!(
        names(&catalog, PhotoFilter::default()),
        ["earlier.CR3", "later.CR3", "undated.CR3"]
    );
}

#[test]
fn jpegs_from_old_catalogs_are_hidden_not_deleted() {
    let (catalog, folder) = with_folder();
    let jpeg = add(&catalog, folder, "/library/jpegs/a.JPG");
    add(&catalog, folder, "/library/shoot/a.cr3");
    assert_eq!(names(&catalog, PhotoFilter::default()), ["a.cr3"]);
    assert_eq!(catalog.directories().unwrap(), ["/library/shoot"]);
    assert!(catalog.photo(jpeg).unwrap().is_some());
}

#[test]
fn a_directory_filter_matches_whole_names_only() {
    let (catalog, folder) = with_folder();
    for path in [
        "/r/top.CR3",
        "/r/May/a.CR3",
        "/r/May/deep/b.CR3",
        "/r/May Long Weekend/c.CR3",
        "/r/2026_07_20/d.CR3",
        "/r/2026x07x20/e.CR3",
    ] {
        add(&catalog, folder, path);
    }
    assert_eq!(names(&catalog, in_directory("/r/May")), ["a.CR3", "b.CR3"]);
    assert_eq!(names(&catalog, in_directory("/r/2026_07_20")), ["d.CR3"]);
    assert_eq!(names(&catalog, in_directory("/r")).len(), 6);
    assert!(names(&catalog, in_directory("/r/nope")).is_empty());
    let only_there = PhotoFilter {
        include_subfolders: false,
        ..in_directory("/r/May")
    };
    assert_eq!(names(&catalog, only_there), ["a.CR3"]);
}

#[test]
fn missing_photos_can_be_left_out() {
    let (catalog, folder) = with_folder();
    add(&catalog, folder, "/library/shoot/here.CR3");
    let gone = add(&catalog, folder, "/library/shoot/gone.CR3");
    catalog.set_missing(&[gone], true).unwrap();
    let present = PhotoFilter {
        include_missing: false,
        ..Default::default()
    };
    assert_eq!(names(&catalog, present), ["here.CR3"]);
}

#[test]
fn presets_are_replaced_by_name_and_leave_denoise_out() {
    let catalog = Catalog::in_memory().unwrap();
    let mut edits = exposed(1.0);
    edits.denoise_enabled = true;
    catalog.save_preset("Zebra", &edits).unwrap();
    let id = catalog.save_preset("  sunset ", &exposed(0.5)).unwrap();
    assert_eq!(catalog.save_preset("Sunset", &edits).unwrap(), id);

    let presets = catalog.presets().unwrap();
    let listed: Vec<_> = presets.iter().map(|preset| preset.name.as_str()).collect();
    assert_eq!(listed, ["sunset", "Zebra"]);
    let preset = catalog.preset_by_name("SUNSET").unwrap().unwrap();
    assert_eq!(preset.edits(), exposed(1.0));
    assert!(matches!(
        catalog.save_preset("  ", &edits),
        Err(Error::EmptyPresetName)
    ));
    catalog.delete_preset(id).unwrap();
    assert!(catalog.preset(id).unwrap().is_none());
}

#[test]
fn the_first_opening_keeps_a_copy_and_later_ones_leave_it_alone() {
    let folder = tempfile::tempdir().unwrap();
    let rated = |catalog: &Catalog| catalog.photos(&PhotoFilter::default()).unwrap()[0].rating;
    {
        let catalog = Catalog::open(&folder.path().join("catalog.db")).unwrap();
        let shoot = catalog.add_folder(Path::new("/library/shoot")).unwrap();
        let id = add(&catalog, shoot, "/library/shoot/a.CR3");
        catalog.set_rating(&[id], 2).unwrap();
    }
    for rating in [3, 4] {
        let catalog = Catalog::open_library(folder.path()).unwrap();
        let id = catalog.photos(&PhotoFilter::default()).unwrap()[0].id;
        catalog.set_rating(&[id], rating).unwrap();
        assert_eq!((rated(&catalog), catalog.count().unwrap()), (rating, 1));
    }
    let backup = Catalog::open(&folder.path().join(BACKUP)).unwrap();
    assert_eq!(rated(&backup), 2);
}

#[test]
fn everything_survives_reopening() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("new/catalog.db");
    {
        let catalog = Catalog::open(&path).unwrap();
        let shoot = catalog.add_folder(Path::new("/library")).unwrap();
        let id = add(&catalog, shoot, "/library/a.CR3");
        catalog.set_rating(&[id], 3).unwrap();
        catalog.set_setting("import_layout", "day").unwrap();
    }
    let catalog = Catalog::open(&path).unwrap();
    assert_eq!(catalog.schema_version().unwrap(), SCHEMA_VERSION);
    assert_eq!(
        catalog.photos(&PhotoFilter::default()).unwrap()[0].rating,
        3
    );
    assert_eq!(
        catalog.setting("import_layout").unwrap().as_deref(),
        Some("day")
    );
}

#[test]
fn a_version_1_catalog_gains_directories_and_keeps_its_ratings() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("old.db");
    let old = Connection::open(&path).unwrap();
    old.execute_batch(&SCHEMA.replace("        directory       TEXT,\n", ""))
        .unwrap();
    old.execute_batch(
        "INSERT INTO folders VALUES (1, '/raw', '2026-01-01 00:00:00');
         INSERT INTO photos (id, folder_id, path, filename, rating) VALUES (1, 1, '/raw/macro/k.CR3', 'k.CR3', 5);
         PRAGMA user_version = 1;",
    )
    .unwrap();
    drop(old);

    let catalog = Catalog::open(&path).unwrap();
    assert_eq!(catalog.schema_version().unwrap(), 2);
    let photos = catalog.photos(&in_directory("/raw/macro")).unwrap();
    assert_eq!(photos[0].rating, 5);
}

#[test]
fn links_and_dots_do_not_make_a_second_copy() {
    let folder = tempfile::tempdir().unwrap();
    let real = folder.path().join("real");
    std::fs::create_dir(&real).unwrap();
    std::fs::write(real.join("a.CR3"), "").unwrap();
    std::os::unix::fs::symlink(&real, folder.path().join("link")).unwrap();

    let catalog = Catalog::in_memory().unwrap();
    let id = catalog.add_folder(&real).unwrap();
    assert_eq!(catalog.add_folder(&folder.path().join("link")).unwrap(), id);
    let first = catalog.upsert_photo(id, &real.join("a.CR3"), &FileInfo::default());
    let again = catalog.upsert_photo(id, &real.join("../link/a.CR3"), &FileInfo::default());
    assert_eq!(first.unwrap(), again.unwrap());
}

/// Works on a copy; the real catalog is only read.
#[test]
#[ignore = "needs a real catalog: ~/RawDenoise/catalog.db or $DENO_CATALOG"]
fn reads_a_copy_of_the_real_catalog() {
    let real = std::env::var_os("DENO_CATALOG").map_or_else(
        || std::env::home_dir().unwrap().join("RawDenoise/catalog.db"),
        PathBuf::from,
    );
    let folder = tempfile::tempdir().unwrap();
    let copy = folder.path().join("catalog.db");
    let source =
        Connection::open_with_flags(&real, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
    source.backup("main", &copy, None::<fn(_)>).unwrap();

    let catalog = Catalog::open(&copy).unwrap();
    let photos = catalog.photos(&PhotoFilter::default()).unwrap();
    assert!(!photos.is_empty());
    for photo in &photos {
        let edits = photo.edits();
        assert_eq!(EditState::from_json(Some(&edits.to_json())), edits);
    }
    println!(
        "{} photos, {} edited, {} rated, {} on an older engine, {} presets, {} directories",
        photos.len(),
        photos.iter().filter(|photo| photo.has_edits()).count(),
        photos.iter().filter(|photo| photo.rating > 0).count(),
        on_older_engines(&photos),
        catalog.presets().unwrap().len(),
        catalog.directories().unwrap().len(),
    );
    assert_eq!(on_older_engines(&photos), 0, "stop and ask Mat");
}
