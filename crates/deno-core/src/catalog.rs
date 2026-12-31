//! SQLite catalog of the photo library: folders, photos, ratings and per-photo edits.
//!
//! The same file the Python version uses, readable by both. It only stores paths and metadata
//! and never touches the RAW files.
//!
//! One connection behind a lock, since scans and exports run on other threads.

use std::collections::HashMap;
use std::path::{Component, MAIN_SEPARATOR, Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};

use rusqlite::types::{ToSql, Value};
use rusqlite::{Connection, OptionalExtension, Row, params, params_from_iter};

use crate::formats::RAW_SUFFIXES;
use crate::settings::{ENGINE_CURRENT, EditState};

pub const SCHEMA_VERSION: i64 = 2;
pub const MAX_RATING: u8 = 5;
/// The copy made before the Rust version first opens a catalog.
pub const BACKUP: &str = "catalog-before-rust.db";

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("catalog: {0}")]
    Database(#[from] rusqlite::Error),
    #[error("{path}: {source}")]
    File {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("the name of {0} is not valid text, so it can't be catalogued")]
    PathNotText(PathBuf),
    #[error("a rating must be 0 to {MAX_RATING}, not {0}")]
    BadRating(u8),
    #[error("a preset needs a name")]
    EmptyPresetName,
    #[error("no photo with id {0}")]
    NoSuchPhoto(i64),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Flag {
    #[default]
    None,
    Pick,
    Reject,
}

impl Flag {
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Pick => "pick",
            Self::Reject => "reject",
        }
    }

    fn from_name(name: &str) -> Self {
        match name {
            "pick" => Self::Pick,
            "reject" => Self::Reject,
            _ => Self::None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorLabel {
    Red,
    Yellow,
    Green,
    Blue,
    Purple,
}

impl ColorLabel {
    pub const ALL: [Self; 5] = [
        Self::Red,
        Self::Yellow,
        Self::Green,
        Self::Blue,
        Self::Purple,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Red => "red",
            Self::Yellow => "yellow",
            Self::Green => "green",
            Self::Blue => "blue",
            Self::Purple => "purple",
        }
    }

    fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|label| label.name() == name)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Folder {
    pub id: i64,
    pub path: String,
    pub added_at: String,
}

/// What the file itself says. A rescan refreshes these and nothing else.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FileInfo {
    pub file_mtime: Option<f64>,
    pub file_size: Option<i64>,
    /// "2026-07-20 14:03:59", the camera's local time.
    pub captured_at: Option<String>,
    pub camera_model: Option<String>,
    pub lens_model: Option<String>,
    pub iso: Option<f64>,
    pub aperture: Option<f64>,
    pub shutter_speed: Option<f64>,
    pub focal_length_mm: Option<f64>,
    pub width: Option<i64>,
    pub height: Option<i64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Photo {
    pub id: i64,
    pub folder_id: i64,
    pub path: String,
    pub filename: String,
    pub directory: Option<String>,
    pub info: FileInfo,
    pub rating: u8,
    pub flag: Flag,
    pub color_label: Option<ColorLabel>,
    pub is_missing: bool,
    pub edits_json: Option<String>,
}

impl Photo {
    pub fn edits(&self) -> EditState {
        EditState::from_json(self.edits_json.as_deref())
    }

    pub fn has_edits(&self) -> bool {
        self.edits_json.is_some() && !self.edits().is_default()
    }
}

/// A photo that was deleted.
#[derive(Clone, Debug, PartialEq)]
pub struct Removed {
    pub filename: String,
    pub file_size: Option<i64>,
    /// Or only taken out of the catalog, with the file left where it was.
    pub in_trash: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Preset {
    pub id: i64,
    pub name: String,
    pub edits_json: String,
}

impl Preset {
    pub fn edits(&self) -> EditState {
        EditState::from_json(Some(&self.edits_json))
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PhotoFilter {
    pub folder_id: Option<i64>,
    pub directory: Option<String>,
    pub include_subfolders: bool,
    pub min_rating: u8,
    pub flag: Option<Flag>,
    pub color_label: Option<ColorLabel>,
    pub include_missing: bool,
}

impl Default for PhotoFilter {
    fn default() -> Self {
        Self {
            folder_id: None,
            directory: None,
            include_subfolders: true,
            min_rating: 0,
            flag: None,
            color_label: None,
            include_missing: true,
        }
    }
}

pub struct Catalog {
    connection: Mutex<Connection>,
}

impl Catalog {
    /// Open a catalog, creating it or bringing it up to date as needed.
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(folder) = path.parent() {
            std::fs::create_dir_all(folder).map_err(|source| Error::File {
                path: folder.to_path_buf(),
                source,
            })?;
        }
        let connection = Connection::open(path)?;
        connection.pragma_update(None, "journal_mode", "WAL")?;
        Self::prepare(connection)
    }

    /// Open the catalog in deno's own folder. The first time, before anything can be written, it is
    /// copied to `BACKUP` beside it, as it was when only the Python version had used it.
    pub fn open_library(folder: &Path) -> Result<Self> {
        let path = folder.join("catalog.db");
        let backup = folder.join(BACKUP);
        if path.exists() && !backup.exists() {
            let unfinished = folder.join(format!("{BACKUP}.partial"));
            let failed = |source| Error::File {
                path: unfinished.clone(),
                source,
            };
            if unfinished.exists() {
                std::fs::remove_file(&unfinished).map_err(failed)?;
            }
            let text = unfinished
                .to_str()
                .ok_or_else(|| Error::PathNotText(unfinished.clone()))?;
            let source = Connection::open(&path)?;
            source.busy_timeout(std::time::Duration::from_secs(5))?;
            source.execute("VACUUM INTO ?1", [text])?;
            std::fs::rename(&unfinished, &backup).map_err(failed)?;
        }
        Self::open(&path)
    }

    /// A catalog that is gone when dropped, for tests.
    pub fn in_memory() -> Result<Self> {
        Self::prepare(Connection::open_in_memory()?)
    }

    fn prepare(mut connection: Connection) -> Result<Self> {
        // The Python version may have the same file open.
        connection.busy_timeout(std::time::Duration::from_secs(5))?;
        connection.pragma_update(None, "foreign_keys", true)?;
        connection.execute_batch(SCHEMA)?;
        migrate(&mut connection)?;
        Ok(Self {
            connection: Mutex::new(connection),
        })
    }

    fn lock(&self) -> MutexGuard<'_, Connection> {
        // Every write is a transaction, so a panic elsewhere leaves nothing half done.
        self.connection
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    pub fn schema_version(&self) -> Result<i64> {
        Ok(schema_version(&self.lock())?)
    }

    // ---------- folders ----------

    /// Register a folder. Adding one again returns the id it already has.
    pub fn add_folder(&self, path: &Path) -> Result<i64> {
        let path = catalog_path(path)?;
        let connection = self.lock();
        connection.execute(
            "INSERT INTO folders (path, added_at) VALUES (?1, ?2) ON CONFLICT(path) DO NOTHING",
            params![path, timestamp()],
        )?;
        Ok(
            connection.query_row("SELECT id FROM folders WHERE path = ?1", [path], |row| {
                row.get(0)
            })?,
        )
    }

    pub fn folders(&self) -> Result<Vec<Folder>> {
        self.rows("SELECT * FROM folders ORDER BY path", [], |row| {
            Ok(Folder {
                id: row.get("id")?,
                path: row.get("path")?,
                added_at: row.get("added_at")?,
            })
        })
    }

    /// Take a folder and its photos out of the catalog. The files stay.
    pub fn remove_folder(&self, folder_id: i64) -> Result<()> {
        self.lock()
            .execute("DELETE FROM folders WHERE id = ?1", [folder_id])?;
        Ok(())
    }

    // ---------- photos ----------

    /// Add a photo, or refresh what is known about its file. Rating, flag, label and edits of
    /// a photo that is already there are never touched.
    pub fn upsert_photo(&self, folder_id: i64, path: &Path, info: &FileInfo) -> Result<i64> {
        let path = catalog_path(path)?;
        let as_path = Path::new(&path);
        let text = |part: Option<&std::ffi::OsStr>| {
            part.map(|part| part.to_string_lossy().into_owned())
                .unwrap_or_default()
        };
        let filename = text(as_path.file_name());
        let directory = text(as_path.parent().map(Path::as_os_str));
        Ok(self.lock().query_row(
            "INSERT INTO photos (folder_id, path, directory, filename, file_mtime, file_size, captured_at,
                camera_model, lens_model, iso, aperture, shutter_speed, focal_length_mm, width, height, is_missing)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, 0)
             ON CONFLICT(path) DO UPDATE SET
                folder_id = excluded.folder_id, directory = excluded.directory, filename = excluded.filename,
                file_mtime = excluded.file_mtime, file_size = excluded.file_size,
                captured_at = excluded.captured_at, camera_model = excluded.camera_model,
                lens_model = excluded.lens_model, iso = excluded.iso, aperture = excluded.aperture,
                shutter_speed = excluded.shutter_speed, focal_length_mm = excluded.focal_length_mm,
                width = excluded.width, height = excluded.height, is_missing = 0
             RETURNING id",
            params![
                folder_id,
                path,
                directory,
                filename,
                info.file_mtime,
                info.file_size,
                info.captured_at,
                info.camera_model,
                info.lens_model,
                info.iso,
                info.aperture,
                info.shutter_speed,
                info.focal_length_mm,
                info.width,
                info.height,
            ],
            |row| row.get(0),
        )?)
    }

    pub fn photo(&self, photo_id: i64) -> Result<Option<Photo>> {
        let connection = self.lock();
        let mut statement = connection.prepare_cached("SELECT * FROM photos WHERE id = ?1")?;
        Ok(statement.query_row([photo_id], to_photo).optional()?)
    }

    pub fn photo_by_path(&self, path: &Path) -> Result<Option<Photo>> {
        let path = catalog_path(path)?;
        let connection = self.lock();
        let mut statement = connection.prepare_cached("SELECT * FROM photos WHERE path = ?1")?;
        Ok(statement.query_row([path], to_photo).optional()?)
    }

    /// Photos that pass a filter, oldest first, with undated ones last.
    pub fn photos(&self, filter: &PhotoFilter) -> Result<Vec<Photo>> {
        let mut clauses = vec![photos_only()];
        let mut values: Vec<Value> = Vec::new();
        if let Some(folder_id) = filter.folder_id {
            clauses.push("folder_id = ?".into());
            values.push(folder_id.into());
        }
        if let Some(directory) = &filter.directory {
            // Compared with the known directories rather than with LIKE, where the '_' in
            // "2026_07_20" would match any character.
            let inside = format!(
                "{}{MAIN_SEPARATOR}",
                directory.trim_end_matches(MAIN_SEPARATOR)
            );
            let wanted: Vec<Value> = self
                .directories()?
                .into_iter()
                .filter(|known| {
                    known == directory || (filter.include_subfolders && known.starts_with(&inside))
                })
                .map(Value::from)
                .collect();
            if wanted.is_empty() {
                return Ok(Vec::new());
            }
            clauses.push(format!(
                "directory IN ({})",
                vec!["?"; wanted.len()].join(", ")
            ));
            values.extend(wanted);
        }
        if filter.min_rating > 0 {
            clauses.push("rating >= ?".into());
            values.push(i64::from(filter.min_rating).into());
        }
        if let Some(flag) = filter.flag {
            clauses.push("flag = ?".into());
            values.push(flag.name().to_string().into());
        }
        if let Some(label) = filter.color_label {
            clauses.push("color_label = ?".into());
            values.push(label.name().to_string().into());
        }
        if !filter.include_missing {
            clauses.push("is_missing = 0".into());
        }
        self.rows(
            &format!(
                "SELECT * FROM photos WHERE {} ORDER BY captured_at IS NULL, captured_at, filename",
                clauses.join(" AND ")
            ),
            params_from_iter(values),
            to_photo,
        )
    }

    // ---------- deleted photos ----------

    /// Take a photo out, with its rating and edits, and remember that it was deleted.
    pub fn remove_photo(&self, photo: &Photo, in_trash: bool) -> Result<()> {
        let mut connection = self.lock();
        let transaction = connection.transaction()?;
        transaction.execute(
            "INSERT OR REPLACE INTO removed_photos (path, filename, file_size, in_trash, removed_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                photo.path,
                photo.filename,
                photo.info.file_size,
                in_trash,
                timestamp()
            ],
        )?;
        transaction.execute("DELETE FROM photos WHERE id = ?1", [photo.id])?;
        transaction.commit()?;
        Ok(())
    }

    /// Photos that were deleted, by path.
    pub fn removed_photos(&self) -> Result<HashMap<String, Removed>> {
        let found = self.rows(
            "SELECT path, filename, file_size, in_trash FROM removed_photos",
            [],
            |row| {
                let removed = Removed {
                    filename: row.get(1)?,
                    file_size: row.get(2)?,
                    in_trash: row.get(3)?,
                };
                Ok((row.get(0)?, removed))
            },
        )?;
        Ok(found.into_iter().collect())
    }

    /// Forget that a photo was deleted.
    pub fn forget_removed(&self, path: &str) -> Result<()> {
        self.lock()
            .execute("DELETE FROM removed_photos WHERE path = ?1", [path])?;
        Ok(())
    }

    /// Let the next scan of a folder find the photos that were only removed from deno.
    pub fn bring_back(&self, folder: &Path) -> Result<usize> {
        let inside = format!(
            "{}{MAIN_SEPARATOR}",
            catalog_path(folder)?.trim_end_matches(MAIN_SEPARATOR)
        );
        Ok(self.lock().execute(
            "DELETE FROM removed_photos
             WHERE in_trash = 0 AND substr(path, 1, length(?1)) = ?1",
            [inside],
        )?)
    }

    /// How many photos there are, whatever the filter.
    pub fn count(&self) -> Result<usize> {
        let sql = format!("SELECT COUNT(*) FROM photos WHERE {}", photos_only());
        let count: i64 = self.lock().query_row(&sql, [], |row| row.get(0))?;
        Ok(count as usize)
    }

    /// Every directory that has photos in it, for the folder tree.
    pub fn directories(&self) -> Result<Vec<String>> {
        self.rows(
            &format!(
                "SELECT DISTINCT directory FROM photos WHERE directory IS NOT NULL AND {} ORDER BY directory",
                photos_only()
            ),
            [],
            |row| row.get(0),
        )
    }

    // ---------- ratings, flags, labels ----------
    //
    // One transaction for a whole selection. Photos that have left the catalog meanwhile are
    // skipped. Each returns how many were changed.

    pub fn set_rating(&self, photo_ids: &[i64], rating: u8) -> Result<usize> {
        if rating > MAX_RATING {
            return Err(Error::BadRating(rating));
        }
        self.update_photos(photo_ids, "rating", &rating)
    }

    pub fn set_flag(&self, photo_ids: &[i64], flag: Flag) -> Result<usize> {
        self.update_photos(photo_ids, "flag", &flag.name())
    }

    pub fn set_color_label(&self, photo_ids: &[i64], label: Option<ColorLabel>) -> Result<usize> {
        self.update_photos(photo_ids, "color_label", &label.map(ColorLabel::name))
    }

    pub fn set_missing(&self, photo_ids: &[i64], missing: bool) -> Result<usize> {
        self.update_photos(photo_ids, "is_missing", &missing)
    }

    fn update_photos(
        &self,
        photo_ids: &[i64],
        column: &'static str,
        value: &dyn ToSql,
    ) -> Result<usize> {
        let mut connection = self.lock();
        let transaction = connection.transaction()?;
        let mut changed = 0;
        {
            let mut statement = transaction
                .prepare_cached(&format!("UPDATE photos SET {column} = ?1 WHERE id = ?2"))?;
            for id in photo_ids {
                changed += statement.execute(params![value, id])?;
            }
        }
        transaction.commit()?;
        Ok(changed)
    }

    // ---------- edits ----------

    pub fn save_edits(&self, photo_id: i64, edits: &EditState) -> Result<()> {
        match self.update_photos(&[photo_id], "edits_json", &edits.to_json())? {
            0 => Err(Error::NoSuchPhoto(photo_id)),
            _ => Ok(()),
        }
    }

    /// Edits for several photos, all or none.
    pub fn save_all_edits(&self, edits: &[(i64, EditState)]) -> Result<()> {
        let mut connection = self.lock();
        let transaction = connection.transaction()?;
        for (id, edits) in edits {
            transaction.execute(
                "UPDATE photos SET edits_json = ?1 WHERE id = ?2",
                params![edits.to_json(), id],
            )?;
        }
        transaction.commit()?;
        Ok(())
    }

    pub fn edits(&self, photo_id: i64) -> Result<EditState> {
        Ok(self
            .photo(photo_id)?
            .map(|photo| photo.edits())
            .unwrap_or_default())
    }

    // ---------- application settings ----------

    pub fn setting(&self, key: &str) -> Result<Option<String>> {
        Ok(self
            .lock()
            .query_row("SELECT value FROM settings WHERE key = ?1", [key], |row| {
                row.get(0)
            })
            .optional()?)
    }

    pub fn set_setting(&self, key: &str, value: &str) -> Result<()> {
        self.lock().execute(
            "INSERT INTO settings (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            [key, value],
        )?;
        Ok(())
    }

    // ---------- presets ----------

    /// Store a look under a name, replacing the preset that has it. Upper and lower case count
    /// as the same name. Denoise is left out: it is decided per photo.
    pub fn save_preset(&self, name: &str, edits: &EditState) -> Result<i64> {
        let name = name.trim();
        if name.is_empty() {
            return Err(Error::EmptyPresetName);
        }
        Ok(self.lock().query_row(
            "INSERT INTO presets (name, edits_json, created_at) VALUES (?1, ?2, ?3)
             ON CONFLICT(name) DO UPDATE SET edits_json = excluded.edits_json RETURNING id",
            params![name, edits.without_denoise().to_json(), timestamp()],
            |row| row.get(0),
        )?)
    }

    pub fn presets(&self) -> Result<Vec<Preset>> {
        self.rows(
            "SELECT * FROM presets ORDER BY name COLLATE NOCASE",
            [],
            to_preset,
        )
    }

    pub fn preset(&self, preset_id: i64) -> Result<Option<Preset>> {
        Ok(self
            .lock()
            .query_row(
                "SELECT * FROM presets WHERE id = ?1",
                [preset_id],
                to_preset,
            )
            .optional()?)
    }

    pub fn preset_by_name(&self, name: &str) -> Result<Option<Preset>> {
        Ok(self
            .lock()
            .query_row(
                "SELECT * FROM presets WHERE name = ?1",
                [name.trim()],
                to_preset,
            )
            .optional()?)
    }

    pub fn delete_preset(&self, preset_id: i64) -> Result<()> {
        self.lock()
            .execute("DELETE FROM presets WHERE id = ?1", [preset_id])?;
        Ok(())
    }

    fn rows<T>(
        &self,
        sql: &str,
        values: impl rusqlite::Params,
        read: impl FnMut(&Row) -> rusqlite::Result<T>,
    ) -> Result<Vec<T>> {
        let connection = self.lock();
        let mut statement = connection.prepare(sql)?;
        let found = statement
            .query_map(values, read)?
            .collect::<rusqlite::Result<_>>()?;
        Ok(found)
    }
}

const SCHEMA: &str = "
    CREATE TABLE IF NOT EXISTS folders (
        id       INTEGER PRIMARY KEY,
        path     TEXT NOT NULL UNIQUE,
        added_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS photos (
        id              INTEGER PRIMARY KEY,
        folder_id       INTEGER NOT NULL REFERENCES folders(id) ON DELETE CASCADE,
        path            TEXT NOT NULL UNIQUE,
        directory       TEXT,
        filename        TEXT NOT NULL,
        file_mtime      REAL,
        file_size       INTEGER,
        captured_at     TEXT,
        camera_model    TEXT,
        lens_model      TEXT,
        iso             REAL,
        aperture        REAL,
        shutter_speed   REAL,
        focal_length_mm REAL,
        width           INTEGER,
        height          INTEGER,
        rating          INTEGER NOT NULL DEFAULT 0,
        flag            TEXT NOT NULL DEFAULT 'none',
        color_label     TEXT,
        edits_json      TEXT,
        is_missing      INTEGER NOT NULL DEFAULT 0
    );
    CREATE TABLE IF NOT EXISTS presets (
        id         INTEGER PRIMARY KEY,
        name       TEXT NOT NULL UNIQUE COLLATE NOCASE,
        edits_json TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS settings (
        key   TEXT PRIMARY KEY,
        value TEXT NOT NULL
    );
    -- Only the Rust version knows this one.
    CREATE TABLE IF NOT EXISTS removed_photos (
        path       TEXT PRIMARY KEY,
        filename   TEXT NOT NULL,
        file_size  INTEGER,
        in_trash   INTEGER NOT NULL,
        removed_at TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_photos_folder ON photos(folder_id);
    CREATE INDEX IF NOT EXISTS idx_photos_rating ON photos(rating);
";

fn schema_version(connection: &Connection) -> rusqlite::Result<i64> {
    connection.pragma_query_value(None, "user_version", |row| row.get(0))
}

/// Bring an older catalog up to date. Version 2 added `directory`.
fn migrate(connection: &mut Connection) -> Result<()> {
    if schema_version(connection)? >= SCHEMA_VERSION {
        return Ok(());
    }
    let transaction = connection.transaction()?;
    let has_directory = transaction
        .prepare("SELECT 1 FROM pragma_table_info('photos') WHERE name = 'directory'")?
        .exists([])?;
    if !has_directory {
        transaction.execute("ALTER TABLE photos ADD COLUMN directory TEXT", [])?;
        transaction.execute(
            "CREATE INDEX IF NOT EXISTS idx_photos_directory ON photos(directory)",
            [],
        )?;
    }
    let undirected: Vec<(i64, String)> = transaction
        .prepare("SELECT id, path FROM photos WHERE directory IS NULL")?
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    for (id, path) in undirected {
        let directory = Path::new(&path)
            .parent()
            .map(|parent| parent.to_string_lossy().into_owned());
        transaction.execute(
            "UPDATE photos SET directory = ?1 WHERE id = ?2",
            params![directory, id],
        )?;
    }
    transaction.pragma_update(None, "user_version", SCHEMA_VERSION)?;
    transaction.commit()?;
    Ok(())
}

/// Hides the JPEGs that were catalogued before deno was RAW only.
fn photos_only() -> String {
    let suffixes = RAW_SUFFIXES.map(|suffix| format!("filename LIKE '%.{suffix}'"));
    format!("({})", suffixes.join(" OR "))
}

fn to_photo(row: &Row) -> rusqlite::Result<Photo> {
    Ok(Photo {
        id: row.get("id")?,
        folder_id: row.get("folder_id")?,
        path: row.get("path")?,
        filename: row.get("filename")?,
        directory: row.get("directory")?,
        info: FileInfo {
            file_mtime: row.get("file_mtime")?,
            file_size: row.get("file_size")?,
            captured_at: row.get("captured_at")?,
            camera_model: row.get("camera_model")?,
            lens_model: row.get("lens_model")?,
            iso: row.get("iso")?,
            aperture: row.get("aperture")?,
            shutter_speed: row.get("shutter_speed")?,
            focal_length_mm: row.get("focal_length_mm")?,
            width: row.get("width")?,
            height: row.get("height")?,
        },
        rating: row.get("rating")?,
        flag: Flag::from_name(&row.get::<_, String>("flag")?),
        color_label: row
            .get::<_, Option<String>>("color_label")?
            .and_then(|name| ColorLabel::from_name(&name)),
        is_missing: row.get("is_missing")?,
        edits_json: row.get("edits_json")?,
    })
}

fn to_preset(row: &Row) -> rusqlite::Result<Preset> {
    Ok(Preset {
        id: row.get("id")?,
        name: row.get("name")?,
        edits_json: row.get("edits_json")?,
    })
}

fn timestamp() -> String {
    jiff::Timestamp::now()
        .strftime("%Y-%m-%d %H:%M:%S")
        .to_string()
}

/// The one spelling of a path the catalog uses: absolute, with links and `..` resolved as far
/// as the path exists. Same as Python's `Path.resolve()`.
fn catalog_path(path: &Path) -> Result<String> {
    let absolute = std::path::absolute(path).map_err(|source| Error::File {
        path: path.to_path_buf(),
        source,
    })?;
    let mut resolved = PathBuf::new();
    for part in absolute.components() {
        match part {
            Component::ParentDir => {
                resolved.pop();
            }
            part => {
                resolved.push(part);
                if let Ok(real) = resolved.canonicalize() {
                    resolved = real;
                }
            }
        }
    }
    resolved
        .into_os_string()
        .into_string()
        .map_err(|path| Error::PathNotText(path.into()))
}

/// How many photos hold edits made with an engine this version doesn't have.
pub fn on_older_engines(photos: &[Photo]) -> usize {
    photos
        .iter()
        .filter(|photo| photo.edits().tone.engine != ENGINE_CURRENT)
        .count()
}

#[cfg(test)]
mod tests;
