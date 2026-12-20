//! The weights the engine plays with: which release they are, whether a newer one is out, and its download.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use ::ggs::env::{resources, resources_path};
use kuroobi::engine::Engine;
use kuroobi::stop::StopHandle;
use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager, State};
use weights::fetch::{self, Error, Source};
use weights::Manifest;

use crate::{Activity, App};

const CHECK_EVERY: u64 = 24 * 60 * 60;

#[derive(Default)]
struct Now {
    /// The newest release for this build, as last seen.
    latest: Option<Manifest>,
    /// The user asked, and this is the answer.
    asked: bool,
    checking: bool,
    /// Bytes held while downloading.
    held: Option<u64>,
    error: Option<&'static str>,
    /// Why the engine cannot load its weights.
    lack: Option<&'static str>,
}

static NOW: Mutex<Now> = Mutex::new(Now {
    latest: None,
    asked: false,
    checking: false,
    held: None,
    error: None,
    lack: None,
});
static CANCEL: AtomicBool = AtomicBool::new(false);
static APP: OnceLock<AppHandle> = OnceLock::new();

fn change(f: impl FnOnce(&mut Now)) {
    f(&mut NOW.lock().unwrap_or_else(|e| e.into_inner()));
    if let Some(app) = APP.get() {
        let _ = app.emit("weights-changed", ());
    }
}

#[derive(Serialize)]
pub struct Release {
    version: String,
    created: String,
    bytes: u64,
}

impl From<&Manifest> for Release {
    fn from(m: &Manifest) -> Self {
        Release {
            version: m.full_version(),
            created: m.created.clone(),
            bytes: m.bytes(),
        }
    }
}

#[derive(Serialize)]
pub struct Status {
    /// The downloaded release in use; none while a folder's weights are.
    used: Option<Release>,
    /// Whether there are downloaded weights to go back to.
    downloaded: bool,
    /// The release to download: one newer than the one in use.
    offer: Option<Release>,
    newest: bool,
    checking: bool,
    held: Option<u64>,
    error: Option<&'static str>,
    lack: Option<&'static str>,
}

fn used() -> Option<Manifest> {
    fetch::manifest_in(&resources().downloaded_dir()?)
}

fn installed_for_this_build() -> bool {
    let m = kuroobi::resources::installed().and_then(|dir| fetch::manifest_in(&dir));
    m.is_some_and(|m| weights::version_of(&m.id).is_some())
}

/// What to download: a release newer than the one in use or, with no readable one in use, the newest.
fn offer<'a>(now: &'a Now, used: Option<&Manifest>) -> Option<&'a Manifest> {
    let used = used.filter(|_| now.lack.is_none());
    let latest = now.latest.as_ref();
    latest.filter(|m| used.is_none_or(|u| m.version > u.version))
}

#[tauri::command(async)]
pub fn weights_status() -> Status {
    let used = used();
    let now = NOW.lock().unwrap_or_else(|e| e.into_inner());
    let offer = offer(&now, used.as_ref());
    Status {
        newest: now.asked && now.latest.is_some() && offer.is_none(),
        offer: offer.map(Release::from),
        used: used.as_ref().map(Release::from),
        downloaded: installed_for_this_build(),
        checking: now.checking,
        held: now.held,
        error: now.error,
        lack: now.lack,
    }
}

fn key(e: &Error) -> &'static str {
    match e {
        Error::Offline => "err.weights_offline",
        Error::Status(_) => "err.weights_status",
        Error::Damaged => "err.weights_damaged",
        Error::Disk(_) => "err.weights_disk",
        Error::Cancelled => "",
    }
}

/// When the last check was, and what it found.
fn checked_path() -> Option<PathBuf> {
    Some(fetch::root()?.join("checked"))
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// What the last check found, unless it is a day old.
fn recall() -> Option<Option<Manifest>> {
    let text = std::fs::read_to_string(checked_path()?).ok()?;
    let (at, found) = text.split_once('\n')?;
    let age = unix_now().checked_sub(at.parse().ok()?)?;
    (age < CHECK_EVERY).then(|| Manifest::parse(found).ok())
}

fn look() {
    let found = Source::default().latest();
    if let (Ok(found), Some(path)) = (&found, checked_path()) {
        let body = found.as_ref().map(Manifest::to_json).unwrap_or_default();
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let text = format!("{}\n{body}", unix_now());
        let _ = kuroobi::resources::write_whole(&path, &text, false);
    }
    change(|n| {
        n.checking = false;
        match found {
            Ok(Some(m)) => n.latest = Some(m),
            Ok(None) => {
                n.latest = None;
                n.error = Some("err.weights_none");
            }
            Err(e) => n.error = Some(key(&e)),
        }
    });
}

/// Starts looking for the newest release unless it is already being looked for or downloaded.
fn check(asked: bool) {
    let mut start = false;
    change(|n| {
        if !n.checking && n.held.is_none() {
            start = true;
            n.checking = true;
            n.asked = asked;
            n.error = None;
        }
    });
    if start {
        std::thread::spawn(look);
    }
}

/// Called with the result of every load of the engine.
pub fn loaded(result: &Result<(), String>) {
    let lack = result.as_ref().err().and_then(|e| {
        let key = e.split('|').next()?;
        if key.ends_with("_weights_shape") {
            Some("refused")
        } else {
            key.ends_with("_weights_missing").then_some("missing")
        }
    });
    let mut first = false;
    change(|n| {
        first = lack.is_some() && n.lack.is_none() && n.latest.is_none();
        n.lack = lack;
    });
    if first {
        check(false);
    }
}

/// Looks for a newer release once a day, while a downloaded one is in use.
pub fn start(app: &AppHandle) {
    let _ = APP.set(app.clone());
    if used().is_none() {
        return;
    }
    match recall() {
        Some(found) => change(|n| n.latest = found),
        None => {
            // Nobody asked, so a failure is not shown.
            std::thread::spawn(|| {
                change(|n| n.checking = true);
                look();
                change(|n| {
                    if !n.asked {
                        n.error = None;
                    }
                });
            });
        }
    }
}

#[tauri::command(async)]
pub fn weights_check() {
    check(true);
}

#[tauri::command(async)]
pub fn weights_cancel() {
    CANCEL.store(true, Relaxed);
}

#[tauri::command(async)]
pub fn weights_download(app: State<App>) -> Result<(), String> {
    let root = fetch::root().ok_or("err.weights_disk")?;
    let handles = (app.engine.clone(), app.stop.clone(), app.activity.clone());
    let (mut start, mut known) = (false, false);
    change(|n| {
        start = n.held.is_none() && !n.checking;
        known = n.latest.is_some();
        if start {
            n.checking = !known;
            n.error = None;
        }
    });
    if !start {
        return Ok(());
    }
    std::thread::spawn(move || {
        if !known {
            look();
        }
        let used = used();
        let mut target = None;
        change(|n| {
            target = offer(n, used.as_ref()).cloned();
            n.held = target.as_ref().map(|_| 0);
        });
        if let Some(m) = target {
            fetch_and_use(&root, &m, handles);
        }
    });
    Ok(())
}

type Handles = (
    Arc<Mutex<Option<Engine>>>,
    Arc<Mutex<Option<StopHandle>>>,
    Arc<Mutex<Activity>>,
);

fn fetch_and_use(root: &Path, m: &Manifest, handles: Handles) {
    CANCEL.store(false, Relaxed);
    let mut told = Instant::now();
    let done = Source::default().install(root, m, |held| {
        if told.elapsed() >= Duration::from_millis(200) {
            told = Instant::now();
            change(|n| n.held = Some(held));
        }
        !CANCEL.load(Relaxed)
    });
    let saved = done.map_err(|e| key(&e)).and_then(|()| {
        let mut r = resources();
        r.use_downloaded();
        r.save(&resources_path()).map_err(|_| "err.weights_disk")
    });
    change(|n| {
        n.held = None;
        n.error = saved.err().filter(|k| !k.is_empty());
    });
    if saved.is_ok() {
        let (engine, stop, activity) = handles;
        crate::reload_engine(engine, stop, activity);
        if let Some(app) = APP.get() {
            let _ = app.emit("resources-changed", ());
        }
    }
}

/// Plays with the weights in a folder the user picked or, with none, with the downloaded ones.
#[tauri::command(async)]
pub fn weights_folder(handle: AppHandle, path: Option<String>) -> Result<(), String> {
    let mut r = resources();
    match path {
        Some(path) => r.use_folder(PathBuf::from(path)),
        None => r.use_downloaded(),
    }
    r.save(&resources_path())?;
    change(|n| n.error = None);
    let app = handle.state::<App>();
    crate::reload_engine(app.engine.clone(), app.stop.clone(), app.activity.clone());
    let _ = handle.emit("resources-changed", ());
    Ok(())
}
