//! What a client shares with the app around it: the config folder, engine resources and thread
//! count, the book-learning log, and the saved GGS credentials.

use std::path::PathBuf;

use kuroobi::engine::EngineConfig;
use kuroobi::resources::Resources;
use serde::{Deserialize, Serialize};

pub fn auto_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| (n.get() / 2).max(1))
        .unwrap_or(4)
}

pub fn config_dir() -> PathBuf {
    dirs_config()
        .unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../..")))
        .join("kuroobi")
}

pub fn resources_path() -> PathBuf {
    config_dir().join("resources.conf")
}

pub fn learn_log_path() -> PathBuf {
    if let Ok(p) = std::env::var("KUROOBI_LEARN_LOG") {
        return PathBuf::from(p);
    }
    config_dir().join("learn_log.jsonl")
}

pub fn dirs_config() -> Option<PathBuf> {
    kuroobi::resources::user_config_dir()
}

pub fn resources() -> Resources {
    Resources::load(&resources_path())
}

/// The threads a search gets: the setting, or half this machine's.
pub fn search_threads(res: &Resources) -> usize {
    res.threads.unwrap_or_else(auto_threads)
}

/// An engine on the files, threads and tables of the resource settings as they are now.
pub fn engine_config() -> EngineConfig {
    let res = resources();
    EngineConfig {
        endgame: res.endgame_path(),
        eval: res.eval_path(),
        book: res.book_path(),
        threads: search_threads(&res),
        midgame_hash_bits: res.hash_mid_bits(),
        solver_hash_bits: res.hash_end_bits(),
        ..Default::default()
    }
}

#[derive(Serialize, Deserialize, Clone)]
pub struct LearnEntry {
    pub at: u64,
    pub kifu: String,
    pub black: u8,
    pub white: u8,
    pub positions: u32,
    #[serde(default)]
    pub start: String,
    #[serde(default)]
    pub changes: Vec<LearnChange>,
    #[serde(default)]
    pub opponent: String,
    #[serde(default)]
    pub my_color: String,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct LearnChange {
    pub ply: usize,
    pub mv: String,
    pub before: Option<f32>,
    pub after: f32,
    pub best: f32,
    #[serde(default)]
    pub new_entry: bool,
}

impl LearnChange {
    pub fn of(c: &kuroobi::learn::BackupChange) -> LearnChange {
        LearnChange {
            ply: c.ply,
            mv: c.mv.to_kifu(),
            before: c.before,
            after: c.after,
            best: c.best,
            new_entry: c.new_entry,
        }
    }
}

pub fn epoch_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

pub fn now_secs() -> u64 {
    epoch_ms() / 1000
}

/// Queues a finished game for the book and returns the positions it will search. Once learned it goes into the
/// learning log; `said` gets what came of it, on the learner's thread.
pub fn learn_game(
    cfg: EngineConfig,
    start: Option<String>,
    kifu: String,
    opponent: String,
    my_color: &str,
    said: impl FnOnce(Result<String, String>) + Send + 'static,
) -> Result<usize, String> {
    let (_, end) = kuroobi::learn::replay(start.as_deref(), &kifu)?;
    let mut entry = LearnEntry {
        at: now_secs(),
        kifu: kifu.clone(),
        black: end.black.count_ones() as u8,
        white: end.white.count_ones() as u8,
        positions: 0,
        start: start.clone().unwrap_or_default(),
        changes: Vec::new(),
        opponent,
        my_color: my_color.to_string(),
    };
    let done = move |positions, r: Result<kuroobi::learn::BackupOutcome, String>| {
        said(r.map(|out| {
            entry.positions = positions;
            entry.changes = out.changes.iter().map(LearnChange::of).collect();
            learn_log_append(&entry);
            format!(
                "{} values updated, {} positions added",
                out.updated, out.added
            )
        }))
    };
    play::learner().submit(
        cfg,
        play::LearnTask {
            start,
            kifu,
            done: Box::new(done),
        },
    )
}

fn learn_log_append(e: &LearnEntry) {
    let path = learn_log_path();
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let Ok(line) = serde_json::to_string(e) else {
        return;
    };
    append_line(&path, &line);
    trim_learn_log(&path);
}

pub fn append_line(path: &std::path::Path, line: &str) {
    use std::io::Write as _;
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = writeln!(f, "{line}");
    }
}

/// Moves a log past `cap` bytes to `<name>.1`, over the one before it.
pub fn roll_if_large(p: &std::path::Path, cap: u64) {
    if std::fs::metadata(p).is_ok_and(|m| m.len() > cap) {
        let _ = std::fs::rename(p, p.with_extension("log.1"));
    }
}

pub const LEARN_LOG_MAX: usize = 200;

pub fn trim_learn_log(path: &std::path::Path) {
    let Ok(text) = std::fs::read_to_string(path) else {
        return;
    };
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() <= LEARN_LOG_MAX + 100 {
        return;
    }
    let keep = lines[lines.len() - LEARN_LOG_MAX..].join("\n");
    let _ = kuroobi::resources::write_whole(path, &(keep + "\n"), false);
}

/// The `login:password` a credentials file starts with.
pub fn login_line(text: &str) -> Option<(String, String)> {
    let (l, p) = text.lines().next()?.split_once(':')?;
    Some((l.trim().to_string(), p.trim().to_string()))
}

pub fn read_credentials() -> Option<(String, String)> {
    for c in [
        ".ggs_credentials",
        "../.ggs_credentials",
        "../../.ggs_credentials",
    ] {
        if let Ok(s) = std::fs::read_to_string(c) {
            if let Some(found) = login_line(&s) {
                return Some(found);
            }
        }
    }
    None
}

/// What a screen needs to size the transposition tables.
#[derive(Clone, Default, Serialize)]
pub struct TableRange {
    pub min: u32,
    /// The midgame and the endgame table's.
    pub max: [u32; 2],
    /// Bytes an entry of the search's and the solver's table takes.
    pub entry: [usize; 2],
}

pub fn table_range() -> TableRange {
    TableRange {
        min: kuroobi::resources::HASH_BITS_MIN,
        max: hash_bits_max(),
        entry: [
            kuroobi::clock::table_bytes(10) >> 10,
            kuroobi::solver::table_bytes(10) >> 10,
        ],
    }
}

/// The largest midgame and endgame table bits offered here: each side of an engine fits in half the memory.
pub fn hash_bits_max() -> [u32; 2] {
    /// Offered on every machine, and where the memory is not known.
    const ALWAYS: u32 = 26;
    static MAX: std::sync::OnceLock<[u32; 2]> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        let half = total_memory() / 2;
        let largest = |bytes: fn(u32) -> usize| {
            (ALWAYS..=kuroobi::resources::HASH_BITS_MAX)
                .rfind(|&b| bytes(b) as u64 <= half)
                .unwrap_or(ALWAYS)
        };
        [
            largest(kuroobi::clock::table_bytes),
            largest(kuroobi::solver::table_bytes),
        ]
    })
}

/// This machine's memory in bytes; 0 where it is not known.
#[cfg(target_os = "macos")]
pub fn total_memory() -> u64 {
    let mut sz: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    let Ok(name) = std::ffi::CString::new("hw.memsize") else {
        return 0;
    };
    unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            &mut sz as *mut _ as *mut libc::c_void,
            &mut len,
            std::ptr::null_mut(),
            0,
        );
    }
    sz
}

#[cfg(windows)]
pub fn total_memory() -> u64 {
    #[repr(C)]
    #[derive(Default)]
    struct Status {
        size: u32,
        load: u32,
        total: u64,
        rest: [u64; 6],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(out: *mut Status) -> i32;
    }
    let mut s = Status {
        size: std::mem::size_of::<Status>() as u32,
        ..Default::default()
    };
    // SAFETY: `s` is a MEMORYSTATUSEX holding its own size.
    if unsafe { GlobalMemoryStatusEx(&mut s) } == 0 {
        return 0;
    }
    s.total
}

#[cfg(not(any(target_os = "macos", windows)))]
pub fn total_memory() -> u64 {
    0
}
