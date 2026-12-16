//! What a client shares with the app around it: the config folder, engine resources and thread
//! count, the book-learning log, and the saved GGS credentials.

use std::path::PathBuf;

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

pub fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn learn_log_append(e: &LearnEntry) {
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

pub fn read_credentials() -> Option<(String, String)> {
    for c in [
        ".ggs_credentials",
        "../.ggs_credentials",
        "../../.ggs_credentials",
    ] {
        if let Ok(s) = std::fs::read_to_string(c) {
            if let Some((l, p)) = s.lines().next().and_then(|l| l.split_once(':')) {
                return Some((l.trim().to_string(), p.trim().to_string()));
            }
        }
    }
    None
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
            // An engine that has played both on a clock and at a level holds both tables.
            largest(|b| kuroobi::clock::table_bytes(b) + kuroobi::midgame::SharedTt::bytes(b)),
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
