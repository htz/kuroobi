//! Locates the files the engine needs (weights, opening book).

use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Resources {
    pub dir: Option<PathBuf>,
    pub endgame: Option<PathBuf>,
    pub eval: Option<PathBuf>,
    pub book: Option<PathBuf>,
    pub threads: Option<usize>,
    pub hash_mid: Option<u32>,
    pub hash_end: Option<u32>,
}

pub const HASH_BITS_MIN: u32 = 16;
/// The tables are indexed by the low 32 bits of the position's hash.
pub const HASH_BITS_MAX: u32 = 32;

#[cfg(feature = "developer")]
pub fn default_dir() -> PathBuf {
    if let Ok(d) = std::env::var("KUROOBI_WEIGHTS_DIR") {
        return PathBuf::from(d);
    }
    for c in ["weights", "../weights", "../../weights"] {
        let p = PathBuf::from(c);
        if p.join("eval.zst").exists() {
            return p;
        }
    }
    PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/weights"))
}

/// Where the app keeps its own files: what it learns goes beside the book, so a folder it can write to.
#[cfg(not(feature = "developer"))]
pub fn default_dir() -> PathBuf {
    user_config_dir().unwrap_or_default().join("kuroobi")
}

#[cfg(feature = "developer")]
fn dir_from_env() -> bool {
    std::env::var_os("KUROOBI_WEIGHTS_DIR").is_some()
}

#[cfg(not(feature = "developer"))]
fn dir_from_env() -> bool {
    false
}

/// The file in [`downloads_dir`] that names the downloaded weights in use.
pub const INSTALLED: &str = "current";

/// The folder the app downloads weights into.
pub fn downloads_dir() -> Option<PathBuf> {
    Some(user_config_dir()?.join("kuroobi/weights"))
}

/// The downloaded weights, whether or not they are the ones in use.
pub fn installed() -> Option<PathBuf> {
    installed_in(&downloads_dir()?)
}

fn installed_in(downloads: &Path) -> Option<PathBuf> {
    let id = std::fs::read_to_string(downloads.join(INSTALLED)).ok()?;
    let id = id.trim();
    let plain = id.starts_with('v') && !id.contains(['/', '\\']);
    let dir = downloads.join(id);
    (plain && dir.is_dir()).then_some(dir)
}

/// The folder the app downloads the book into; what is learned beside it stays there from one version to the next.
pub fn book_downloads_dir() -> Option<PathBuf> {
    Some(user_config_dir()?.join("kuroobi/book"))
}

/// `Contents/Resources` of the macOS app bundle this program runs from, if it runs from one.
pub fn bundle_resources() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?.canonicalize().ok()?;
    let macos = exe.parent()?;
    let contents = macos.parent()?;
    let in_bundle = macos.file_name()? == "MacOS"
        && contents.file_name()? == "Contents"
        && contents.parent()?.extension()? == "app";
    in_bundle.then(|| contents.join("Resources"))
}

/// The per-user settings folder (`~/Library/Application Support` on macOS, `%APPDATA%` on Windows).
pub fn user_config_dir() -> Option<PathBuf> {
    if let Ok(d) = std::env::var("XDG_CONFIG_HOME") {
        return Some(PathBuf::from(d));
    }
    // Some Windows shells set HOME too, and a launch from one must not find other settings.
    #[cfg(windows)]
    if let Ok(d) = std::env::var("APPDATA") {
        return Some(PathBuf::from(d));
    }
    let home = std::env::var("HOME").ok()?;
    #[cfg(target_os = "macos")]
    return Some(PathBuf::from(home).join("Library/Application Support"));
    #[cfg(not(target_os = "macos"))]
    return Some(PathBuf::from(home).join(".config"));
}

/// The named pipe that stands in for the control socket at `socket`: one per folder, however the folder is spelled.
#[cfg(windows)]
pub fn control_pipe(socket: &Path) -> PathBuf {
    let dir = socket.parent().unwrap_or(Path::new("."));
    let dir = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    let mut h = 0xcbf2_9ce4_8422_2325u64; // FNV-1a
    for b in dir.to_string_lossy().to_lowercase().bytes() {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    PathBuf::from(format!(r"\\.\pipe\kuroobi-control-{h:016x}"))
}

/// `canonicalize` as a person writes the path.
pub fn real_path(p: &Path) -> std::io::Result<PathBuf> {
    std::fs::canonicalize(p).map(plain)
}

/// Drops the `\\?\` Windows puts before a canonical path: it reads badly, and `..` and .NET do not work past it.
fn plain(p: PathBuf) -> PathBuf {
    if cfg!(windows) {
        if let Some(s) = p.to_str().and_then(|s| s.strip_prefix(r"\\?\")) {
            if !s.starts_with("UNC") {
                return PathBuf::from(s);
            }
        }
    }
    p
}

/// Replaces `path` with `text` in one step, so a crash while saving leaves the old file whole.
/// `private`: only the user may read it (elsewhere than on Windows, whose user folders are private already).
pub fn write_whole(path: &Path, text: &str, private: bool) -> std::io::Result<()> {
    // A linked settings file stays a link.
    let path = &std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mut tmp = path.clone().into_os_string();
    tmp.push(".tmp");
    let mut open = std::fs::OpenOptions::new();
    open.write(true).create(true).truncate(true);
    #[cfg(unix)]
    if private {
        std::os::unix::fs::OpenOptionsExt::mode(&mut open, 0o600);
    }
    #[cfg(not(unix))]
    let _ = private;
    let saved = open
        .open(&tmp)
        .and_then(|mut f| {
            std::io::Write::write_all(&mut f, text.as_bytes())?;
            f.sync_all()
        })
        .and_then(|()| std::fs::rename(&tmp, path));
    if saved.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    saved
}

fn hash_bits(configured: Option<u32>, default: u32) -> u32 {
    configured
        .filter(|b| (HASH_BITS_MIN..=HASH_BITS_MAX).contains(b))
        .unwrap_or(default)
}

impl Resources {
    pub fn load(path: &Path) -> Resources {
        let Ok(text) = std::fs::read_to_string(path) else {
            return Resources::default();
        };
        let mut r = Resources::default();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let v = v.trim();
            if v.is_empty() {
                continue;
            }
            let path = || Some(plain(PathBuf::from(v)));
            match k.trim() {
                "dir" => r.dir = path(),
                "endgame" => r.endgame = path(),
                "eval" => r.eval = path(),
                "book" => r.book = path(),
                "threads" => r.threads = v.parse().ok(),
                "hash_mid" => r.hash_mid = v.parse().ok(),
                "hash_end" => r.hash_end = v.parse().ok(),
                _ => {}
            }
        }
        r
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let mut out = String::from("# Locations of the files Kuroobi uses\n");
        // Saved absolute: a relative path would mean another file when launched from elsewhere.
        let mut put = |k: &str, v: &Option<PathBuf>| {
            if let Some(p) = v {
                let p = real_path(p)
                    .or_else(|_| std::path::absolute(p))
                    .unwrap_or_else(|_| p.clone());
                out.push_str(&format!("{k}={}\n", p.display()));
            }
        };
        put("dir", &self.dir);
        put("endgame", &self.endgame);
        put("eval", &self.eval);
        put("book", &self.book);
        if let Some(n) = self.threads {
            out.push_str(&format!("threads={n}\n"));
        }
        if let Some(n) = self.hash_mid {
            out.push_str(&format!("hash_mid={n}\n"));
        }
        if let Some(n) = self.hash_end {
            out.push_str(&format!("hash_end={n}\n"));
        }
        write_whole(path, &out, false).map_err(|e| e.to_string())
    }

    pub fn hash_mid_bits(&self) -> u32 {
        hash_bits(self.hash_mid, 22)
    }

    pub fn hash_end_bits(&self) -> u32 {
        hash_bits(self.hash_end, 24)
    }

    pub fn dir(&self) -> PathBuf {
        self.dir.clone().unwrap_or_else(default_dir)
    }

    /// The downloaded weights, unless files or a folder were chosen over them.
    pub fn downloaded_dir(&self) -> Option<PathBuf> {
        let own =
            self.dir.is_some() || self.eval.is_some() || self.endgame.is_some() || dir_from_env();
        (!own).then(installed)?
    }

    /// Goes over to the weights in `dir`, or with none to the downloaded ones, keeping the book in use.
    pub fn use_weights(&mut self, dir: Option<PathBuf>) {
        let book = self.book_path();
        self.book = book.exists().then_some(book);
        self.dir = dir;
        self.eval = None;
        self.endgame = None;
    }

    fn network(&self, chosen: &Option<PathBuf>, name: &str) -> PathBuf {
        match (self.downloaded_dir(), chosen) {
            (Some(dir), _) => dir.join(name),
            (None, Some(p)) => p.clone(),
            (None, None) => self.dir().join(name),
        }
    }

    pub fn endgame_path(&self) -> PathBuf {
        self.network(&self.endgame, "endgame.zst")
    }

    pub fn eval_path(&self) -> PathBuf {
        self.network(&self.eval, "eval.zst")
    }

    pub fn book_path(&self) -> PathBuf {
        self.book_path_with(book_downloads_dir().map(|d| d.join("book.zst")))
    }

    /// The chosen book, then the downloaded one unless a folder was chosen over it, then the folder's.
    fn book_path_with(&self, downloaded: Option<PathBuf>) -> PathBuf {
        if let Some(p) = &self.book {
            return p.clone();
        }
        // Outside developers' builds, choosing a folder of weights moves neither the book nor what was learned
        // beside it.
        let own = cfg!(feature = "developer") && (self.dir.is_some() || dir_from_env());
        let dir = if cfg!(feature = "developer") {
            self.dir()
        } else {
            default_dir()
        };
        downloaded
            .filter(|p| !own && p.exists())
            .unwrap_or_else(|| dir.join("book.zst"))
    }

    pub fn detailed(&self) -> Vec<(&'static str, PathBuf, bool, u64, String)> {
        let items = [
            ("endgame", self.endgame_path()),
            ("eval", self.eval_path()),
            ("book", self.book_path()),
        ];
        items
            .into_iter()
            .map(|(name, p)| {
                let size = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                let ok = p.exists();
                let kind = if ok && name == "eval" {
                    nnue_header(&p).unwrap_or_default()
                } else {
                    String::new()
                };
                (name, p, ok, size, kind)
            })
            .collect()
    }
}

fn nnue_header(p: &std::path::Path) -> Option<String> {
    let mut f = crate::weights_file::open(p).ok()?;
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).ok()?;
    let magic = std::str::from_utf8(&magic).ok()?;
    let shipped = magic == "KUROEVAL";
    if !shipped && !magic.starts_with("BBRVNN") {
        return None;
    }
    if shipped {
        f.read_exact(&mut [0u8; 12]).ok()?; // the format and the pattern set's fingerprint
    }
    let mut h = [0u8; 4];
    f.read_exact(&mut h).ok()?;
    let h = u32::from_le_bytes(h);
    Some(format!("{magic} / H{h}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_save_replaces_the_file_whole_and_leaves_nothing_beside_it() {
        let dir = std::env::temp_dir().join(format!("kuroobi-save-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("a.conf");
        write_whole(&path, "a much longer first text", false).unwrap();
        write_whole(&path, "second", true).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "second");
        let left = std::fs::read_dir(&dir).unwrap().count();
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(left, 1);
    }

    #[test]
    fn the_downloaded_weights_are_the_ones_current_names() {
        let root = std::env::temp_dir().join(format!("kuroobi-current-{}", std::process::id()));
        std::fs::create_dir_all(root.join("v1.3")).unwrap();
        assert_eq!(installed_in(&root), None);
        for (id, found) in [
            ("v1.3\n", true),
            ("v1.4", false),
            ("v/..", false),
            ("", false),
        ] {
            std::fs::write(root.join(INSTALLED), id).unwrap();
            let want = found.then(|| root.join("v1.3"));
            assert_eq!(installed_in(&root), want, "{id:?}");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn going_over_to_other_weights_keeps_the_book() {
        let dir = std::env::temp_dir().join(format!("kuroobi-over-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("book.zst"), "").unwrap();
        let mut r = Resources {
            dir: Some(dir.clone()),
            eval: Some(dir.join("other.zst")),
            ..Default::default()
        };
        for to in [None, Some(PathBuf::from("/lab"))] {
            r.use_weights(to.clone());
            assert_eq!((&r.dir, &r.eval), (&to, &None));
            assert_eq!(r.book, Some(dir.join("book.zst")));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn falls_back_to_the_directory() {
        let r = Resources {
            dir: Some(PathBuf::from("/tmp/w")),
            ..Default::default()
        };
        assert_eq!(r.eval_path(), PathBuf::from("/tmp/w/eval.zst"));
        assert_eq!(r.book_path(), PathBuf::from("/tmp/w/book.zst"));
    }

    #[test]
    fn the_downloaded_book_is_used_until_a_book_or_a_folder_is_chosen() {
        let dir = std::env::temp_dir().join(format!("kuroobi-bookdl-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let got = dir.join("book.zst");
        let none = Resources::default();
        assert_ne!(none.book_path_with(Some(got.clone())), got);
        std::fs::write(&got, "").unwrap();
        if !dir_from_env() {
            assert_eq!(none.book_path_with(Some(got.clone())), got);
        }
        let chosen = Resources {
            book: Some(PathBuf::from("/other/opening.txt")),
            ..Default::default()
        };
        assert_eq!(
            chosen.book_path_with(Some(got.clone())),
            PathBuf::from("/other/opening.txt")
        );
        #[cfg(feature = "developer")]
        {
            let folder = Resources {
                dir: Some(PathBuf::from("/tmp/w")),
                ..Default::default()
            };
            assert_eq!(
                folder.book_path_with(Some(got.clone())),
                PathBuf::from("/tmp/w/book.zst")
            );
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn individual_paths_win() {
        let r = Resources {
            dir: Some(PathBuf::from("/tmp/w")),
            book: Some(PathBuf::from("/other/opening.txt")),
            ..Default::default()
        };
        assert_eq!(r.book_path(), PathBuf::from("/other/opening.txt"));
        assert_eq!(r.endgame_path(), PathBuf::from("/tmp/w/endgame.zst"));
    }

    #[test]
    fn round_trips_through_a_file() {
        let dir = std::env::temp_dir().join("kuroobi_res_test");
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("resources.json");
        let r = Resources {
            dir: Some(dir.join("w")),
            book: Some(dir.join("b.txt")),
            ..Default::default()
        };
        r.save(&p).unwrap();
        let back = Resources::load(&p);
        assert_eq!(back.dir, r.dir);
        assert_eq!(back.book, r.book);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn relative_paths_are_saved_absolute() {
        let dir = std::env::temp_dir().join(format!("kuroobi-res-abs-{}", std::process::id()));
        let path = dir.join("resources.conf");
        let r = Resources {
            dir: Some(PathBuf::from("weights")),
            ..Default::default()
        };
        r.save(&path).unwrap();
        let back = Resources::load(&path);
        assert!(back.dir.unwrap().is_absolute());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn paths_are_kept_as_a_person_writes_them() {
        let dir = std::env::temp_dir().join(format!("kuroobi-res-plain-{}", std::process::id()));
        let path = dir.join("resources.conf");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&path, r"dir=\\?\C:\w").unwrap();
        assert_eq!(Resources::load(&path).dir, Some(PathBuf::from(r"C:\w")));
        let r = Resources {
            dir: Some(dir.clone()),
            ..Default::default()
        };
        r.save(&path).unwrap();
        assert!(!std::fs::read_to_string(&path).unwrap().contains(r"\\?\"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(windows)]
    #[test]
    fn one_folder_has_one_control_pipe() {
        let dir = std::env::temp_dir();
        let pipe = control_pipe(&dir.join(".control.sock"));
        let upper = PathBuf::from(dir.to_string_lossy().to_uppercase());
        assert_eq!(control_pipe(&upper.join(".control.sock")), pipe);
        let long = std::fs::canonicalize(&dir).unwrap();
        assert_eq!(control_pipe(&long.join(".control.sock")), pipe);
        assert_ne!(control_pipe(&dir.join("other/.control.sock")), pipe);
    }

    #[test]
    fn missing_file_gives_defaults() {
        let r = Resources::load(Path::new("/does/not/exist.json"));
        assert!(r.dir.is_none() && r.book.is_none());
    }
}
