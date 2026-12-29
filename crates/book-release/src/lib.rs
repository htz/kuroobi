//! A book release: `book.zst` under its hash, described by its `manifest.json`. Its format and versions are the
//! book's own, apart from the weights'.

use kuroobi::book::{Book, FORMAT};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::path::Path;

pub mod fetch;

pub const MANIFEST: &str = "manifest.json";
/// The name the engine looks for.
pub const FILE: &str = "book.zst";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    pub format: u32,
    /// Counts up from 1 within a format.
    pub version: u32,
    pub id: String,
    pub created: String,
    pub name: String,
    pub sha256: String,
    pub bytes: u64,
    pub positions: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// Made for builds that read another format.
    Format(u32),
    Invalid(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Error::Format(n) => write!(f, "book format {n}; this build reads {FORMAT}"),
            Error::Invalid(what) => write!(f, "bad manifest: {what}"),
        }
    }
}

impl std::error::Error for Error {}

/// The release's id, which is also its tag.
pub fn id(format: u32, version: u32) -> String {
    format!("v{format}.{version}")
}

/// The version a tag names, if it is one of this build's format.
pub fn version_of(tag: &str) -> Option<u32> {
    let digits = tag.strip_prefix(&format!("v{FORMAT}."))?;
    let version = digits.parse().ok()?;
    (version > 0 && id(FORMAT, version) == tag).then_some(version)
}

/// The name a book is released under.
pub fn released_name(sha256: &str) -> String {
    format!("book-{}.zst", &sha256[..12])
}

impl Manifest {
    /// Describes the book at `path`, which this build must be able to load.
    pub fn describe(version: u32, created: String, path: &Path) -> Result<Manifest, String> {
        let at = |e: std::io::Error| format!("{}: {e}", path.display());
        let positions = Book::load(path).map_err(at)?.len() as u64;
        let data = std::fs::read(path).map_err(at)?;
        let sha256 = sha256(&data);
        let m = Manifest {
            format: FORMAT,
            version,
            id: id(FORMAT, version),
            created,
            name: released_name(&sha256),
            sha256,
            bytes: data.len() as u64,
            positions,
        };
        m.check().map_err(|e| e.to_string())?;
        Ok(m)
    }

    /// Reads one that this build can use.
    pub fn parse(text: &str) -> Result<Manifest, Error> {
        #[derive(Deserialize)]
        struct Head {
            format: u32,
        }
        let bad = |e: serde_json::Error| Error::Invalid(e.to_string());
        // The format first: another one's manifest need not have the same fields.
        let head: Head = serde_json::from_str(text).map_err(bad)?;
        if head.format != FORMAT {
            return Err(Error::Format(head.format));
        }
        let m: Manifest = serde_json::from_str(text).map_err(bad)?;
        m.check()?;
        Ok(m)
    }

    fn check(&self) -> Result<(), Error> {
        let bad = |what: String| Err(Error::Invalid(what));
        if self.version == 0 || self.id != id(self.format, self.version) {
            return bad(format!("id {:?} is not version {}", self.id, self.version));
        }
        let hex = |b: u8| b.is_ascii_digit() || (b'a'..=b'f').contains(&b);
        if self.sha256.len() != 64 || !self.sha256.bytes().all(hex) {
            return bad("no sha256".into());
        }
        // The name goes into a URL, so it is never taken as written.
        if self.name != released_name(&self.sha256) {
            return bad(format!("name {:?}", self.name));
        }
        Ok(())
    }

    /// The version as people read it: the format, then the release within it.
    pub fn full_version(&self) -> String {
        format!("{}.{}", self.format, self.version)
    }

    /// Whether `data` is exactly the released file.
    pub fn matches(&self, data: &[u8]) -> bool {
        data.len() as u64 == self.bytes && sha256(data) == self.sha256
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("plain fields") + "\n"
    }
}

fn sha256(data: &[u8]) -> String {
    Sha256::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use kuroobi::board::Board;
    use kuroobi::book::Entry;
    use std::path::PathBuf;

    pub struct Dir(pub PathBuf);
    impl Dir {
        pub fn new(name: &str) -> Dir {
            let d =
                std::env::temp_dir().join(format!("kuroobi-book-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&d);
            std::fs::create_dir_all(&d).unwrap();
            Dir(d)
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A book of one position whose entry tells `version` apart, saved in `dir`.
    pub fn book(dir: &Path, version: u32) -> PathBuf {
        let mut b = Book::new();
        let entry = Entry {
            games: version,
            ..Default::default()
        };
        b.insert_raw(Book::key(&Board::new()).0, entry);
        let path = dir.join(FILE);
        b.save(&path).unwrap();
        path
    }

    #[test]
    fn a_manifest_reads_back_as_written() {
        let dir = Dir::new("manifest");
        let m = Manifest::describe(3, "2026-12-29".into(), &book(&dir.0, 3)).unwrap();
        assert_eq!(Manifest::parse(&m.to_json()).unwrap(), m);
        assert_eq!(m.id, format!("v{FORMAT}.3"));
        assert_eq!(m.name, format!("book-{}.zst", &m.sha256[..12]));
        assert_eq!(m.positions, 1);
        let data = std::fs::read(dir.0.join(FILE)).unwrap();
        assert!(m.matches(&data));
        assert!(!m.matches(&data[1..]));
    }

    #[test]
    fn a_file_this_build_cannot_load_is_not_described() {
        let dir = Dir::new("unreadable");
        let path = dir.0.join(FILE);
        std::fs::write(&path, format!("KUROOBI_BOOK_{}\n", FORMAT + 1)).unwrap();
        assert!(Manifest::describe(1, "2026-12-29".into(), &path).is_err());
    }

    #[test]
    fn another_format_is_told_from_a_broken_manifest() {
        let other = format!(r#"{{"format": {}, "parts": []}}"#, FORMAT + 1);
        assert_eq!(Manifest::parse(&other), Err(Error::Format(FORMAT + 1)));
        assert!(matches!(Manifest::parse("{"), Err(Error::Invalid(_))));
    }

    #[test]
    fn a_manifest_that_names_another_file_is_refused() {
        let dir = Dir::new("refused");
        let made = Manifest::describe(3, "2026-12-29".into(), &book(&dir.0, 3)).unwrap();
        let refused = |change: fn(&mut Manifest)| {
            let mut m = made.clone();
            change(&mut m);
            matches!(Manifest::parse(&m.to_json()), Err(Error::Invalid(_)))
        };
        assert!(refused(|m| m.name = "../book.zst".into()));
        assert!(refused(|m| m.sha256 = "é".repeat(32)));
        assert!(refused(|m| m.version = 4));
    }

    #[test]
    fn only_tags_of_this_format_name_a_version() {
        assert_eq!(version_of(&id(FORMAT, 12)), Some(12));
        for tag in [
            id(FORMAT + 1, 1),
            id(FORMAT, 0),
            format!("{}x", id(FORMAT, 1)),
            format!("v{FORMAT}.01"),
            "v1".into(),
        ] {
            assert_eq!(version_of(&tag), None, "{tag}");
        }
    }
}
