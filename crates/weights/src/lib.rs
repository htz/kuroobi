//! A weights release: `eval.zst` and `endgame.zst` under their hashes, listed in its `manifest.json`.

use kuroobi::weights_file::FORMAT;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::Path;

pub mod fetch;

pub const MANIFEST: &str = "manifest.json";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    Eval,
    Endgame,
}

impl Role {
    pub const ALL: [Role; 2] = [Role::Eval, Role::Endgame];

    fn stem(self) -> &'static str {
        match self {
            Role::Eval => "eval",
            Role::Endgame => "endgame",
        }
    }

    /// The name the engine looks for.
    pub fn file_name(self) -> String {
        format!("{}.zst", self.stem())
    }

    /// The name it is released under.
    pub fn released_name(self, sha256: &str) -> String {
        format!("{}-{}.zst", self.stem(), &sha256[..12])
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct File {
    pub role: Role,
    pub name: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    pub format: u32,
    /// Counts up from 1 within a format.
    pub version: u32,
    pub id: String,
    pub created: String,
    pub files: Vec<File>,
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
            Error::Format(n) => write!(f, "weights format {n}; this build reads {FORMAT}"),
            Error::Invalid(what) => write!(f, "bad manifest: {what}"),
        }
    }
}

impl std::error::Error for Error {}

/// The release's id, which is also its tag.
pub fn id(format: u32, version: u32) -> String {
    format!("weights-v{format}.{version}")
}

/// The version a tag names, if it is one of this build's format.
pub fn version_of(tag: &str) -> Option<u32> {
    let digits = tag.strip_prefix(&format!("weights-v{FORMAT}."))?;
    let version = digits.parse().ok()?;
    (version > 0 && id(FORMAT, version) == tag).then_some(version)
}

impl Manifest {
    pub fn new(version: u32, created: String, files: Vec<File>) -> Result<Manifest, Error> {
        let m = Manifest {
            format: FORMAT,
            version,
            id: id(FORMAT, version),
            created,
            files,
        };
        m.check()?;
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
        if self.files.len() != Role::ALL.len() {
            return bad(format!("{} files", self.files.len()));
        }
        for role in Role::ALL {
            let Some(f) = self.files.iter().find(|f| f.role == role) else {
                return bad(format!("no {}", role.stem()));
            };
            let hex = |b: u8| b.is_ascii_digit() || (b'a'..=b'f').contains(&b);
            if f.sha256.len() != 64 || !f.sha256.bytes().all(hex) {
                return bad(format!("{} has no sha256", role.stem()));
            }
            // The name goes into a URL and a path, so it is never taken as written.
            if f.name != role.released_name(&f.sha256) {
                return bad(format!("name {:?}", f.name));
            }
        }
        Ok(())
    }

    pub fn file(&self, role: Role) -> &File {
        let f = self.files.iter().find(|f| f.role == role);
        f.expect("a checked manifest has every role")
    }

    /// The version as people read it: the format, then the release within it.
    pub fn full_version(&self) -> String {
        format!("{}.{}", self.format, self.version)
    }

    /// Both files' size.
    pub fn bytes(&self) -> u64 {
        self.files.iter().map(|f| f.bytes).sum()
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("plain fields") + "\n"
    }
}

impl File {
    /// Describes the file at `path`.
    pub fn describe(role: Role, path: &Path) -> std::io::Result<File> {
        let (sha256, bytes) = digest(&mut std::fs::File::open(path)?)?;
        Ok(File {
            role,
            name: role.released_name(&sha256),
            sha256,
            bytes,
        })
    }

    /// Whether `path` holds exactly this file.
    pub fn matches(&self, path: &Path) -> std::io::Result<bool> {
        if std::fs::metadata(path)?.len() != self.bytes {
            return Ok(false);
        }
        Ok(digest(&mut std::fs::File::open(path)?)?.0 == self.sha256)
    }
}

/// The SHA-256 of what `r` holds, in hex, and its length.
fn digest(r: &mut impl Read) -> std::io::Result<(String, u64)> {
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut total = 0u64;
    loop {
        match r.read(&mut buf)? {
            0 => break,
            n => {
                h.write_all(&buf[..n])?;
                total += n as u64;
            }
        }
    }
    let hex = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    Ok((hex, total))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(role: Role, digit: char) -> File {
        let sha256: String = std::iter::repeat_n(digit, 64).collect();
        File {
            role,
            name: role.released_name(&sha256),
            sha256,
            bytes: 3,
        }
    }

    fn manifest() -> Manifest {
        let files = vec![file(Role::Eval, 'a'), file(Role::Endgame, 'b')];
        Manifest::new(3, "2026-12-20".into(), files).unwrap()
    }

    #[test]
    fn a_manifest_reads_back_as_written() {
        let m = manifest();
        assert_eq!(Manifest::parse(&m.to_json()).unwrap(), m);
        assert_eq!(m.id, format!("weights-v{FORMAT}.3"));
        assert_eq!(m.file(Role::Endgame).name, "endgame-bbbbbbbbbbbb.zst");
    }

    #[test]
    fn another_format_is_told_from_a_broken_manifest() {
        let other = format!(r#"{{"format": {}, "parts": []}}"#, FORMAT + 1);
        assert_eq!(Manifest::parse(&other), Err(Error::Format(FORMAT + 1)));
        assert!(matches!(Manifest::parse("{"), Err(Error::Invalid(_))));
    }

    #[test]
    fn a_manifest_that_names_the_wrong_files_is_refused() {
        let refused = |change: fn(&mut Manifest)| {
            let mut m = manifest();
            change(&mut m);
            matches!(Manifest::parse(&m.to_json()), Err(Error::Invalid(_)))
        };
        assert!(refused(|m| m.files[0].name = "../eval.zst".into()));
        assert!(refused(|m| m.files[0].sha256 = "é".repeat(32)));
        assert!(refused(|m| m.files[1] = m.files[0].clone()));
        assert!(refused(|m| m.files.truncate(1)));
        assert!(refused(|m| m.version = 4));
    }

    #[test]
    fn only_tags_of_this_format_name_a_version() {
        assert_eq!(version_of(&id(FORMAT, 12)), Some(12));
        for tag in [
            id(FORMAT + 1, 1),
            id(FORMAT, 0),
            format!("{}x", id(FORMAT, 1)),
            format!("weights-v{FORMAT}.01"),
            format!("weights-v{FORMAT}1.1"),
            "v1".into(),
        ] {
            assert_eq!(version_of(&tag), None, "{tag}");
        }
    }

    #[test]
    fn a_changed_or_cut_file_does_not_match() {
        let path = std::env::temp_dir().join(format!("kuroobi-weights-{}", std::process::id()));
        std::fs::write(&path, "abc").unwrap();
        let f = File::describe(Role::Eval, &path).unwrap();
        assert_eq!(
            f.sha256,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!((f.name.as_str(), f.bytes), ("eval-ba7816bf8f01.zst", 3));
        assert!(f.matches(&path).unwrap());
        for other in ["abd", "ab"] {
            std::fs::write(&path, other).unwrap();
            assert!(!f.matches(&path).unwrap());
        }
        std::fs::remove_file(&path).unwrap();
    }
}
