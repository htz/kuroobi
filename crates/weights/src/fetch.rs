//! Finds the newest release of this build's format on GitHub and installs it.

use crate::{id, version_of, Error as ManifestError, File, Manifest, Role, MANIFEST};
use kuroobi::resources::{write_whole, INSTALLED};
use kuroobi::weights_file::FORMAT;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Debug)]
pub enum Error {
    /// No answer from the server.
    Offline,
    /// The server answered with this status.
    Status(u16),
    /// What came is not what the release promises.
    Damaged,
    Disk(std::io::Error),
    Cancelled,
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Disk(e)
    }
}

impl From<ureq::Error> for Error {
    fn from(e: ureq::Error) -> Self {
        match e {
            ureq::Error::Status(code, _) => Error::Status(code),
            ureq::Error::Transport(_) => Error::Offline,
        }
    }
}

pub struct Source {
    /// Lists the tags that start with what follows it.
    tags: String,
    /// Holds `<tag>/<file>`.
    files: String,
    agent: ureq::Agent,
}

impl Default for Source {
    fn default() -> Self {
        Source::new(
            "https://api.github.com/repos/htz/kuroobi-weights/git/matching-refs/tags",
            "https://github.com/htz/kuroobi-weights/releases/download",
        )
    }
}

impl Source {
    pub fn new(tags: &str, files: &str) -> Source {
        Source {
            tags: tags.into(),
            files: files.into(),
            agent: ureq::AgentBuilder::new()
                .timeout_connect(Duration::from_secs(15))
                .timeout_read(Duration::from_secs(30))
                .user_agent("kuroobi")
                .build(),
        }
    }

    fn text(&self, url: &str) -> Result<String, Error> {
        let r = self.agent.get(url).call()?;
        r.into_string().map_err(|_| Error::Offline)
    }

    /// The newest release this build reads, if there is one.
    pub fn latest(&self) -> Result<Option<Manifest>, Error> {
        #[derive(serde::Deserialize)]
        struct Ref {
            #[serde(rename = "ref")]
            name: String,
        }
        let list = self.text(&format!("{}/v{FORMAT}.", self.tags))?;
        let refs: Vec<Ref> = serde_json::from_str(&list).map_err(|_| Error::Damaged)?;
        let mut versions: Vec<u32> = refs
            .iter()
            .filter_map(|r| version_of(r.name.strip_prefix("refs/tags/")?))
            .collect();
        versions.sort_unstable();
        for &v in versions.iter().rev() {
            match self.text(&format!("{}/{}/{MANIFEST}", self.files, id(FORMAT, v))) {
                // A tag whose release was withdrawn.
                Err(Error::Status(404)) => continue,
                Err(e) => return Err(e),
                Ok(text) => {
                    let m = Manifest::parse(&text).map_err(|_: ManifestError| Error::Damaged)?;
                    if m.version != v {
                        return Err(Error::Damaged);
                    }
                    return Ok(Some(m));
                }
            }
        }
        Ok(None)
    }

    /// Downloads `m` under `root` and makes it the installed one. `progress` is told the bytes held so far and stops
    /// the download by returning false; the next one goes on from there.
    pub fn install(
        &self,
        root: &Path,
        m: &Manifest,
        mut progress: impl FnMut(u64) -> bool,
    ) -> Result<(), Error> {
        let dir = root.join(&m.id);
        if whole(&dir, m) {
            return Ok(select(root, m)?);
        }
        let part = root.join(format!("{}.part", m.id));
        std::fs::create_dir_all(&part)?;
        let mut before = 0;
        for role in Role::ALL {
            let f = m.file(role);
            let url = format!("{}/{}/{}", self.files, m.id, f.name);
            self.file(&url, f, &part.join(role.file_name()), |n| {
                progress(before + n)
            })?;
            before += f.bytes;
        }
        write_whole(&part.join(MANIFEST), &m.to_json(), false)?;
        if dir.exists() {
            std::fs::remove_dir_all(&dir)?;
        }
        std::fs::rename(&part, &dir)?;
        let old = installed_id(root);
        select(root, m)?;
        prune(root, &[Some(m.id.as_str()), old.as_deref()]);
        Ok(())
    }

    fn file(
        &self,
        url: &str,
        want: &File,
        to: &Path,
        mut progress: impl FnMut(u64) -> bool,
    ) -> Result<(), Error> {
        let mut have = std::fs::metadata(to).map_or(0, |m| m.len());
        if have > want.bytes {
            have = 0;
        }
        if have < want.bytes {
            let mut req = self.agent.get(url);
            if have > 0 {
                req = req.set("Range", &format!("bytes={have}-"));
            }
            let r = req.call()?;
            if r.status() != 206 {
                have = 0;
            }
            let mut out = std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(false)
                .open(to)?;
            out.set_len(have)?;
            std::io::Seek::seek(&mut out, std::io::SeekFrom::End(0))?;
            // One byte past the promise is enough to tell that the file is another one.
            let mut body = r.into_reader().take(want.bytes - have + 1);
            let mut buf = vec![0u8; 1 << 16];
            loop {
                if !progress(have) {
                    return Err(Error::Cancelled);
                }
                let n = match body.read(&mut buf) {
                    Ok(n) => n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => return Err(Error::Offline),
                };
                if n == 0 {
                    break;
                }
                out.write_all(&buf[..n])?;
                have += n as u64;
            }
            out.sync_all()?;
            if have < want.bytes {
                return Err(Error::Offline);
            }
        }
        if !want.matches(to)? {
            std::fs::remove_file(to)?;
            return Err(Error::Damaged);
        }
        Ok(())
    }
}

/// The folder downloaded releases live in.
pub fn root() -> Option<PathBuf> {
    kuroobi::resources::downloads_dir()
}

fn installed_id(root: &Path) -> Option<String> {
    let id = std::fs::read_to_string(root.join(INSTALLED)).ok()?;
    version_of(id.trim())?;
    Some(id.trim().to_string())
}

/// Whether `dir` holds `m` as it was published.
fn whole(dir: &Path, m: &Manifest) -> bool {
    let file = |role: Role| m.file(role).matches(&dir.join(role.file_name()));
    Role::ALL
        .into_iter()
        .all(|role| matches!(file(role), Ok(true)))
}

/// Makes a downloaded release the one in use.
fn select(root: &Path, m: &Manifest) -> std::io::Result<()> {
    write_whole(&root.join(INSTALLED), &m.id, false)
}

/// The release that `dir` holds, if it is a downloaded one.
pub fn manifest_in(dir: &Path) -> Option<Manifest> {
    Manifest::parse(&std::fs::read_to_string(dir.join(MANIFEST)).ok()?).ok()
}

/// Removes every downloaded release but `keep`, unfinished ones included.
fn prune(root: &Path, keep: &[Option<&str>]) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for e in entries.flatten() {
        let name = e.file_name();
        let name = name.to_string_lossy();
        let release = name.strip_suffix(".part").unwrap_or(&name);
        let ours = release.strip_prefix('v').is_some_and(|v| {
            v.split('.')
                .all(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        });
        if ours && !keep.contains(&Some(&*name)) {
            let _ = std::fs::remove_dir_all(e.path());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    type Files = Arc<Mutex<HashMap<String, Vec<u8>>>>;

    /// A server of `files` that honours `Range`, and the ranges it was asked for.
    fn serve(files: Files) -> (Source, Arc<Mutex<Vec<String>>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = format!("http://{}", l.local_addr().unwrap());
        let ranges = Arc::new(Mutex::new(Vec::new()));
        let log = ranges.clone();
        std::thread::spawn(move || {
            for s in l.incoming() {
                let mut s = s.unwrap();
                let mut r = BufReader::new(s.try_clone().unwrap());
                let mut line = String::new();
                r.read_line(&mut line).unwrap();
                let path = line.split(' ').nth(1).unwrap_or("").to_string();
                let mut from = 0;
                loop {
                    let mut h = String::new();
                    r.read_line(&mut h).unwrap();
                    if let Some(v) = h.strip_prefix("Range: bytes=") {
                        log.lock().unwrap().push(v.trim().to_string());
                        from = v.trim().trim_end_matches('-').parse().unwrap();
                    }
                    if h.trim().is_empty() {
                        break;
                    }
                }
                let (status, body) = match files.lock().unwrap().get(&path) {
                    Some(b) if from > 0 => ("206 Partial Content", b[from..].to_vec()),
                    Some(b) => ("200 OK", b.clone()),
                    None => ("404 Not Found", Vec::new()),
                };
                let head = format!(
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = s.write_all(head.as_bytes());
                let _ = s.write_all(&body);
            }
        });
        (
            Source::new(&format!("{at}/tags"), &format!("{at}/files")),
            ranges,
        )
    }

    struct Dir(PathBuf);
    impl Dir {
        fn new(name: &str) -> Dir {
            let d =
                std::env::temp_dir().join(format!("kuroobi-fetch-{name}-{}", std::process::id()));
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

    /// Puts a release of `version` on the server.
    fn release(files: &Files, dir: &Path, version: u32) -> Manifest {
        let mut fs = Vec::new();
        for role in Role::ALL {
            let body = format!("{role:?} {version} ").repeat(30_000).into_bytes();
            let p = dir.join("src");
            std::fs::write(&p, &body).unwrap();
            let f = File::describe(role, &p).unwrap();
            let tag = id(FORMAT, version);
            files
                .lock()
                .unwrap()
                .insert(format!("/files/{tag}/{}", f.name), body);
            fs.push(f);
        }
        let m = Manifest::new(version, "2026-12-20".into(), fs).unwrap();
        files.lock().unwrap().insert(
            format!("/files/{}/{MANIFEST}", m.id),
            m.to_json().into_bytes(),
        );
        m
    }

    fn tags(files: &Files, versions: &[u32]) {
        let refs: Vec<String> = versions
            .iter()
            .map(|&v| format!(r#"{{"ref":"refs/tags/{}"}}"#, id(FORMAT, v)))
            .collect();
        files.lock().unwrap().insert(
            format!("/tags/v{FORMAT}."),
            format!("[{}]", refs.join(",")).into_bytes(),
        );
    }

    #[test]
    fn the_latest_is_the_highest_number_that_still_has_its_release() {
        let (dir, files) = (Dir::new("latest"), Files::default());
        let (src, _) = serve(files.clone());
        tags(&files, &[]);
        assert_eq!(src.latest().unwrap(), None);
        release(&files, &dir.0, 9);
        let ten = release(&files, &dir.0, 10);
        tags(&files, &[10, 11, 9]);
        assert_eq!(src.latest().unwrap(), Some(ten));
    }

    #[test]
    fn a_stopped_download_goes_on_where_it_stopped() {
        let (dir, files) = (Dir::new("resume"), Files::default());
        let (src, ranges) = serve(files.clone());
        let m = release(&files, &dir.0, 1);
        let root = dir.0.join("weights");
        let stopped = src.install(&root, &m, |n| n < 100_000);
        assert!(matches!(stopped, Err(Error::Cancelled)), "{stopped:?}");
        assert_eq!(installed_id(&root), None);
        let mut last = 0;
        src.install(&root, &m, |n| {
            last = n;
            true
        })
        .unwrap();
        assert_eq!(ranges.lock().unwrap().len(), 1);
        assert_eq!(last, m.bytes());
        assert_eq!(installed_id(&root).as_deref(), Some(m.id.as_str()));
        assert_eq!(manifest_in(&root.join(&m.id)), Some(m.clone()));

        let again = src.install(&root, &m, |_| panic!("it is already here"));
        again.unwrap();
        let eval = root.join(&m.id).join(Role::Eval.file_name());
        std::fs::write(&eval, "broken").unwrap();
        src.install(&root, &m, |_| true).unwrap();
        assert!(m.file(Role::Eval).matches(&eval).unwrap());
    }

    #[test]
    fn a_file_that_is_not_the_promised_one_is_not_installed() {
        let (dir, files) = (Dir::new("damaged"), Files::default());
        let (src, _) = serve(files.clone());
        let m = release(&files, &dir.0, 1);
        let at = format!("/files/{}/{}", m.id, m.file(Role::Endgame).name);
        files.lock().unwrap().get_mut(&at).unwrap()[5] ^= 1;
        let root = dir.0.join("weights");
        assert!(matches!(
            src.install(&root, &m, |_| true),
            Err(Error::Damaged)
        ));
        assert_eq!(installed_id(&root), None);
        files.lock().unwrap().get_mut(&at).unwrap()[5] ^= 1;
        src.install(&root, &m, |_| true).unwrap();
    }

    #[test]
    fn only_the_release_before_is_kept() {
        let (dir, files) = (Dir::new("prune"), Files::default());
        let (src, _) = serve(files.clone());
        let root = dir.0.join("weights");
        for v in 1..=3 {
            let m = release(&files, &dir.0, v);
            src.install(&root, &m, |_| true).unwrap();
        }
        let has = |v| root.join(id(FORMAT, v)).exists();
        assert_eq!([has(1), has(2), has(3)], [false, true, true]);
    }

    #[test]
    fn no_answer_is_told_from_a_refusal() {
        let (src, _) = serve(Files::default());
        assert!(matches!(src.latest(), Err(Error::Status(404))));
        let gone = Source::new("http://127.0.0.1:1/tags", "http://127.0.0.1:1/files");
        assert!(matches!(gone.latest(), Err(Error::Offline)));
    }
}
