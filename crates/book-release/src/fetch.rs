//! Finds the newest book of this build's format on GitHub and puts it where the engine looks.

use crate::{id, version_of, Manifest, FILE, MANIFEST};
use kuroobi::book::{Book, FORMAT};
use kuroobi::resources::write_whole;
use std::io::Read;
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
            "https://api.github.com/repos/htz/kuroobi-book/git/matching-refs/tags",
            "https://github.com/htz/kuroobi-book/releases/download",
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
                    let m = Manifest::parse(&text).map_err(|_| Error::Damaged)?;
                    if m.version != v {
                        return Err(Error::Damaged);
                    }
                    return Ok(Some(m));
                }
            }
        }
        Ok(None)
    }

    /// Downloads `m` and puts it in `dir` in place of the book there.
    pub fn install(&self, dir: &Path, m: &Manifest) -> Result<(), Error> {
        if installed(dir).as_ref() == Some(m) {
            return Ok(());
        }
        let r = self
            .agent
            .get(&format!("{}/{}/{}", self.files, m.id, m.name))
            .call()?;
        let mut data = Vec::new();
        // One byte past the promise is enough to tell that the file is another one.
        r.into_reader()
            .take(m.bytes + 1)
            .read_to_end(&mut data)
            .map_err(|_| Error::Offline)?;
        if !m.matches(&data) {
            return Err(Error::Damaged);
        }
        std::fs::create_dir_all(dir)?;
        let part = dir.join(format!("{FILE}.part"));
        std::fs::write(&part, &data)?;
        if Book::load(&part).is_err() {
            std::fs::remove_file(&part)?;
            return Err(Error::Damaged);
        }
        std::fs::rename(&part, dir.join(FILE))?;
        Ok(write_whole(&dir.join(MANIFEST), &m.to_json(), false)?)
    }
}

/// The folder the downloaded book lives in.
pub fn dir() -> Option<PathBuf> {
    kuroobi::resources::book_downloads_dir()
}

/// The release whose book `dir` holds, whole.
pub fn installed(dir: &Path) -> Option<Manifest> {
    let m = Manifest::parse(&std::fs::read_to_string(dir.join(MANIFEST)).ok()?).ok()?;
    let data = std::fs::read(dir.join(FILE)).ok()?;
    m.matches(&data).then_some(m)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{book, Dir};
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    type Files = Arc<Mutex<HashMap<String, Vec<u8>>>>;

    fn serve(files: Files) -> Source {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = format!("http://{}", l.local_addr().unwrap());
        std::thread::spawn(move || {
            for s in l.incoming() {
                let mut s = s.unwrap();
                let mut r = BufReader::new(s.try_clone().unwrap());
                let mut line = String::new();
                r.read_line(&mut line).unwrap();
                let path = line.split(' ').nth(1).unwrap_or("").to_string();
                loop {
                    let mut h = String::new();
                    r.read_line(&mut h).unwrap();
                    if h.trim().is_empty() {
                        break;
                    }
                }
                let (status, body) = match files.lock().unwrap().get(&path) {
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
        Source::new(&format!("{at}/tags"), &format!("{at}/files"))
    }

    /// Puts a release of `version` on the server.
    fn release(files: &Files, dir: &Path, version: u32) -> Manifest {
        let path = book(dir, version);
        let m = Manifest::describe(version, "2026-12-29".into(), &path).unwrap();
        let mut files = files.lock().unwrap();
        files.insert(
            format!("/files/{}/{}", m.id, m.name),
            std::fs::read(&path).unwrap(),
        );
        files.insert(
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
        let src = serve(files.clone());
        tags(&files, &[]);
        assert_eq!(src.latest().unwrap(), None);
        release(&files, &dir.0, 9);
        let ten = release(&files, &dir.0, 10);
        tags(&files, &[10, 11, 9]);
        assert_eq!(src.latest().unwrap(), Some(ten));
    }

    #[test]
    fn a_newer_book_takes_the_place_of_the_one_before_and_leaves_what_is_beside_it() {
        let (dir, files) = (Dir::new("install"), Files::default());
        let src = serve(files.clone());
        let to = dir.0.join("book");
        assert_eq!(installed(&to), None);
        let one = release(&files, &dir.0, 1);
        src.install(&to, &one).unwrap();
        assert_eq!(installed(&to), Some(one));
        std::fs::write(to.join("book_learn.txt"), "learned").unwrap();
        let two = release(&files, &dir.0, 2);
        src.install(&to, &two).unwrap();
        assert_eq!(installed(&to), Some(two.clone()));
        assert!(two.matches(&std::fs::read(to.join(FILE)).unwrap()));
        let learned = std::fs::read_to_string(to.join("book_learn.txt")).unwrap();
        assert_eq!(learned, "learned");

        std::fs::write(to.join(FILE), "broken").unwrap();
        assert_eq!(installed(&to), None);
        src.install(&to, &two).unwrap();
        assert_eq!(installed(&to), Some(two));
    }

    #[test]
    fn a_file_that_is_not_the_promised_one_leaves_the_book_in_place() {
        let (dir, files) = (Dir::new("damaged"), Files::default());
        let src = serve(files.clone());
        let to = dir.0.join("book");
        let one = release(&files, &dir.0, 1);
        src.install(&to, &one).unwrap();
        let two = release(&files, &dir.0, 2);
        let at = format!("/files/{}/{}", two.id, two.name);
        files.lock().unwrap().get_mut(&at).unwrap()[5] ^= 1;
        assert!(matches!(src.install(&to, &two), Err(Error::Damaged)));
        assert_eq!(installed(&to), Some(one));
    }

    #[test]
    fn no_answer_is_told_from_a_refusal() {
        let src = serve(Files::default());
        assert!(matches!(src.latest(), Err(Error::Status(404))));
        let gone = Source::new("http://127.0.0.1:1/tags", "http://127.0.0.1:1/files");
        assert!(matches!(gone.latest(), Err(Error::Offline)));
    }
}
