//! Lays out a book release: the book under its hash and the manifest that describes it.

use book_release::{Manifest, MANIFEST};
use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [book, version, created, out] = args.as_slice() else {
        eprintln!("usage: book_release <book.zst> <version> <YYYY-MM-DD> <out dir>");
        return ExitCode::FAILURE;
    };
    match release(Path::new(book), version, created, Path::new(out)) {
        Ok(id) => {
            println!("{id}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn release(book: &Path, version: &str, created: &str, out: &Path) -> Result<String, String> {
    let version = version.parse().map_err(|_| "the version is a number")?;
    eprintln!("loading {} to check it", book.display());
    let m = Manifest::describe(version, created.into(), book)?;
    std::fs::create_dir(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let to = out.join(&m.name);
    std::fs::copy(book, &to).map_err(|e| format!("{}: {e}", to.display()))?;
    let copied = std::fs::read(&to).map_err(|e| format!("{}: {e}", to.display()))?;
    if !m.matches(&copied) {
        return Err(format!("{}: the copy differs", to.display()));
    }
    std::fs::write(out.join(MANIFEST), m.to_json()).map_err(|e| e.to_string())?;
    Ok(m.id)
}
