//! Lays out a weights release: both files under their hashes and the manifest that lists them.

use std::path::Path;
use std::process::ExitCode;
use weights::{File, Manifest, Role, MANIFEST};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir, version, created, out] = args.as_slice() else {
        eprintln!("usage: weights_release <weights dir> <version> <YYYY-MM-DD> <out dir>");
        return ExitCode::FAILURE;
    };
    match release(Path::new(dir), version, created, Path::new(out)) {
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

fn release(dir: &Path, version: &str, created: &str, out: &Path) -> Result<String, String> {
    let version = version.parse().map_err(|_| "the version is a number")?;
    // Nothing this build cannot load is released under its format.
    let config = kuroobi::engine::EngineConfig {
        eval: dir.join(Role::Eval.file_name()),
        endgame: dir.join(Role::Endgame.file_name()),
        ..Default::default()
    };
    eprintln!("loading {} to check it", dir.display());
    kuroobi::engine::EngineAssets::load(&config)?;
    std::fs::create_dir(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let mut files = Vec::new();
    for role in Role::ALL {
        let from = dir.join(role.file_name());
        eprintln!("hashing and copying {}", from.display());
        let at = |e: std::io::Error| format!("{}: {e}", from.display());
        let file = File::describe(role, &from).map_err(at)?;
        let to = out.join(&file.name);
        std::fs::copy(&from, &to).map_err(at)?;
        if !file.matches(&to).map_err(at)? {
            return Err(format!("{}: the copy differs", to.display()));
        }
        files.push(file);
    }
    let m = Manifest::new(version, created.into(), files).map_err(|e| e.to_string())?;
    std::fs::write(out.join(MANIFEST), m.to_json()).map_err(|e| e.to_string())?;
    Ok(m.id)
}
