fn main() {
    if std::env::var_os("CARGO_FEATURE_DEVELOPER").is_some() {
        commands();
    } else {
        // The app handed out is built from the frontend without the developers' screens.
        const CONFIG: &str = r#"{"build":{"frontendDist":"ui-release"}}"#;
        std::env::set_var("TAURI_CONFIG", CONFIG);
        println!("cargo:rustc-env=TAURI_CONFIG={CONFIG}");
    }
    tauri_build::build();
}

/// The command names in a source's `generate_handler!` list.
fn listed(source: &str) -> Vec<String> {
    println!("cargo:rerun-if-changed={source}");
    let src = std::fs::read_to_string(source).expect(source);
    let list = src
        .split_once("generate_handler![")
        .and_then(|(_, rest)| rest.split_once(']'))
        .map(|(l, _)| l)
        .expect("generate_handler! list");
    list.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        // `fs::fs_connect` is called as `fs_connect`.
        .map(|path| path.rsplit_once("::").map_or(path, |(_, name)| name).into())
        .collect()
}

/// `DEVELOPER_COMMANDS`, what `src/developer.rs` adds to the app's own, and `COMMANDS`, those of
/// both that the control socket offers: the same set the GUI's own screens call.
fn commands() {
    // A password or a bot's token never passes through the socket an AI drives.
    const SCREEN_ONLY: [&str; 3] = ["ggs_change_password", "fs_add", "fs_change_token"];
    let developer = listed("src/developer.rs");
    let mut offered = listed("src/main.rs");
    offered.extend(developer.iter().cloned());
    offered.retain(|name| !SCREEN_ONLY.contains(&name.as_str()));
    let dest = std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join("commands.rs");
    let out = format!(
        "pub const DEVELOPER_COMMANDS: &[&str] = &{developer:?};\npub const COMMANDS: &[&str] = &{offered:?};\n"
    );
    std::fs::write(dest, out).unwrap();
}
