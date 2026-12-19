fn main() {
    tauri_build::build();
    control_commands();
}

/// The commands the GUI's own screens call, read from the `generate_handler!` list in `src/main.rs`,
/// so the control socket offers exactly the same set.
fn control_commands() {
    println!("cargo:rerun-if-changed=src/main.rs");
    let src = std::fs::read_to_string("src/main.rs").expect("src/main.rs");
    let list = src
        .split_once("generate_handler![")
        .and_then(|(_, rest)| rest.split_once(']'))
        .map(|(l, _)| l)
        .expect("generate_handler! list");
    let mut out = String::from("pub const COMMANDS: &[&str] = &[\n");
    // A password or a bot's token never passes through the socket an AI drives.
    const SCREEN_ONLY: [&str; 3] = ["ggs_change_password", "fs_add", "fs_change_token"];
    for path in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        // `fs::fs_connect` is called as `fs_connect`.
        let name = path.rsplit_once("::").map_or(path, |(_, name)| name);
        if !SCREEN_ONLY.contains(&name) {
            out.push_str(&format!("    {name:?},\n"));
        }
    }
    out.push_str("];\n");
    let dest = std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join("control_commands.rs");
    std::fs::write(dest, out).unwrap();
}
