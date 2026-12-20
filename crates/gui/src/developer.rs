//! What only KUROOBI's developers use, left out of the app handed out: GGS, FlipSight, the control
//! socket and the environment variables that set the app up for a look at a screen.

use std::path::PathBuf;
use std::sync::Arc;

use ::ggs::client;
use play::env::{append_line, resources, resources_path};
use tauri::ipc::Invoke;
use tauri::{Manager, Wry};

use crate::{control, fs, ggs, App};

include!(concat!(env!("OUT_DIR"), "/commands.rs"));

type Handler = Box<dyn Fn(Invoke<Wry>) -> bool + Send + Sync>;

/// `app`'s commands and the ones here.
pub fn with_commands(app: Handler) -> Handler {
    let own: Handler = Box::new(tauri::generate_handler![
        fs::fs_snapshot,
        fs::fs_add,
        fs::fs_connect,
        fs::fs_disconnect,
        fs::fs_remove,
        fs::fs_set,
        fs::fs_challenge,
        fs::fs_change_token,
        fs::fs_clear_pending,
        fs::fs_refresh,
        fs::fs_sync,
        fs::fs_read_bots,
        fs::fs_results,
        fs::fs_results_view,
        fs::fs_result,
        fs::fs_tally,
        autoplay,
        theme_override,
        lang_override,
        js_log,
        ggs::ggs_connect,
        ggs::ggs_accounts,
        ggs::ggs_connect_saved,
        ggs::ggs_set_info,
        ggs::ggs_set_list,
        ggs::ggs_notices_seen,
        ggs::ggs_change_password,
        ggs::ggs_forget_account,
        ggs::ggs_servers,
        ggs::ggs_save_server,
        ggs::ggs_forget_server,
        ggs::ggs_auto_account,
        ggs::ggs_set_auto_account,
        ggs::ggs_switch_account,
        ggs::ggs_disconnect,
        ggs::ggs_raw,
        ggs::ggs_ask,
        ggs::ggs_accept,
        ggs::ggs_decline,
        ggs::ggs_finger,
        ggs::ggs_who,
        ggs::ggs_top,
        ggs::ggs_rank,
        ggs::ggs_watch,
        ggs::ggs_close_match,
        ggs::ggs_look,
        ggs::ggs_ack,
        ggs::ggs_chat,
        ggs::ggs_match_cmd,
        ggs::ggs_set_formula,
        ggs::ggs_list_stored,
        ggs::ggs_list_matches,
        ggs::ggs_resume_stored,
        ggs::ggs_history,
        ggs::ggs_chat_seen,
        ggs::ggs_set_auto_play,
        ggs::ggs_set_open,
        ggs::ggs_set_open_requests,
        ggs::ggs_set_watch_analysis,
        ggs::ggs_set_td_join,
        ggs::ggs_set_ponder,
        ggs::ggs_set_log_channel,
        ggs::ggs_set_use_book,
        ggs::ggs_set_book_tolerance,
        ggs::ggs_set_learn,
        ggs::ggs_set_standby,
        ggs::ggs_snapshot,
        ggs::ggs_results,
        ggs::ggs_unfit,
        ggs::ggs_autoview,
        env_overrides,
        ggs::ggs_save_kifu,
        ggs::ggs_save_log,
        control_info,
        set_control,
        control_reply,
    ]);
    Box::new(move |invoke| {
        if DEVELOPER_COMMANDS.contains(&invoke.message.command()) {
            own(invoke)
        } else {
            app(invoke)
        }
    })
}

pub fn notify(app: &tauri::AppHandle, title: &str, body: &str) {
    use tauri_plugin_notification::NotificationExt;
    let _ = app.notification().builder().title(title).body(body).show();
}

/// Weights found by searching from the launch directory are pinned, so a launch from elsewhere finds them too.
fn remember_found_weights() {
    let mut r = resources();
    let unset = r.downloaded_dir().is_none()
        && r.dir.is_none()
        && r.endgame.is_none()
        && r.eval.is_none()
        && r.book.is_none();
    if unset && std::env::var_os("KUROOBI_WEIGHTS_DIR").is_none() {
        r.dir = Some(r.dir());
        let _ = r.save(&resources_path());
    }
}

/// Starts GGS, FlipSight and the control socket; what it returns runs once the engine has loaded.
/// `None`: only the demo's screens are wanted, so nothing else starts.
pub fn start(app: &tauri::AppHandle) -> Option<impl FnOnce() + Send + 'static> {
    let st = app.state::<App>();
    if std::env::var("KUROOBI_GGS_DEMO").is_ok() {
        return None;
    }
    let handle = client::spawn(
        Arc::new(ggs::GuiHost {
            app: app.clone(),
            activity: st.activity.clone(),
        }),
        st.stop.clone(),
    );
    let fs_handle = flipsight::manager::spawn(Arc::new(fs::FsHost { app: app.clone() }));
    let fs_tx = fs_handle.tx.clone();
    *st.fs.lock().unwrap() = Some(fs_handle);
    // Only one of GGS and FlipSight connects at launch: the one used last.
    let fs_first = flipsight::manager::connects_at_launch();
    let force = std::env::var("KUROOBI_GGS_AUTOCONNECT").is_ok();
    let demo =
        std::env::var("KUROOBI_AUTOPLAY").is_ok() || std::env::var("KUROOBI_GGS_AUTOVIEW").is_ok();
    let login = if (force || (!demo && !fs_first)) && !client::session_locked_by_other() {
        client::auto_account()
    } else {
        None
    };
    let tx = handle.tx.clone();
    if force {
        if let Ok(id) = std::env::var("KUROOBI_GGS_AUTOLOOK") {
            let tx = handle.tx.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs(12));
                let _ = tx.send(client::Cmd::Look(id));
            });
        }
        if let Ok(ids) = std::env::var("KUROOBI_GGS_AUTOWATCH") {
            let tx = handle.tx.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs(12));
                if ids.trim() == "auto" {
                    let _ = tx.send(client::Cmd::ListMatches);
                } else {
                    for id in ids.split(',').filter(|s| !s.trim().is_empty()) {
                        let _ = tx.send(client::Cmd::Watch(id.trim().to_string()));
                    }
                }
            });
        }
    }
    *st.ggs.lock().unwrap() = Some(handle);
    control::init(app.clone(), std::env::args().any(|a| a == "--no-control"));
    // Auto-accept would take games it cannot play, so no weights means no auto login.
    Some(move || {
        remember_found_weights();
        if let Some((server, login, pw)) = login {
            let _ = tx.send(client::Cmd::Connect { login, pw, server });
        } else if fs_first && !demo {
            let _ = fs_tx.send(flipsight::manager::Cmd::ConnectSaved);
        }
    })
}

#[tauri::command(async)]
fn autoplay() -> String {
    std::env::var("KUROOBI_AUTOPLAY").unwrap_or_default()
}

#[tauri::command(async)]
fn theme_override() -> String {
    std::env::var("KUROOBI_THEME").unwrap_or_default()
}

#[tauri::command(async)]
fn lang_override() -> String {
    std::env::var("KUROOBI_LANG").unwrap_or_default()
}

fn js_log_path() -> PathBuf {
    if cfg!(windows) {
        std::env::temp_dir().join("kuroobi_js.log")
    } else {
        PathBuf::from("/tmp/kuroobi_js.log")
    }
}

#[tauri::command(async)]
fn js_log(msg: String) {
    append_line(&js_log_path(), &format!("[JS] {msg}"));
}

#[tauri::command(async)]
fn control_info() -> serde_json::Value {
    control::info()
}

#[tauri::command(async)]
fn set_control(on: bool) -> Result<(), String> {
    control::set_enabled(on)
}

#[tauri::command(async)]
fn control_reply(id: u64, ok: bool, value: serde_json::Value) {
    control::reply(id, ok, value);
}

#[tauri::command(async)]
fn env_overrides() -> Vec<(String, String)> {
    const NAMES: &[&str] = &[
        "KUROOBI_NO_RATED",
        "KUROOBI_GGS_DEMO",
        "KUROOBI_GGS_AUTOCONNECT",
        "KUROOBI_GGS_AUTOVIEW",
        "KUROOBI_GGS_AUTOWATCH",
        "KUROOBI_GGS_AUTOLOOK",
        "KUROOBI_AUTOPLAY",
        "KUROOBI_THEME",
        "KUROOBI_LANG",
        "KUROOBI_GGS_WIRE",
        "KUROOBI_LEARN_LOG",
        "KUROOBI_SESSION_LOCK",
        "KUROOBI_WEIGHTS_DIR",
    ];
    NAMES
        .iter()
        .filter_map(|n| {
            std::env::var(n)
                .ok()
                .map(|v| ((*n).to_string(), if v.is_empty() { "1".into() } else { v }))
        })
        .collect()
}
