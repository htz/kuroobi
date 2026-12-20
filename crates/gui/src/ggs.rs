//! GGS behind the screens: the commands they send and the client's view of the app.

use std::sync::{Arc, Mutex};

use ::ggs::client;
use serde::Serialize;
use tauri::{Emitter, State};

use crate::{fs, save_text, Activity, App};

/// The GGS client's view of the app: state goes to the screen, notices to the OS.
pub struct GuiHost {
    pub app: tauri::AppHandle,
    pub activity: Arc<Mutex<Activity>>,
}

impl ::ggs::Host for GuiHost {
    fn publish(&self, snapshot: &client::Snapshot) {
        let _ = self.app.emit("ggs", snapshot);
    }
    fn notify(&self, title: &str, body: &str) {
        crate::developer::notify(&self.app, title, body);
    }
    fn local_search_running(&self) -> bool {
        self.activity.lock().unwrap().local.is_some()
    }
}

pub fn snapshot(app: &State<App>) -> Option<Arc<Mutex<client::Snapshot>>> {
    app.ggs.lock().unwrap().as_ref().map(|h| h.snapshot.clone())
}

pub fn own_match_running(s: &client::Snapshot) -> bool {
    s.matches.iter().any(|m| !m.my_color.is_empty() && !m.over)
}

pub fn match_in(snap: &Option<Arc<Mutex<client::Snapshot>>>) -> bool {
    snap.as_ref()
        .is_some_and(|s| own_match_running(&s.lock().unwrap()))
}

pub fn sender(app: &State<App>) -> Result<std::sync::mpsc::Sender<client::Cmd>, String> {
    app.ggs
        .lock()
        .unwrap()
        .as_ref()
        .map(|h| h.tx.clone())
        .ok_or_else(|| "err.ggs_session_not_started".into())
}

pub fn send(app: &State<App>, cmd: client::Cmd) -> Result<(), String> {
    sender(app)?.send(cmd).map_err(|e| e.to_string())
}

#[tauri::command(async)]
pub fn ggs_connect(
    app: State<App>,
    login: String,
    pw: String,
    server: Option<String>,
) -> Result<(), String> {
    if login.trim().is_empty() || pw.is_empty() {
        return Err("err.login_and_password_required".into());
    }
    let tx = sender(&app)?;
    let cmd = client::Cmd::Connect {
        login: login.trim().to_string(),
        pw,
        server: server.unwrap_or_default(),
    };
    fs::release_then(&app, move || {
        let _ = tx.send(cmd);
    })
}

#[tauri::command(async)]
pub fn ggs_accounts() -> Vec<client::SavedAccount> {
    client::saved_accounts()
}

#[tauri::command(async)]
pub fn ggs_connect_saved(app: State<App>, server: String, login: String) -> Result<(), String> {
    let pw = client::account_password(&server, &login)
        .ok_or_else(|| "err.saved_password_missing".to_string())?;
    let tx = sender(&app)?;
    fs::release_then(&app, move || {
        let _ = tx.send(client::Cmd::Connect { login, pw, server });
    })
}

#[tauri::command(async)]
pub fn ggs_set_info(app: State<App>, text: String) -> Result<(), String> {
    if text.contains(['\n', '\r']) || text.len() > 1024 {
        return Err("err.info_invalid".into());
    }
    send(&app, client::Cmd::SetInfo(text.trim().to_string()))
}

#[tauri::command(async)]
pub fn ggs_set_list(app: State<App>, list: String, name: String, on: bool) -> Result<(), String> {
    if !["notify", "track", "ignore"].contains(&list.as_str()) {
        return Err(format!("err.bad_list|list={list}"));
    }
    if name.is_empty() || name.chars().any(char::is_whitespace) {
        return Err("err.bad_name".into());
    }
    send(&app, client::Cmd::SetList { list, name, on })
}

#[tauri::command(async)]
pub fn ggs_notices_seen(app: State<App>, seq: u64) -> Result<(), String> {
    send(&app, client::Cmd::NoticesSeen(seq))
}

#[tauri::command(async)]
pub fn ggs_change_password(
    app: State<App>,
    old: String,
    new: String,
    id: u64,
) -> Result<(), String> {
    let bad = |p: &str| p.is_empty() || p.chars().any(char::is_whitespace);
    if bad(&old) || bad(&new) {
        return Err("err.password_spaces".into());
    }
    send(&app, client::Cmd::ChangePassword { old, new, id })
}

#[tauri::command(async)]
pub fn ggs_forget_account(server: String, login: String) {
    client::forget_account(&server, &login);
}

#[tauri::command(async)]
pub fn ggs_servers() -> Vec<client::SavedServer> {
    client::saved_servers()
}

#[tauri::command(async)]
pub fn ggs_save_server(
    old: String,
    name: String,
    addr: String,
    public: bool,
) -> Result<(), String> {
    client::save_server(&old, &name, &addr, public)
}

#[tauri::command(async)]
pub fn ggs_forget_server(addr: String) {
    client::forget_server(&addr);
}

#[tauri::command(async)]
pub fn ggs_auto_account() -> Option<(String, String)> {
    client::auto_key()
}

#[tauri::command(async)]
pub fn ggs_set_auto_account(server: String, login: String) {
    client::set_auto(&server, &login);
}

/// Logs out and back in as a saved account; unlike a logout, auto-login stays on.
#[tauri::command(async)]
pub fn ggs_switch_account(app: State<App>, server: String, login: String) -> Result<(), String> {
    let pw = client::account_password(&server, &login)
        .ok_or_else(|| "err.saved_password_missing".to_string())?;
    send(&app, client::Cmd::Disconnect)?;
    send(&app, client::Cmd::Connect { login, pw, server })
}

#[tauri::command(async)]
pub fn ggs_disconnect(app: State<App>) -> Result<(), String> {
    client::clear_auto();
    send(&app, client::Cmd::Disconnect)
}

#[tauri::command(async)]
pub fn ggs_raw(app: State<App>, cmd: String) -> Result<(), String> {
    send(&app, client::Cmd::Raw(cmd))
}

#[tauri::command(async)]
pub fn ggs_ask(
    app: State<App>,
    gtype: String,
    time: String,
    opponent: String,
    rated: bool,
) -> Result<(), String> {
    send(
        &app,
        client::Cmd::Ask {
            gtype,
            time,
            opponent,
            rated,
        },
    )
}

#[tauri::command(async)]
pub fn ggs_accept(app: State<App>, id: String) -> Result<(), String> {
    send(&app, client::Cmd::Accept(id))
}

#[tauri::command(async)]
pub fn ggs_decline(app: State<App>, id: String) -> Result<(), String> {
    send(&app, client::Cmd::Decline(id))
}

#[tauri::command(async)]
pub fn ggs_finger(app: State<App>, name: String) -> Result<(), String> {
    send(&app, client::Cmd::Finger(name))
}

#[tauri::command(async)]
pub fn ggs_who(app: State<App>) -> Result<(), String> {
    send(&app, client::Cmd::Who)
}

#[tauri::command(async)]
pub fn ggs_top(app: State<App>, gtype: String, n: u32) -> Result<(), String> {
    send(&app, client::Cmd::Top { gtype, n })
}

#[tauri::command(async)]
pub fn ggs_rank(app: State<App>, gtype: String, name: String) -> Result<(), String> {
    send(&app, client::Cmd::Rank { gtype, name })
}

#[tauri::command(async)]
pub fn ggs_watch(app: State<App>, id: String, on: bool) -> Result<(), String> {
    let cmd = if on {
        client::Cmd::Watch(id)
    } else {
        client::Cmd::Unwatch(id)
    };
    send(&app, cmd)
}

#[tauri::command(async)]
pub fn ggs_close_match(app: State<App>, id: String) -> Result<(), String> {
    send(&app, client::Cmd::CloseMatch(id))
}

#[tauri::command(async)]
pub fn ggs_look(app: State<App>, id: String) -> Result<(), String> {
    send(&app, client::Cmd::Look(id))
}

#[tauri::command(async)]
pub fn ggs_ack(app: State<App>) -> Result<(), String> {
    let snap = snapshot(&app).ok_or("err.ggs_not_connected")?;
    let mut s = snap.lock().unwrap();
    s.notice.clear();
    s.fetched_ggf = None;
    Ok(())
}

#[tauri::command(async)]
pub fn ggs_chat(app: State<App>, target: String, text: String) -> Result<(), String> {
    if target.trim().is_empty() || text.trim().is_empty() {
        return Err("err.chat_target_and_text_required".into());
    }
    send(
        &app,
        client::Cmd::Chat {
            target: target.trim().into(),
            text: text.trim().into(),
        },
    )
}

#[tauri::command(async)]
pub fn ggs_match_cmd(app: State<App>, id: String, verb: String, arg: String) -> Result<(), String> {
    const ALLOWED: [&str; 5] = ["undo", "abort", "break", "resign", "tell"];
    if !ALLOWED.contains(&verb.as_str()) {
        return Err(format!("err.unsupported_verb|verb={verb}"));
    }
    send(&app, client::Cmd::MatchCmd { id, verb, arg })
}

#[tauri::command(async)]
pub fn ggs_set_formula(app: State<App>, kind: String, expr: String) -> Result<(), String> {
    if kind != "aform" && kind != "dform" {
        return Err(format!("err.bad_formula_kind|kind={kind}"));
    }
    send(&app, client::Cmd::SetFormula { kind, expr })
}

#[tauri::command(async)]
pub fn ggs_list_stored(app: State<App>) -> Result<(), String> {
    send(&app, client::Cmd::ListStored)
}

#[tauri::command(async)]
pub fn ggs_list_matches(app: State<App>) -> Result<(), String> {
    send(&app, client::Cmd::ListMatches)
}

#[tauri::command(async)]
pub fn ggs_resume_stored(app: State<App>, id: String) -> Result<(), String> {
    send(&app, client::Cmd::ResumeStored(id))
}

#[tauri::command(async)]
pub fn ggs_history(app: State<App>, name: String) -> Result<(), String> {
    send(&app, client::Cmd::History(name))
}

#[tauri::command(async)]
pub fn ggs_chat_seen(app: State<App>, at: u64) -> Result<(), String> {
    send(&app, client::Cmd::ChatSeen(at))
}

#[tauri::command(async)]
pub fn ggs_set_auto_play(app: State<App>, on: bool) -> Result<(), String> {
    send(&app, client::Cmd::SetAutoPlay(on))
}

#[tauri::command(async)]
pub fn ggs_set_open(app: State<App>, on: bool) -> Result<(), String> {
    send(&app, client::Cmd::SetOpen(on))
}

#[tauri::command(async)]
pub fn ggs_set_open_requests(app: State<App>, on: bool) -> Result<(), String> {
    send(&app, client::Cmd::SetOpenRequests(on))
}

#[tauri::command(async)]
pub fn ggs_set_watch_analysis(app: State<App>, on: bool) -> Result<(), String> {
    send(&app, client::Cmd::SetWatchAnalysis(on))
}

#[tauri::command(async)]
pub fn ggs_set_td_join(
    app: State<App>,
    on: bool,
    kinds: Vec<String>,
    from_any: bool,
    from_director: bool,
    players: Vec<String>,
) -> Result<(), String> {
    let j = client::TdJoin {
        on,
        kinds,
        from_any,
        from_director,
        players,
    };
    if j.incomplete() {
        return Err(if j.kinds.is_empty() {
            "err.td_join_no_kind"
        } else {
            "err.td_join_no_one"
        }
        .into());
    }
    send(&app, client::Cmd::SetTdJoin(j))
}

#[tauri::command(async)]
pub fn ggs_set_ponder(app: State<App>, on: bool) -> Result<(), String> {
    send(&app, client::Cmd::SetPonder(on))
}

#[tauri::command(async)]
pub fn ggs_set_log_channel(app: State<App>, channel: String) -> Result<(), String> {
    if !client::valid_log_channel(&channel) {
        return Err("err.bad_log_channel".into());
    }
    send(&app, client::Cmd::SetLogChannel(channel))
}

#[tauri::command(async)]
pub fn ggs_set_use_book(app: State<App>, on: bool) -> Result<(), String> {
    send(&app, client::Cmd::SetUseBook(on))
}

#[tauri::command(async)]
pub fn ggs_set_book_tolerance(app: State<App>, discs: f32) -> Result<(), String> {
    send(&app, client::Cmd::SetBookTolerance(discs))
}

#[tauri::command(async)]
pub fn ggs_set_learn(app: State<App>, on: bool) -> Result<(), String> {
    send(&app, client::Cmd::SetLearn(on))
}

#[tauri::command(async)]
pub fn ggs_set_standby(app: State<App>, cfg: client::StandbyCfg) -> Result<(), String> {
    send(&app, client::Cmd::SetStandby(cfg))
}

#[tauri::command(async)]
pub fn ggs_snapshot(app: State<App>) -> Result<client::Snapshot, String> {
    if let Ok(v) = std::env::var("KUROOBI_GGS_DEMO") {
        let mut s = client::demo_snapshot();
        if v == "empty" {
            s.matches.clear();
            s.ongoing.clear();
            s.offers.clear();
            s.stored.clear();
        }
        return Ok(s);
    }
    let snap = snapshot(&app).ok_or_else(|| "err.ggs_session_not_started".to_string())?;
    let s = snap.lock().unwrap().clone();
    Ok(s)
}

#[tauri::command(async)]
pub fn ggs_results(app: State<App>) -> Result<Vec<client::GameResult>, String> {
    if std::env::var("KUROOBI_GGS_DEMO").is_ok() {
        return Ok(client::demo_snapshot().results.to_vec());
    }
    let snap = snapshot(&app).ok_or_else(|| "err.ggs_session_not_started".to_string())?;
    let results = snap.lock().unwrap().results.clone();
    Ok(results.to_vec())
}

/// Why the opponent's decline formula turns this request away, laid out; `None` when it does not
/// (or that cannot be told yet).
#[tauri::command(async)]
pub fn ggs_unfit(
    app: State<App>,
    gtype: String,
    time: String,
    opponent: String,
    rated: bool,
) -> Option<client::UnfitView> {
    let snap = snapshot(&app)?;
    let s = snap.lock().unwrap();
    client::unfit_view(&s, &gtype, &time, &opponent, rated)
}

#[tauri::command(async)]
pub fn ggs_autoview() -> String {
    std::env::var("KUROOBI_GGS_AUTOVIEW").unwrap_or_default()
}

#[tauri::command]
pub async fn ggs_save_kifu(
    handle: tauri::AppHandle,
    kifu: String,
    name: String,
) -> Result<Option<String>, String> {
    if kifu.is_empty() {
        return Err("err.record_empty".into());
    }
    save_text(
        &handle,
        ("backend.filter.record", &["ggf", "txt", "kifu"]),
        format!("{name}.txt"),
        format!("{kifu}\n"),
    )
}

#[tauri::command]
pub async fn ggs_save_log(
    handle: tauri::AppHandle,
    text: String,
) -> Result<Option<String>, String> {
    if text.is_empty() {
        return Err("err.log_empty".into());
    }
    save_text(
        &handle,
        ("backend.filter.log", &["log", "txt"]),
        "ggs-log.txt".into(),
        text,
    )
}

/// Refuses a local search with `err` while a GGS game has the CPU.
pub fn not_while_playing(app: &State<App>, err: &str) -> Result<(), String> {
    if match_in(&snapshot(app)) {
        return Err(err.into());
    }
    Ok(())
}

#[derive(Default, Serialize)]
pub struct GgsActivity {
    ggs_match: bool,
    ggs_thinking: bool,
    ggs_threads: u32,
}

pub fn activity(app: &State<App>) -> GgsActivity {
    snapshot(app).map_or_else(GgsActivity::default, |s| {
        let s = s.lock().unwrap();
        GgsActivity {
            ggs_match: own_match_running(&s),
            ggs_thinking: s.thinking.is_some(),
            ggs_threads: s.engine.threads as u32,
        }
    })
}
