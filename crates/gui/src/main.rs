//! Kuroobi's GUI (Tauri).

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod control;
mod fs;
#[cfg(windows)]
mod pipe;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use serde::Serialize;
use tauri::{Emitter, Manager, State};

use ::ggs::client as ggs;
use ::ggs::env::{
    append_line, auto_threads, config_dir, learn_log_append, learn_log_path, now_secs, resources,
    resources_path, LearnChange, LearnEntry, LEARN_LOG_MAX,
};
use ::ggs::i18n;
use kuroobi::engine::{Engine, EngineConfig};
use kuroobi::game::Reversi;
use kuroobi::{Board, Color, Position};

/// The GGS client's view of the app: state goes to the screen, notices to the OS.
struct GuiHost {
    app: tauri::AppHandle,
    activity: Arc<Mutex<Activity>>,
}

impl ::ggs::Host for GuiHost {
    fn publish(&self, snapshot: &ggs::Snapshot) {
        let _ = self.app.emit("ggs", snapshot);
    }
    fn notify(&self, title: &str, body: &str) {
        use tauri_plugin_notification::NotificationExt;
        let _ = self
            .app
            .notification()
            .builder()
            .title(title)
            .body(body)
            .show();
    }
    fn local_search_running(&self) -> bool {
        self.activity.lock().unwrap().local.is_some()
    }
}

struct App {
    game: Mutex<Reversi>,
    fs: Mutex<Option<flipsight::manager::Handle>>,
    engine: Arc<Mutex<Option<Engine>>>,
    stop: Arc<Mutex<Option<kuroobi::midgame::StopHandle>>>,
    ggs: Mutex<Option<ggs::Handle>>,
    learn_on: Mutex<bool>,
    activity: Arc<Mutex<Activity>>,
    cpu_meter: Mutex<Option<(std::time::Instant, std::time::Duration)>>,
    clocks: Mutex<Clocks>,
}

/// The local game clock. It runs only while a game is being played (`run`), and it remembers both
/// times after every ply, so going back in the record (take-back, a click on a past move) puts the
/// times back too. A ply nobody timed (a loaded record, moves played without a clock) counts as
/// both times full: a game timed from there starts fresh.
#[derive(Default)]
struct Clocks {
    total: u64,
    black: f64,
    white: f64,
    lost: Option<kuroobi::Color>,
    turn_started: Option<std::time::Instant>,
    marks: Vec<Option<(f64, f64)>>,
}

impl Clocks {
    fn reset(&mut self, total: u64) {
        self.total = total;
        self.black = total as f64;
        self.white = total as f64;
        self.lost = None;
        self.turn_started = None;
        self.marks.clear();
    }

    /// Starts or stops the side to move's clock (a game started, stopped or paused).
    fn run(&mut self, on: bool, to_move: kuroobi::Color) {
        if self.total == 0 {
            return;
        }
        match (on, self.turn_started.take()) {
            (true, None) if self.lost.is_none() => {
                self.turn_started = Some(std::time::Instant::now())
            }
            (true, Some(t)) => self.turn_started = Some(t),
            (false, Some(t)) => self.spend(to_move, t.elapsed().as_secs_f64()),
            _ => {}
        }
    }

    /// `mover` finished a turn and the record is now `from` .. `to` plies long (passes that followed
    /// the move included); the next turn's clock starts if the clock is running.
    fn moved(&mut self, mover: kuroobi::Color, from: usize, to: usize) {
        if let Some(t) = self.turn_started.take() {
            self.spend(mover, t.elapsed().as_secs_f64());
            if self.lost.is_none() {
                self.turn_started = Some(std::time::Instant::now());
            }
        }
        self.marks.truncate(from + 1);
        self.marks.resize(from + 1, None);
        for _ in from + 1..=to {
            self.marks.push(Some((self.black, self.white)));
        }
    }

    /// The record moved to `ply` without anyone playing (take-back, seek, a loaded record).
    fn seek(&mut self, ply: usize) {
        let full = self.total as f64;
        let (b, w) = self
            .marks
            .get(ply)
            .copied()
            .flatten()
            .unwrap_or((full, full));
        self.black = b;
        self.white = w;
        self.lost = None;
        if self.turn_started.is_some() {
            self.turn_started = Some(std::time::Instant::now());
        }
    }

    fn left(&self, c: kuroobi::Color) -> f64 {
        if c == kuroobi::Color::Black {
            self.black
        } else {
            self.white
        }
    }
    fn spend(&mut self, c: kuroobi::Color, secs: f64) {
        if self.total == 0 {
            return;
        }
        let v = if c == kuroobi::Color::Black {
            &mut self.black
        } else {
            &mut self.white
        };
        *v = (*v - secs).max(0.0);
        if *v <= 0.0 && self.lost.is_none() {
            self.lost = Some(c);
        }
    }
}

#[cfg(unix)]
fn process_cpu_time() -> std::time::Duration {
    unsafe {
        let mut ru: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut ru);
        let secs = (ru.ru_utime.tv_sec + ru.ru_stime.tv_sec).max(0) as u64;
        let micros = (ru.ru_utime.tv_usec + ru.ru_stime.tv_usec).max(0) as u64;
        std::time::Duration::from_secs(secs) + std::time::Duration::from_micros(micros)
    }
}

#[cfg(windows)]
fn process_cpu_time() -> std::time::Duration {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessTimes(
            process: *mut c_void,
            created: *mut u64,
            exited: *mut u64,
            kernel: *mut u64,
            user: *mut u64,
        ) -> i32;
    }
    let (mut created, mut exited, mut kernel, mut user) = (0u64, 0u64, 0u64, 0u64);
    // SAFETY: each FILETIME is two u32s, laid out as one little-endian u64 of 100 ns ticks.
    let ok = unsafe {
        GetProcessTimes(
            GetCurrentProcess(),
            &mut created,
            &mut exited,
            &mut kernel,
            &mut user,
        )
    };
    if ok == 0 {
        return std::time::Duration::ZERO;
    }
    std::time::Duration::from_nanos((kernel + user) * 100)
}

#[cfg(target_os = "macos")]
fn process_memory() -> u64 {
    unsafe {
        let mut info: libc::mach_task_basic_info = std::mem::zeroed();
        let mut count = (std::mem::size_of::<libc::mach_task_basic_info>()
            / std::mem::size_of::<libc::natural_t>())
            as libc::mach_msg_type_number_t;
        let rc = libc::task_info(
            mach2::traps::mach_task_self(),
            libc::MACH_TASK_BASIC_INFO,
            &mut info as *mut _ as libc::task_info_t,
            &mut count,
        );
        if rc == 0 {
            info.resident_size
        } else {
            0
        }
    }
}

#[cfg(windows)]
fn process_memory() -> u64 {
    use std::ffi::c_void;
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        size: u32,
        page_faults: u32,
        peak_working_set: usize,
        working_set: usize,
        paged_pool_and_page_file: [usize; 6],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(process: *mut c_void, out: *mut Counters, size: u32) -> i32;
    }
    let size = std::mem::size_of::<Counters>() as u32;
    let mut c = Counters {
        size,
        ..Default::default()
    };
    // SAFETY: `c` is a PROCESS_MEMORY_COUNTERS of the size given.
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, size) } == 0 {
        return 0;
    }
    c.working_set as u64
}

#[cfg(not(any(target_os = "macos", windows)))]
fn process_memory() -> u64 {
    0
}

/// Behind another window, App Nap ran live solves at 3.4M nodes/s against 190M in front; they missed deadlines.
#[cfg(target_os = "macos")]
fn hold_off_app_nap() {
    use objc2_foundation::{NSActivityOptions, NSProcessInfo, NSString};
    let activity = NSProcessInfo::processInfo().beginActivityWithOptions_reason(
        NSActivityOptions::UserInitiatedAllowingIdleSystemSleep,
        &NSString::from_str("searching for moves on a game clock"),
    );
    std::mem::forget(activity);
}

/// Windows may run a process with no window in front on slow cores at a low clock (EcoQoS).
#[cfg(windows)]
fn hold_off_app_nap() {
    #[repr(C)]
    struct Throttling {
        version: u32,
        control: u32,
        state: u32,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn SetProcessInformation(
            process: *mut std::ffi::c_void,
            class: i32,
            info: *const Throttling,
            size: u32,
        ) -> i32;
    }
    const PROCESS_POWER_THROTTLING: i32 = 4;
    const EXECUTION_SPEED: u32 = 1;
    let off = Throttling {
        version: 1,
        control: EXECUTION_SPEED,
        state: 0,
    };
    // SAFETY: `off` is a PROCESS_POWER_THROTTLING_STATE passed with its own size.
    unsafe {
        SetProcessInformation(
            GetCurrentProcess(),
            PROCESS_POWER_THROTTLING,
            &off,
            std::mem::size_of::<Throttling>() as u32,
        );
    }
}

#[cfg(not(any(target_os = "macos", windows)))]
fn hold_off_app_nap() {}

#[derive(Default)]
pub(crate) struct Activity {
    pub(crate) local: Option<&'static str>,
}

struct ActivityGuard(Arc<Mutex<Activity>>);
impl ActivityGuard {
    fn begin(slot: &Arc<Mutex<Activity>>, kind: &'static str) -> Self {
        slot.lock().unwrap().local = Some(kind);
        Self(slot.clone())
    }
}
impl Drop for ActivityGuard {
    fn drop(&mut self) {
        self.0.lock().unwrap().local = None;
    }
}

fn ggs_snap_arc(app: &State<App>) -> Option<Arc<Mutex<ggs::Snapshot>>> {
    app.ggs.lock().unwrap().as_ref().map(|h| h.snapshot.clone())
}

fn own_match_running(s: &ggs::Snapshot) -> bool {
    s.matches.iter().any(|m| !m.my_color.is_empty() && !m.over)
}

fn ggs_match_in(snap: &Option<Arc<Mutex<ggs::Snapshot>>>) -> bool {
    snap.as_ref()
        .is_some_and(|s| own_match_running(&s.lock().unwrap()))
}

fn ggs_match_active(app: &State<App>) -> bool {
    ggs_match_in(&ggs_snap_arc(app))
}

fn same_board(a: &Board, b: &Board) -> bool {
    a.black == b.black && a.white == b.white && a.player() == b.player()
}

fn finite(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else if v.is_nan() {
        0.0
    } else if v > 0.0 {
        64.0
    } else {
        -64.0
    }
}

#[derive(Serialize, Clone)]
struct GameView {
    cells: Vec<u8>,
    player: String,
    legal: Vec<u8>,
    black: u8,
    white: u8,
    over: bool,
    last: Option<u8>,
    move_count: usize,
    moves: Vec<Option<u8>>,
    cursor: usize,
}

#[derive(Serialize)]
struct ThinkView {
    pos: Option<u8>,
    value: f32,
    exact: bool,
    from_book: bool,
    learned: bool,
    secs: f32,
    nodes: u64,
    /// A selective endgame solve's confidence in %.
    selective: Option<u32>,
}

#[derive(Serialize, Clone)]
struct HintView {
    pos: u8,
    value: f32,
    exact: bool,
    from_book: bool,
    depth: u32,
}

#[derive(Serialize)]
struct EvalPoint {
    value: f32,
    exact: bool,
    from_book: bool,
    selective: Option<u32>,
}

/// The confidence (%) of `mv` when it solved `board` to the end selectively; `None` for a solve or a search.
fn selective_pct(mv: &kuroobi::engine::MoveEval, board: &Board) -> Option<u32> {
    let to_end = mv.depth >= u32::from(board.empty_count());
    (!mv.exact && to_end)
        .then_some(mv.mpc_t?)
        .map(play::confidence_pct)
}

fn board_at_line(game: &mut Reversi, n: usize) -> Result<Board, String> {
    if n > game.line().len() {
        return Err("out of range".into());
    }
    let saved = game.move_count();
    seek(game, n)?;
    let b = game.board;
    seek(game, saved)?;
    Ok(b)
}

fn seek(game: &mut Reversi, to: usize) -> Result<(), String> {
    while game.move_count() > to {
        game.undo().map_err(|e| format!("{e:?}"))?;
    }
    while game.move_count() < to {
        game.redo().map_err(|e| format!("{e:?}"))?;
    }
    Ok(())
}

fn cells_of(b: &Board) -> Vec<u8> {
    let mut cells = vec![0u8; 64];
    for i in 0..64u8 {
        let bit = 1u64 << i;
        if b.black & bit != 0 {
            cells[i as usize] = 1;
        } else if b.white & bit != 0 {
            cells[i as usize] = 2;
        }
    }
    cells
}

fn color_name(c: Color) -> &'static str {
    match c {
        Color::Black => "black",
        Color::White => "white",
    }
}

fn view(game: &Reversi) -> GameView {
    let (black, white) = game.piece_count();
    GameView {
        cells: cells_of(&game.board),
        player: color_name(game.player()).into(),
        legal: game.movable_list().iter().map(|p| p.index()).collect(),
        black,
        white,
        over: game.is_game_over(),
        last: game.history.last().and_then(|r| r.pos).map(|p| p.index()),
        move_count: game.move_count(),
        moves: game.line().iter().map(|p| p.map(|p| p.index())).collect(),
        cursor: game.move_count(),
    }
}

fn auto_pass(game: &mut Reversi) {
    while !game.is_game_over() && game.movable() == 0 {
        game.pass();
    }
}

/// Weights found by searching from the launch directory are pinned, so a launch from elsewhere finds them too.
fn remember_found_weights() {
    let mut r = resources();
    let unset = r.dir.is_none() && r.endgame.is_none() && r.eval.is_none() && r.book.is_none();
    if unset && std::env::var_os("KUROOBI_WEIGHTS_DIR").is_none() {
        r.dir = Some(r.dir());
        let _ = r.save(&resources_path());
    }
}

/// The local engine's files, threads and tables, from the resource settings.
fn local_engine_cfg() -> EngineConfig {
    let res = resources();
    EngineConfig {
        endgame: res.endgame_path(),
        eval: res.eval_path(),
        book: res.book_path(),
        threads: res.threads.unwrap_or_else(auto_threads),
        midgame_hash_bits: res.hash_mid_bits(),
        solver_hash_bits: res.hash_end_bits(),
        ..Default::default()
    }
}

fn ensure_engine_in(
    engine_slot: &Arc<Mutex<Option<Engine>>>,
    stop_slot: &Arc<Mutex<Option<kuroobi::midgame::StopHandle>>>,
) -> Result<(), String> {
    if engine_slot.lock().unwrap().is_some() {
        return Ok(());
    }
    // Built outside the lock: the weights take seconds to read, and everything that only looks at
    // the engine (the control socket's status, the screens' queries) would wait for them.
    let engine = Engine::new(local_engine_cfg()).map_err(setup_error)?;
    let mut guard = engine_slot.lock().unwrap();
    if guard.is_none() {
        *stop_slot.lock().unwrap() = Some(engine.stop_handle());
        *guard = Some(engine);
    }
    Ok(())
}

fn preload_engine(
    engine_slot: Arc<Mutex<Option<Engine>>>,
    stop_slot: Arc<Mutex<Option<kuroobi::midgame::StopHandle>>>,
    activity: Arc<Mutex<Activity>>,
    on_loaded: impl FnOnce() + Send + 'static,
) {
    std::thread::spawn(move || {
        let loaded = {
            let _guard = ActivityGuard::begin(&activity, "loading");
            ensure_engine_in(&engine_slot, &stop_slot).is_ok()
        };
        if loaded {
            on_loaded();
        }
    });
}

fn setup_error(e: String) -> String {
    let shape = !e.contains("(os error");
    let key = if e.starts_with("eval ") {
        if shape {
            "err.eval_weights_shape"
        } else {
            "err.eval_weights_missing"
        }
    } else if e.starts_with("endgame ") {
        "err.endgame_weights_missing"
    } else {
        return e;
    };
    let path = e
        .split_once(' ')
        .and_then(|(_, rest)| rest.split_once(": "))
        .map(|(p, _)| p)
        .unwrap_or("");
    format!("{key}|path={path}")
}

fn ensure_engine(app: &State<App>) -> Result<(), String> {
    ensure_engine_in(&app.engine, &app.stop)
}

#[tauri::command]
async fn engine_ready(app: State<'_, App>) -> Result<(), String> {
    if std::env::var("KUROOBI_GGS_DEMO").is_ok() {
        return Ok(());
    }
    let (eng, stop) = (app.engine.clone(), app.stop.clone());
    tauri::async_runtime::spawn_blocking(move || ensure_engine_in(&eng, &stop))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command(async)]
fn state(app: State<App>) -> GameView {
    view(&app.game.lock().unwrap())
}

#[tauri::command(async)]
fn new_game(app: State<App>) -> GameView {
    let mut game = app.game.lock().unwrap();
    *game = Reversi::new();
    if let Some(e) = app.engine.lock().unwrap().as_mut() {
        e.clear_tables();
    }
    view(&game)
}

#[tauri::command(async)]
fn play(app: State<App>, sq: u8) -> Result<GameView, String> {
    let mut game = app.game.lock().unwrap();
    let pos = Position::from_index(sq as u32).ok_or("err.bad_square")?;
    let (mover, from) = (game.board.player(), game.move_count());
    game.make_move(pos).map_err(|e| format!("{e:?}"))?;
    auto_pass(&mut game);
    app.clocks
        .lock()
        .unwrap()
        .moved(mover, from, game.move_count());
    Ok(view(&game))
}

#[tauri::command(async)]
fn undo(app: State<App>) -> Result<GameView, String> {
    let mut game = app.game.lock().unwrap();
    loop {
        game.undo().map_err(|e| format!("{e:?}"))?;
        let placed = game.history.last().map(|r| r.pos.is_some());
        if game.history.is_empty() || placed != Some(false) {
            break;
        }
    }
    app.clocks.lock().unwrap().seek(game.move_count());
    Ok(view(&game))
}

#[tauri::command(async)]
fn goto(app: State<App>, n: usize) -> Result<GameView, String> {
    let mut game = app.game.lock().unwrap();
    if n > game.line().len() {
        return Err("out of range".into());
    }
    seek(&mut game, n)?;
    app.clocks.lock().unwrap().seek(n);
    Ok(view(&game))
}

#[tauri::command(async)]
fn stop_search(app: State<App>) -> Result<(), String> {
    if let Some(h) = app.stop.lock().unwrap().as_ref() {
        h.stop();
    }
    Ok(())
}

#[tauri::command]
async fn set_use_book(app: State<'_, App>, on: bool) -> Result<(), String> {
    let (eng, stop) = (app.engine.clone(), app.stop.clone());
    tauri::async_runtime::spawn_blocking(move || {
        ensure_engine_in(&eng, &stop)?;
        eng.lock()
            .unwrap()
            .as_mut()
            .ok_or("err.engine_not_ready")?
            .set_use_book(on);
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
async fn set_book_tolerance(app: State<'_, App>, discs: f32) -> Result<(), String> {
    let (eng, stop) = (app.engine.clone(), app.stop.clone());
    tauri::async_runtime::spawn_blocking(move || {
        ensure_engine_in(&eng, &stop)?;
        eng.lock()
            .unwrap()
            .as_mut()
            .ok_or("err.engine_not_ready")?
            .set_book_tolerance(discs);
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())?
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

#[tauri::command(async)]
fn system_lang() -> String {
    sys_locale::get_locale().unwrap_or_default()
}

#[tauri::command(async)]
fn has_book() -> bool {
    resources().book_path().exists()
}

#[tauri::command(async)]
fn set_learn(app: State<App>, on: bool) {
    *app.learn_on.lock().unwrap() = on;
}

#[tauri::command(async)]
fn learn_log() -> Vec<LearnEntry> {
    let Ok(text) = std::fs::read_to_string(learn_log_path()) else {
        return Vec::new();
    };
    let mut out: Vec<LearnEntry> = text
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    out.reverse();
    out.truncate(LEARN_LOG_MAX);
    out
}

#[tauri::command]
async fn learn_undo(app: State<'_, App>, at: u64, kifu: String) -> Result<usize, String> {
    let log = learn_log();
    let e = log
        .into_iter()
        .find(|e| e.at == at && e.kifu == kifu)
        .ok_or("err.game_not_in_archive")?;
    if e.changes.is_empty() {
        return Err("err.no_change_detail".into());
    }
    let changes: Vec<kuroobi::learn::BackupChange> = e
        .changes
        .iter()
        .map(|c| {
            Ok(kuroobi::learn::BackupChange {
                ply: c.ply,
                mv: Position::from_kifu(&c.mv).map_err(|x| x.to_string())?,
                before: c.before,
                after: c.after,
                best: c.best,
                new_entry: c.new_entry,
            })
        })
        .collect::<Result<_, String>>()?;
    let eng = app.engine.clone();
    let stop = app.stop.clone();
    let start = e.start.clone();
    let n = tauri::async_runtime::spawn_blocking(move || {
        ensure_engine_in(&eng, &stop)?;
        let mut guard = eng.lock().unwrap();
        let engine = guard.as_mut().ok_or("err.engine_not_ready")?;
        engine.undo_learn(
            (!start.is_empty()).then_some(start.as_str()),
            &kifu,
            &changes,
        )
    })
    .await
    .map_err(|e| e.to_string())??;
    learn_log_remove(at, &e.kifu);
    Ok(n)
}

fn learn_log_remove(at: u64, kifu: &str) {
    let path = learn_log_path();
    let Ok(text) = std::fs::read_to_string(&path) else {
        return;
    };
    let kept: Vec<&str> = text
        .lines()
        .filter(|l| {
            serde_json::from_str::<LearnEntry>(l)
                .map(|e| !(e.at == at && e.kifu == kifu))
                .unwrap_or(true)
        })
        .collect();
    let _ = kuroobi::resources::write_whole(&path, &(kept.join("\n") + "\n"), false);
}

#[tauri::command(async)]
fn learn_game(app: State<App>, my_color: String) -> Result<(), String> {
    if !*app.learn_on.lock().unwrap() {
        return Ok(());
    }
    let (kifu, board) = {
        let game = app.game.lock().unwrap();
        if !game.is_game_over() {
            return Err("err.game_not_over".into());
        }
        (game.to_kifu(), game.board)
    };
    let (_, fin) = kuroobi::learn::replay(None, &kifu)?;
    if fin.black != board.black || fin.white != board.white {
        return Err("err.not_from_standard_start".into());
    }
    let mut entry = LearnEntry {
        at: now_secs(),
        kifu: kifu.clone(),
        black: board.black.count_ones() as u8,
        white: board.white.count_ones() as u8,
        positions: 0,
        start: String::new(),
        changes: Vec::new(),
        opponent: String::new(),
        my_color,
    };
    entry.positions = kuroobi::learn::BackupJob::new(None, &kifu, ggs::LEARN_DEPTH as u8)
        .map_or(0, |j| j.remaining() as u32);
    let task = play::LearnTask {
        start: None,
        kifu,
        done: Box::new(move |r| {
            if let Ok(out) = r {
                entry.changes = out.changes.iter().map(LearnChange::of).collect();
                learn_log_append(&entry);
            }
        }),
    };
    play::learner().submit(local_engine_cfg(), task)?;
    Ok(())
}

#[derive(Serialize)]
struct ThreadsView {
    set: Option<u32>,
    auto: u32,
}

#[tauri::command(async)]
fn local_threads() -> ThreadsView {
    ThreadsView {
        set: resources().threads.map(|n| n as u32),
        auto: auto_threads() as u32,
    }
}

#[derive(Serialize)]
struct HashView {
    mid: u32,
    end: u32,
    min: u32,
    /// The midgame and the endgame table's.
    max: [u32; 2],
    /// Bytes an entry of the clock search's and the solver's table takes.
    entry: [usize; 2],
}

fn hash_view() -> HashView {
    let r = resources();
    let (mid, end) = (r.hash_mid_bits(), r.hash_end_bits());
    HashView {
        mid,
        end,
        min: kuroobi::resources::HASH_BITS_MIN,
        max: ::ggs::env::hash_bits_max(),
        entry: [
            kuroobi::clock::table_bytes(10) >> 10,
            kuroobi::solver::table_bytes(10) >> 10,
        ],
    }
}

#[tauri::command(async)]
fn hash_sizes() -> HashView {
    hash_view()
}

#[tauri::command(async)]
fn set_hash_sizes(app: State<'_, App>, mid: u32, end: u32) -> Result<HashView, String> {
    let lo = kuroobi::resources::HASH_BITS_MIN;
    let [mid_max, end_max] = ::ggs::env::hash_bits_max();
    let mut r = resources();
    r.hash_mid = Some(mid.clamp(lo, mid_max));
    r.hash_end = Some(end.clamp(lo, end_max));
    r.save(&resources_path())?;
    fs::app_tables_changed(&app);
    Ok(hash_view())
}

#[tauri::command]
async fn set_local_threads(app: State<'_, App>, n: Option<u32>) -> Result<(), String> {
    let mut r = resources();
    r.threads = n.map(|v| v.clamp(1, 64) as usize);
    r.save(&resources_path())?;
    let threads = r.threads.unwrap_or_else(auto_threads);
    let eng = app.engine.clone();
    tauri::async_runtime::spawn_blocking({
        let eng = eng.clone();
        move || {
            if let Some(e) = eng.lock().unwrap().as_mut() {
                e.set_threads(threads);
            }
        }
    })
    .await
    .map_err(|e| e.to_string())?;
    if let Ok(tx) = ggs_tx(&app) {
        let _ = tx.send(ggs::Cmd::ReloadThreads);
    }
    Ok(())
}

#[derive(Serialize)]
struct ActivityView {
    local: Option<&'static str>,
    local_threads: u32,
    learn: Option<(u32, u32)>,
    learn_paused: bool,
    ggs_match: bool,
    ggs_thinking: bool,
    ggs_threads: u32,
    cpu: f32,
    cores: u32,
    mem: u64,
    mem_total: u64,
}

#[tauri::command(async)]
fn activity_status(app: State<App>) -> ActivityView {
    let cpu = {
        let now = (std::time::Instant::now(), process_cpu_time());
        let mut meter = app.cpu_meter.lock().unwrap();
        let pct = meter.take().map_or(0.0, |(t0, c0)| {
            let wall = now.0.duration_since(t0).as_secs_f32();
            if wall > 0.05 {
                (now.1.saturating_sub(c0).as_secs_f32() / wall) * 100.0
            } else {
                0.0
            }
        });
        *meter = Some(now);
        pct
    };
    let (ggs_match, ggs_thinking, ggs_threads) = ggs_snap_arc(&app)
        .map(|s| {
            let s = s.lock().unwrap();
            (
                own_match_running(&s),
                s.thinking.is_some(),
                s.engine.threads as u32,
            )
        })
        .unwrap_or((false, false, 0));
    let a = app.activity.lock().unwrap();
    let learning = play::learner().status();
    ActivityView {
        local: a.local,
        local_threads: resources().threads.unwrap_or_else(auto_threads) as u32,
        learn: learning.map(|l| (l.done, l.total)),
        learn_paused: learning.is_some_and(|l| l.paused),
        ggs_match,
        ggs_thinking,
        ggs_threads,
        cpu,
        cores: std::thread::available_parallelism().map_or(1, |n| n.get()) as u32,
        mem: process_memory(),
        mem_total: ::ggs::env::total_memory(),
    }
}

#[tauri::command(async)]
fn resource_status() -> Vec<(String, String, bool, u64, String)> {
    resources()
        .detailed()
        .into_iter()
        .map(|(n, p, ok, size, kind)| (n.to_string(), p.display().to_string(), ok, size, kind))
        .collect()
}

#[tauri::command]
async fn pick_resource(handle: tauri::AppHandle, kind: String) -> Result<Option<String>, String> {
    use tauri_plugin_dialog::DialogExt;
    let d = handle.dialog().file();
    let picked = match kind.as_str() {
        "dir" => d.blocking_pick_folder().map(|p| p.to_string()),
        "book" => d
            .add_filter(i18n::t("backend.filter.book"), &["txt"])
            .blocking_pick_file()
            .map(|p| p.to_string()),
        _ => d
            .add_filter(i18n::t("backend.filter.weights"), &["bin"])
            .blocking_pick_file()
            .map(|p| p.to_string()),
    };
    Ok(picked)
}

#[tauri::command]
async fn set_resource(
    app: State<'_, App>,
    kind: String,
    path: Option<String>,
) -> Result<(), String> {
    let mut r = resources();
    let p = path.map(PathBuf::from);
    match kind.as_str() {
        "dir" => r.dir = p,
        "endgame" => r.endgame = p,
        "eval" => r.eval = p,
        "book" => r.book = p,
        other => return Err(format!("err.unknown_resource|name={other}")),
    }
    r.save(&resources_path())?;
    let (eng, stop, act) = (app.engine.clone(), app.stop.clone(), app.activity.clone());
    let dropped = tauri::async_runtime::spawn_blocking({
        let (eng, stop) = (eng.clone(), stop.clone());
        move || {
            *eng.lock().unwrap() = None;
            *stop.lock().unwrap() = None;
        }
    })
    .await
    .map_err(|e| e.to_string());
    preload_engine(eng, stop, act, || {});
    dropped
}

#[tauri::command]
async fn set_levels(app: State<'_, App>, depth: u32, solve_empties: u8) -> Result<(), String> {
    let (eng, stop) = (app.engine.clone(), app.stop.clone());
    tauri::async_runtime::spawn_blocking(move || {
        ensure_engine_in(&eng, &stop)?;
        eng.lock()
            .unwrap()
            .as_mut()
            .ok_or("err.engine_not_ready")?
            .set_levels(depth, solve_empties);
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[derive(Serialize)]
struct ClockView {
    black: f64,
    white: f64,
    lost: Option<String>,
}

#[tauri::command(async)]
fn clocks(app: State<App>) -> ClockView {
    let c = app.clocks.lock().unwrap();
    let mut black = c.black;
    let mut white = c.white;
    if c.total > 0 && c.lost.is_none() {
        if let Some(t) = c.turn_started {
            let used = t.elapsed().as_secs_f64();
            let turn = app.game.lock().unwrap().board.player();
            if turn == kuroobi::Color::Black {
                black = (black - used).max(0.0);
            } else {
                white = (white - used).max(0.0);
            }
        }
    }
    ClockView {
        black,
        white,
        lost: c.lost.map(|x| color_name(x).into()),
    }
}

#[tauri::command(async)]
fn set_clock(app: State<App>, secs: u64) -> ClockView {
    let ply = app.game.lock().unwrap().move_count();
    let mut c = app.clocks.lock().unwrap();
    c.reset(secs);
    c.seek(ply);
    drop(c);
    clocks(app)
}

/// Runs the clock while the local game is being played, and holds it otherwise.
#[tauri::command(async)]
fn run_clock(app: State<App>, on: bool) -> ClockView {
    let to_move = app.game.lock().unwrap().board.player();
    app.clocks.lock().unwrap().run(on, to_move);
    clocks(app)
}

#[tauri::command]
async fn think(app: State<'_, App>) -> Result<ThinkView, String> {
    if ggs_match_active(&app) {
        return Err("err.busy_ggs_search".into());
    }
    ensure_engine(&app)?;
    let board = app.game.lock().unwrap().board;
    let eng = app.engine.clone();
    let act = app.activity.clone();
    let stop = app.stop.clone();
    let clock = {
        let c = app.clocks.lock().unwrap();
        (c.total > 0).then(|| std::time::Duration::from_secs_f64(c.left(board.player())))
    };
    let (mv, secs, nodes, aborted) = tauri::async_runtime::spawn_blocking(move || {
        let _g = ActivityGuard::begin(&act, "thinking");
        let mut guard = eng.lock().unwrap();
        let t0 = std::time::Instant::now();
        let n0 = guard.as_ref().unwrap().nodes();
        let e = guard.as_mut().unwrap();
        let mv = match clock {
            Some(c) => e.play_clock(&board, c),
            None => e.choose(&board),
        };
        let nodes = guard.as_ref().unwrap().nodes() - n0;
        let aborted = nodes > 0
            && stop
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|h| h.is_stopped());
        (mv, t0.elapsed().as_secs_f32(), nodes, aborted)
    })
    .await
    .map_err(|e| e.to_string())?;
    if aborted {
        return Err("stopped".into());
    }
    if !same_board(&app.game.lock().unwrap().board, &board) {
        return Err("position changed".into());
    }
    Ok(ThinkView {
        pos: mv.pos.map(|p| p.index()),
        value: finite(mv.value),
        exact: mv.exact,
        from_book: mv.from_book,
        learned: mv.learned,
        secs,
        nodes,
        selective: selective_pct(&mv, &board),
    })
}

#[tauri::command(async)]
fn apply_move(app: State<App>, sq: Option<u8>) -> Result<GameView, String> {
    let mut game = app.game.lock().unwrap();
    let (mover, from) = (game.board.player(), game.move_count());
    match sq {
        Some(s) => {
            let pos = Position::from_index(s as u32).ok_or("err.bad_square")?;
            game.make_move(pos).map_err(|e| format!("{e:?}"))?;
        }
        None => game.pass(),
    }
    auto_pass(&mut game);
    app.clocks
        .lock()
        .unwrap()
        .moved(mover, from, game.move_count());
    Ok(view(&game))
}

#[tauri::command]
async fn analyze_live(app: State<'_, App>, handle: tauri::AppHandle) -> Result<(), String> {
    if ggs_match_active(&app) {
        return Err("err.busy_ggs_analysis".into());
    }
    ensure_engine(&app)?;
    let board = app.game.lock().unwrap().board;
    let eng = app.engine.clone();
    let act = app.activity.clone();
    let stop = app.stop.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let _g = ActivityGuard::begin(&act, "analyzing");
        let mut guard = eng.lock().unwrap();
        // Reset only once the engine is ours, or a search told to stop misses the flag and never lets go.
        if let Some(h) = stop.lock().unwrap().as_ref() {
            h.reset();
        }
        let Some(e) = guard.as_mut() else { return };
        let t0 = std::time::Instant::now();
        e.analyze_deepening(&board, 1, |_, hints, nodes| {
            let view: Vec<HintView> = hints
                .iter()
                .map(|(p, ev)| HintView {
                    pos: p.index(),
                    value: finite(ev.value),
                    exact: ev.exact,
                    from_book: false,
                    depth: ev.depth,
                })
                .collect();
            handle
                .emit("hints", (view, nodes, t0.elapsed().as_secs_f32()))
                .is_ok()
        });
    });
    Ok(())
}

#[tauri::command]
async fn eval_at(app: State<'_, App>, n: usize, depth: u32) -> Result<EvalPoint, String> {
    if ggs_match_active(&app) {
        return Err("err.busy_ggs_analysis".into());
    }
    ensure_engine(&app)?;
    let board = board_at_line(&mut app.game.lock().unwrap(), n)?;
    let white = board.player() == Color::White;
    let eng = app.engine.clone();
    let act = app.activity.clone();
    let stop = app.stop.clone();
    let stop_in = stop.clone();
    let (value, exact, from_book, selective) = tauri::async_runtime::spawn_blocking(move || {
        let _g = ActivityGuard::begin(&act, "analyzing");
        let mut guard = eng.lock().unwrap();
        // As in analyze_live: clear the stop flag only after the engine is free of the last search.
        if let Some(h) = stop_in.lock().unwrap().as_ref() {
            h.reset();
        }
        let e = guard.as_mut().unwrap();
        let from_book = e.book_base_value(&board);
        if let Some(v) = from_book {
            return (v, false, true, None);
        }
        let mv = e.eval_position(&board, depth);
        (mv.value, mv.exact, false, selective_pct(&mv, &board))
    })
    .await
    .map_err(|e| e.to_string())?;
    if !from_book
        && stop
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|h| h.is_stopped())
    {
        return Err("stopped".into());
    }
    let value = finite(if white { -value } else { value });
    Ok(EvalPoint {
        value,
        exact,
        from_book,
        selective,
    })
}

/// The record in one of the export formats: `moves`, `ggf`, `board_moves` (the starting board on one
/// line, the moves on the next) or `board` (the board shown now). The whole line is written, moves
/// ahead of the shown position included.
#[tauri::command(async)]
fn export_kifu(
    app: State<App>,
    format: String,
    black: String,
    white: String,
) -> Result<String, String> {
    let game = app.game.lock().unwrap();
    let line = game.line();
    let moves: String = line.iter().flatten().map(|p| p.to_kifu()).collect();
    Ok(match format.as_str() {
        "moves" => moves,
        "ggf" => to_ggf(&game, &black, &white),
        "board_moves" => format!("{}\n{moves}", board_line(&start_board(&game))),
        "board" => board_line(&game.board),
        _ => return Err("err.record_format_unknown".into()),
    })
}

/// 64 squares a1, b1 … h8 in `X` `O` `-`, a space and the side to move: the form `find_board` reads.
fn board_line(b: &Board) -> String {
    let side = if b.player == Color::Black { 'X' } else { 'O' };
    format!("{} {side}", ggf_squares(b).replace('*', "X"))
}

/// Writes an exported record where the person picks; `None` when the dialog is closed.
#[tauri::command]
async fn save_kifu_text(
    handle: tauri::AppHandle,
    text: String,
    ggf: bool,
) -> Result<Option<String>, String> {
    use tauri_plugin_dialog::DialogExt;
    if text.trim().is_empty() {
        return Err("err.record_empty".into());
    }
    let (ext, name) = if ggf {
        ("ggf", "kuroobi_game.ggf")
    } else {
        ("txt", "kuroobi_game.txt")
    };
    let Some(path) = handle
        .dialog()
        .file()
        .add_filter(i18n::t("backend.filter.record"), &[ext])
        .set_file_name(name)
        .blocking_save_file()
    else {
        return Ok(None);
    };
    let p = path.into_path().map_err(|e| e.to_string())?;
    let body = if text.ends_with('\n') {
        text
    } else {
        format!("{text}\n")
    };
    std::fs::write(&p, body).map_err(|e| e.to_string())?;
    Ok(Some(p.display().to_string()))
}

fn to_ggf(game: &Reversi, black: &str, white: &str) -> String {
    let start = start_board(game);
    let line = game.line();
    let mut end = start;
    for p in &line {
        match p {
            Some(p) => {
                let _ = end.make_move(*p);
            }
            None => end.pass(),
        }
    }
    let mut out = String::from("(;GM[Othello]PC[KUROOBI]");
    out.push_str(&format!("DT[{}]", ggf_now()));
    out.push_str(&format!("PB[{}]PW[{}]", ggf_text(black), ggf_text(white)));
    if end.is_game_over() {
        let d = end.black.count_ones() as i32 - end.white.count_ones() as i32;
        out.push_str(&format!("RE[{d:+}]"));
    } else {
        out.push_str("RE[?]");
    }
    out.push_str("TI[0]TY[8]");
    out.push_str(&format!(
        "BO[8 {} {}]",
        ggf_squares(&start),
        if start.player == Color::Black {
            "*"
        } else {
            "O"
        }
    ));
    let mut color = start.player;
    for p in &line {
        let tag = if color == Color::Black { "B" } else { "W" };
        match p {
            None => out.push_str(&format!("{tag}[PA]")),
            Some(p) => out.push_str(&format!("{}[{}]", tag, p.to_kifu().to_uppercase())),
        }
        color = color.opponent();
    }
    out.push_str(";)\n");
    out
}

fn start_board(game: &Reversi) -> Board {
    let mut b = game.board;
    for r in game.history.iter().rev() {
        b.player = b.player.opponent();
        if let Some(p) = r.pos {
            let bit = 1u64 << p.index();
            let (mine, theirs) = if b.player == Color::Black {
                (&mut b.black, &mut b.white)
            } else {
                (&mut b.white, &mut b.black)
            };
            *mine &= !(bit | r.flipped);
            *theirs |= r.flipped;
        }
    }
    b.empty_count = (!(b.black | b.white)).count_ones() as u8;
    b
}

fn ggf_squares(b: &Board) -> String {
    let mut s = String::with_capacity(64);
    for rank in 0..8 {
        for file in 0..8 {
            let bit = 1u64 << (file * 8 + rank);
            s.push(if b.black & bit != 0 {
                '*'
            } else if b.white & bit != 0 {
                'O'
            } else {
                '-'
            });
        }
    }
    s
}

fn ggf_text(s: &str) -> String {
    s.replace(']', ")")
}

fn ggf_now() -> String {
    let secs = now_secs() as i64;
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{:04}-{:02}-{:02} {:02}:{:02}:{:02} GMT",
        y,
        m,
        d,
        rem / 3_600,
        (rem % 3_600) / 60,
        rem % 60
    )
}

/// One board square or side-to-move letter as the common formats write it: `-` `.` empty,
/// `X` `x` `B` `b` `0` `*` black, `O` `o` `W` `w` `1` white; in the engine's letters.
fn board_char(c: char) -> Option<char> {
    match c {
        '-' | '.' => Some('-'),
        'X' | 'x' | 'B' | 'b' | '0' | '*' => Some('x'),
        'O' | 'o' | 'W' | 'w' | '1' => Some('o'),
        _ => None,
    }
}

/// A board written from the start of some line as 64 squares (a1, b1 … h8) and the side to move,
/// spaces and line breaks allowed anywhere in it. Returns it in the engine's letters together with
/// the rest of the text, where the moves played from it may follow.
fn find_board(text: &str) -> Option<(String, String)> {
    let line_starts = std::iter::once(0).chain(text.match_indices('\n').map(|(i, _)| i + 1));
    for start in line_starts {
        let mut board = String::new();
        for (i, c) in text[start..].char_indices() {
            if c.is_whitespace() {
                continue;
            }
            match board_char(c) {
                Some(b) if board.len() < 64 || b != '-' => board.push(b),
                _ => break,
            }
            if board.len() == 65 {
                let end = start + i + c.len_utf8();
                return Some((board, format!("{}\n{}", &text[..start], &text[end..])));
            }
        }
    }
    None
}

/// Othello Quest's saved game (JSON): the moves of `position.moves[].m`, in order.
fn quest_moves(text: &str) -> Option<String> {
    use serde_json::Value;
    fn moves(v: &Value) -> Option<&Vec<Value>> {
        match v {
            Value::Object(m) => m
                .get("moves")
                .and_then(Value::as_array)
                .filter(|a| a.iter().any(|e| e.get("m").is_some()))
                .or_else(|| m.values().find_map(moves)),
            Value::Array(a) => a.iter().find_map(moves),
            _ => None,
        }
    }
    let v: Value = serde_json::from_str(text.trim()).ok()?;
    let kifu: String = moves(&v)?
        .iter()
        .filter_map(|e| e.get("m")?.as_str())
        .map(str::to_lowercase)
        .filter(|m| m.len() == 2 && m != "pa" && m != "ps")
        .collect();
    (!kifu.is_empty()).then_some(kifu)
}

fn parse_ggf(text: &str) -> Option<(Option<String>, String)> {
    let body = {
        let start = text.find("(;")?;
        let rest = &text[start + 2..];
        let end = rest.find(";)").unwrap_or(rest.len());
        &rest[..end]
    };
    let mut start_pos: Option<String> = None;
    let mut kifu = String::new();
    let bytes: Vec<char> = body.chars().collect();
    let mut i = 0;
    while i < bytes.len() {
        if !bytes[i].is_ascii_uppercase() {
            i += 1;
            continue;
        }
        let name_start = i;
        while i < bytes.len() && bytes[i].is_ascii_uppercase() {
            i += 1;
        }
        let name: String = bytes[name_start..i].iter().collect();
        if i >= bytes.len() || bytes[i] != '[' {
            continue;
        }
        i += 1;
        let val_start = i;
        while i < bytes.len() && bytes[i] != ']' {
            i += 1;
        }
        let value: String = bytes[val_start..i].iter().collect();
        i += 1;
        match name.as_str() {
            "BO" => {
                let c: Vec<char> = value
                    .trim_start_matches('8')
                    .chars()
                    .filter(|c| !c.is_whitespace())
                    .collect();
                if c.len() == 65 {
                    start_pos = Some(c.into_iter().collect());
                }
            }
            "B" | "W" => {
                let mv = value.split('/').next().unwrap_or("").trim().to_lowercase();
                if mv.len() == 2 && mv != "pa" {
                    kifu.push_str(&mv);
                }
            }
            _ => {}
        }
    }
    (start_pos.is_some() || !kifu.is_empty()).then_some((start_pos, kifu))
}

fn extract_kifu(text: &str) -> String {
    let chars: Vec<char> = text.to_lowercase().chars().collect();
    let mut s = String::new();
    let mut i = 0;
    while i < chars.len() {
        if ('a'..='h').contains(&chars[i])
            && i + 1 < chars.len()
            && ('1'..='8').contains(&chars[i + 1])
        {
            s.push(chars[i]);
            s.push(chars[i + 1]);
            i += 2;
        } else {
            i += 1;
        }
    }
    s
}

fn load_kifu_into(app: &State<App>, text: &str) -> Result<GameView, String> {
    if let Some(loaded) = game_from_text(text) {
        let mut game = app.game.lock().unwrap();
        *game = loaded;
        clock_loaded(app, &game);
        return Ok(view(&game));
    }
    let (start, s) = plain_record(text);
    if s.is_empty() && start.is_none() {
        return Err("err.record_not_found".into());
    }
    let loaded = match &start {
        Some(b) => Reversi::from_kifu_with_start(b, &s),
        None => Reversi::from_kifu(&s),
    }
    .map_err(|e| {
        eprintln!("cannot parse game record: {e}");
        "err.record_unreadable".to_string()
    })?;
    let mut game = app.game.lock().unwrap();
    *game = loaded;
    clock_loaded(app, &game);
    Ok(view(&game))
}

/// A loaded record was played without this clock, so every ply of it counts as both times full.
fn clock_loaded(app: &State<App>, game: &Reversi) {
    let mut c = app.clocks.lock().unwrap();
    c.marks.clear();
    c.seek(game.move_count());
}

#[derive(Serialize)]
struct KifuFile {
    name: String,
    text: String,
}

/// A record file's text for the load dialog to preview; nothing is loaded. `None` when the dialog is closed.
#[tauri::command]
async fn read_kifu_file(handle: tauri::AppHandle) -> Result<Option<KifuFile>, String> {
    use tauri_plugin_dialog::DialogExt;
    let Some(path) = handle
        .dialog()
        .file()
        .add_filter(
            i18n::t("backend.filter.record"),
            &["ggf", "txt", "kifu", "json"],
        )
        .blocking_pick_file()
    else {
        return Ok(None);
    };
    let p = path.into_path().map_err(|e| e.to_string())?;
    // A record is a few kilobytes; anything near a megabyte is not one and would choke the text field.
    if std::fs::metadata(&p).map_err(|e| e.to_string())?.len() > 1 << 20 {
        return Err("err.record_file_too_big".into());
    }
    let bytes = std::fs::read(&p).map_err(|e| e.to_string())?;
    Ok(Some(KifuFile {
        name: p
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default(),
        // Notepad may start a file with a byte order mark.
        text: String::from_utf8_lossy(&bytes)
            .trim_start_matches('\u{feff}')
            .to_string(),
    }))
}

#[tauri::command(async)]
fn load_kifu_text(app: State<App>, text: String) -> Result<GameView, String> {
    load_kifu_into(&app, &text)
}

/// A position made in the board editor: no moves yet, and a side with no move passes at once.
#[tauri::command(async)]
fn load_board(app: State<App>, board: String) -> Result<GameView, String> {
    let loaded = board_game(&board)?;
    if let Some(e) = app.engine.lock().unwrap().as_mut() {
        e.clear_tables();
    }
    let mut game = app.game.lock().unwrap();
    *game = loaded;
    clock_loaded(&app, &game);
    Ok(view(&game))
}

fn board_game(board: &str) -> Result<Reversi, String> {
    let mut game = Reversi::from_string(board).map_err(|_| "err.record_unreadable".to_string())?;
    auto_pass(&mut game);
    Ok(game)
}

#[derive(Serialize)]
struct KifuFrame {
    cells: Vec<u8>,
    last: Option<u8>,
    black: u8,
    white: u8,
    turn: &'static str,
}

#[derive(Serialize)]
struct BookMoveView {
    pos: u8,
    value: f32,
    games: u32,
}

#[derive(Serialize)]
struct BookNodeView {
    cells: Vec<u8>,
    player: String,
    black: u8,
    white: u8,
    moves: Vec<BookMoveView>,
    learned: bool,
    value: Option<f32>,
    depth: Option<u8>,
    size: usize,
    learned_size: usize,
}

#[tauri::command]
async fn book_node(app: State<'_, App>, kifu: String) -> Result<BookNodeView, String> {
    let game = if kifu.trim().is_empty() {
        Reversi::new()
    } else {
        game_from_text(&kifu).ok_or("err.record_parse_failed")?
    };
    let b = game.board;
    let player = game.player();
    let eng = app.engine.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let mut guard = eng.lock().unwrap();
        let e = guard.as_mut().ok_or("err.engine_not_ready")?;
        let (moves, learned) = e.book_node(&b).unwrap_or((Vec::new(), false));
        let entry = e.book_entry(&b);
        Ok(BookNodeView {
            value: entry.map(|(v, _, _)| v),
            depth: entry.map(|(_, _, d)| d),
            cells: cells_of(&b),
            player: color_name(player).into(),
            black: b.black.count_ones() as u8,
            white: b.white.count_ones() as u8,
            moves: moves
                .into_iter()
                .map(|(p, value, games)| BookMoveView {
                    pos: p.index(),
                    value,
                    games,
                })
                .collect(),
            learned,
            size: e.book_size(),
            learned_size: e.learned_size(),
        })
    })
    .await
    .map_err(|e| e.to_string())?
}

#[derive(Serialize)]
struct KifuPreview {
    /// What the text was read as: `moves`, `board`, `board_moves`, `ggf` or `quest`.
    format: &'static str,
    frames: Vec<KifuFrame>,
}

#[tauri::command(async)]
fn preview_kifu(text: String) -> Result<KifuPreview, String> {
    let (mut game, format) = read_record(&text).ok_or("err.record_parse_failed")?;
    let line = game.line();
    while game.move_count() > 0 {
        game.undo().map_err(|e| format!("{e:?}"))?;
    }
    let mut b = game.board;

    let frame = |b: &Board, last: Option<u8>| KifuFrame {
        cells: cells_of(b),
        last,
        black: b.black.count_ones() as u8,
        white: b.white.count_ones() as u8,
        turn: color_name(b.player()),
    };

    let mut out = vec![frame(&b, None)];
    for e in line {
        match e {
            Some(p) => {
                b.make_move(p).map_err(|e| format!("{e:?}"))?;
                out.push(frame(&b, Some(p.index())));
            }
            None => {
                b.pass();
                out.push(frame(&b, None));
            }
        }
    }
    Ok(KifuPreview {
        format,
        frames: out,
    })
}

fn take_handoff_kifu() -> Option<String> {
    let path = std::env::temp_dir().join("kuroobi_handoff.txt");
    let s = std::fs::read_to_string(&path).ok()?;
    let _ = std::fs::remove_file(&path);
    (!s.trim().is_empty()).then_some(s)
}

fn game_from_text(text: &str) -> Option<Reversi> {
    read_record(text).map(|(game, _)| game)
}

/// The game in `text` and the format it was read as (the names `KifuPreview::format` uses).
fn read_record(text: &str) -> Option<(Reversi, &'static str)> {
    if let Some((start, kifu)) = parse_ggf(text) {
        let game = match &start {
            Some(b) => Reversi::from_kifu_with_start(b, &kifu).ok(),
            None => Reversi::from_kifu(&kifu).ok(),
        };
        return game.map(|g| (g, "ggf"));
    }
    if let Some(kifu) = quest_moves(text) {
        return Reversi::from_kifu(&kifu).ok().map(|g| (g, "quest"));
    }
    let (start, kifu) = plain_record(text);
    match &start {
        Some(b) => Reversi::from_kifu_with_start(b, &kifu).ok().map(|g| {
            (
                g,
                if kifu.is_empty() {
                    "board"
                } else {
                    "board_moves"
                },
            )
        }),
        None if kifu.is_empty() => None,
        None => Reversi::from_kifu(&kifu).ok().map(|g| (g, "moves")),
    }
}

fn plain_record(text: &str) -> (Option<String>, String) {
    match find_board(text) {
        Some((board, rest)) => (Some(board), extract_kifu(&rest)),
        None => (None, extract_kifu(text)),
    }
}

fn ggs_tx(app: &State<App>) -> Result<std::sync::mpsc::Sender<ggs::Cmd>, String> {
    app.ggs
        .lock()
        .unwrap()
        .as_ref()
        .map(|h| h.tx.clone())
        .ok_or_else(|| "err.ggs_session_not_started".into())
}

fn ggs_send(app: &State<App>, cmd: ggs::Cmd) -> Result<(), String> {
    ggs_tx(app)?.send(cmd).map_err(|e| e.to_string())
}

#[tauri::command(async)]
fn ggs_connect(
    app: State<App>,
    login: String,
    pw: String,
    server: Option<String>,
) -> Result<(), String> {
    if login.trim().is_empty() || pw.is_empty() {
        return Err("err.login_and_password_required".into());
    }
    let tx = ggs_tx(&app)?;
    let cmd = ggs::Cmd::Connect {
        login: login.trim().to_string(),
        pw,
        server: server.unwrap_or_default(),
    };
    fs::release_then(&app, move || {
        let _ = tx.send(cmd);
    })
}

#[tauri::command(async)]
fn ggs_accounts() -> Vec<ggs::SavedAccount> {
    ggs::saved_accounts()
}

#[tauri::command(async)]
fn ggs_connect_saved(app: State<App>, server: String, login: String) -> Result<(), String> {
    let pw = ggs::account_password(&server, &login)
        .ok_or_else(|| "err.saved_password_missing".to_string())?;
    let tx = ggs_tx(&app)?;
    fs::release_then(&app, move || {
        let _ = tx.send(ggs::Cmd::Connect { login, pw, server });
    })
}

/// Logs out and back in as a saved account; unlike a logout, auto-login stays on.
#[tauri::command(async)]
fn ggs_switch_account(app: State<App>, server: String, login: String) -> Result<(), String> {
    let pw = ggs::account_password(&server, &login)
        .ok_or_else(|| "err.saved_password_missing".to_string())?;
    ggs_send(&app, ggs::Cmd::Disconnect)?;
    ggs_send(&app, ggs::Cmd::Connect { login, pw, server })
}

#[tauri::command(async)]
fn ggs_forget_account(server: String, login: String) {
    ggs::forget_account(&server, &login);
}

#[tauri::command(async)]
fn ggs_servers() -> Vec<ggs::SavedServer> {
    ggs::saved_servers()
}

#[tauri::command(async)]
fn ggs_save_server(old: String, name: String, addr: String, public: bool) -> Result<(), String> {
    ggs::save_server(&old, &name, &addr, public)
}

#[tauri::command(async)]
fn ggs_forget_server(addr: String) {
    ggs::forget_server(&addr);
}

#[tauri::command(async)]
fn ggs_auto_account() -> Option<(String, String)> {
    ggs::auto_key()
}

#[tauri::command(async)]
fn ggs_set_auto_account(server: String, login: String) {
    ggs::set_auto(&server, &login);
}

#[tauri::command(async)]
fn set_backend_strings(strings: std::collections::HashMap<String, String>) {
    i18n::set(strings);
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
fn ggs_disconnect(app: State<App>) -> Result<(), String> {
    ggs::clear_auto();
    ggs_send(&app, ggs::Cmd::Disconnect)
}

#[tauri::command(async)]
fn ggs_raw(app: State<App>, cmd: String) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::Raw(cmd))
}

#[tauri::command(async)]
fn ggs_ask(
    app: State<App>,
    gtype: String,
    time: String,
    opponent: String,
    rated: bool,
) -> Result<(), String> {
    ggs_send(
        &app,
        ggs::Cmd::Ask {
            gtype,
            time,
            opponent,
            rated,
        },
    )
}

/// Why the opponent's decline formula turns this request away, laid out; `None` when it does not
/// (or that cannot be told yet).
#[tauri::command(async)]
fn ggs_unfit(
    app: State<App>,
    gtype: String,
    time: String,
    opponent: String,
    rated: bool,
) -> Option<ggs::UnfitView> {
    let snap = ggs_snap_arc(&app)?;
    let s = snap.lock().unwrap();
    ggs::unfit_view(&s, &gtype, &time, &opponent, rated)
}

#[tauri::command(async)]
fn ggs_accept(app: State<App>, id: String) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::Accept(id))
}

#[tauri::command(async)]
fn ggs_decline(app: State<App>, id: String) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::Decline(id))
}

#[tauri::command(async)]
fn ggs_finger(app: State<App>, name: String) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::Finger(name))
}

#[tauri::command(async)]
fn ggs_who(app: State<App>) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::Who)
}

#[tauri::command(async)]
fn ggs_top(app: State<App>, gtype: String, n: u32) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::Top { gtype, n })
}

#[tauri::command(async)]
fn ggs_rank(app: State<App>, gtype: String, name: String) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::Rank { gtype, name })
}

#[tauri::command(async)]
fn ggs_close_match(app: State<App>, id: String) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::CloseMatch(id))
}

#[tauri::command(async)]
fn ggs_watch(app: State<App>, id: String, on: bool) -> Result<(), String> {
    let cmd = if on {
        ggs::Cmd::Watch(id)
    } else {
        ggs::Cmd::Unwatch(id)
    };
    ggs_send(&app, cmd)
}

#[tauri::command(async)]
fn ggs_ack(app: State<App>) -> Result<(), String> {
    let snap = ggs_snap_arc(&app).ok_or("err.ggs_not_connected")?;
    let mut s = snap.lock().unwrap();
    s.notice.clear();
    s.fetched_ggf = None;
    Ok(())
}

#[tauri::command(async)]
fn ggs_look(app: State<App>, id: String) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::Look(id))
}

#[tauri::command(async)]
fn ggs_chat(app: State<App>, target: String, text: String) -> Result<(), String> {
    if target.trim().is_empty() || text.trim().is_empty() {
        return Err("err.chat_target_and_text_required".into());
    }
    ggs_send(
        &app,
        ggs::Cmd::Chat {
            target: target.trim().into(),
            text: text.trim().into(),
        },
    )
}

#[tauri::command(async)]
fn ggs_match_cmd(app: State<App>, id: String, verb: String, arg: String) -> Result<(), String> {
    const ALLOWED: [&str; 5] = ["undo", "abort", "break", "resign", "tell"];
    if !ALLOWED.contains(&verb.as_str()) {
        return Err(format!("err.unsupported_verb|verb={verb}"));
    }
    ggs_send(&app, ggs::Cmd::MatchCmd { id, verb, arg })
}

#[tauri::command(async)]
fn ggs_set_formula(app: State<App>, kind: String, expr: String) -> Result<(), String> {
    if kind != "aform" && kind != "dform" {
        return Err(format!("err.bad_formula_kind|kind={kind}"));
    }
    ggs_send(&app, ggs::Cmd::SetFormula { kind, expr })
}

#[tauri::command(async)]
fn ggs_set_list(app: State<App>, list: String, name: String, on: bool) -> Result<(), String> {
    if !["notify", "track", "ignore"].contains(&list.as_str()) {
        return Err(format!("err.bad_list|list={list}"));
    }
    if name.is_empty() || name.chars().any(char::is_whitespace) {
        return Err("err.bad_name".into());
    }
    ggs_send(&app, ggs::Cmd::SetList { list, name, on })
}

#[tauri::command(async)]
fn ggs_notices_seen(app: State<App>, seq: u64) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::NoticesSeen(seq))
}

#[tauri::command(async)]
fn ggs_set_info(app: State<App>, text: String) -> Result<(), String> {
    if text.contains(['\n', '\r']) || text.len() > 1024 {
        return Err("err.info_invalid".into());
    }
    ggs_send(&app, ggs::Cmd::SetInfo(text.trim().to_string()))
}

#[tauri::command(async)]
fn ggs_change_password(app: State<App>, old: String, new: String, id: u64) -> Result<(), String> {
    let bad = |p: &str| p.is_empty() || p.chars().any(char::is_whitespace);
    if bad(&old) || bad(&new) {
        return Err("err.password_spaces".into());
    }
    ggs_send(&app, ggs::Cmd::ChangePassword { old, new, id })
}

#[tauri::command(async)]
fn ggs_list_stored(app: State<App>) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::ListStored)
}

#[tauri::command(async)]
fn ggs_list_matches(app: State<App>) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::ListMatches)
}

#[tauri::command(async)]
fn ggs_resume_stored(app: State<App>, id: String) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::ResumeStored(id))
}

#[tauri::command(async)]
fn ggs_history(app: State<App>, name: String) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::History(name))
}

#[tauri::command(async)]
fn ggs_chat_seen(app: State<App>, at: u64) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::ChatSeen(at))
}

#[tauri::command(async)]
fn ggs_set_auto_play(app: State<App>, on: bool) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::SetAutoPlay(on))
}

#[tauri::command(async)]
fn ggs_set_open(app: State<App>, on: bool) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::SetOpen(on))
}

#[tauri::command(async)]
fn ggs_set_open_requests(app: State<App>, on: bool) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::SetOpenRequests(on))
}

#[tauri::command(async)]
fn ggs_set_watch_analysis(app: State<App>, on: bool) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::SetWatchAnalysis(on))
}

#[tauri::command(async)]
fn ggs_set_td_join(
    app: State<App>,
    on: bool,
    kinds: Vec<String>,
    from_any: bool,
    from_director: bool,
    players: Vec<String>,
) -> Result<(), String> {
    let j = ggs::TdJoin {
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
    ggs_send(&app, ggs::Cmd::SetTdJoin(j))
}

#[tauri::command(async)]
fn ggs_set_ponder(app: State<App>, on: bool) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::SetPonder(on))
}

#[tauri::command(async)]
fn ggs_set_log_channel(app: State<App>, channel: String) -> Result<(), String> {
    if !ggs::valid_log_channel(&channel) {
        return Err("err.bad_log_channel".into());
    }
    ggs_send(&app, ggs::Cmd::SetLogChannel(channel))
}

#[tauri::command(async)]
fn ggs_set_use_book(app: State<App>, on: bool) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::SetUseBook(on))
}

#[tauri::command(async)]
fn ggs_set_book_tolerance(app: State<App>, discs: f32) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::SetBookTolerance(discs))
}

#[tauri::command(async)]
fn ggs_set_learn(app: State<App>, on: bool) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::SetLearn(on))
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
fn ggs_set_standby(app: State<App>, cfg: ggs::StandbyCfg) -> Result<(), String> {
    ggs_send(&app, ggs::Cmd::SetStandby(cfg))
}

#[tauri::command(async)]
fn ggs_snapshot(app: State<App>) -> Result<ggs::Snapshot, String> {
    if let Ok(v) = std::env::var("KUROOBI_GGS_DEMO") {
        let mut s = ggs::demo_snapshot();
        if v == "empty" {
            s.matches.clear();
            s.ongoing.clear();
            s.offers.clear();
            s.stored.clear();
        }
        return Ok(s);
    }
    let snap = ggs_snap_arc(&app).ok_or_else(|| "err.ggs_session_not_started".to_string())?;
    let s = snap.lock().unwrap().clone();
    Ok(s)
}

#[tauri::command(async)]
fn ggs_results(app: State<App>) -> Result<Vec<ggs::GameResult>, String> {
    if std::env::var("KUROOBI_GGS_DEMO").is_ok() {
        return Ok(ggs::demo_snapshot().results.to_vec());
    }
    let snap = ggs_snap_arc(&app).ok_or_else(|| "err.ggs_session_not_started".to_string())?;
    let results = snap.lock().unwrap().results.clone();
    Ok(results.to_vec())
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

#[tauri::command(async)]
fn ggs_autoview() -> String {
    std::env::var("KUROOBI_GGS_AUTOVIEW").unwrap_or_default()
}

#[tauri::command]
async fn ggs_save_log(handle: tauri::AppHandle, text: String) -> Result<Option<String>, String> {
    use tauri_plugin_dialog::DialogExt;
    if text.is_empty() {
        return Err("err.log_empty".into());
    }
    let Some(path) = handle
        .dialog()
        .file()
        .add_filter(i18n::t("backend.filter.log"), &["log", "txt"])
        .set_file_name("ggs-log.txt")
        .blocking_save_file()
    else {
        return Ok(None);
    };
    let p = path.into_path().map_err(|e| e.to_string())?;
    std::fs::write(&p, text).map_err(|e| e.to_string())?;
    Ok(Some(p.display().to_string()))
}

#[tauri::command]
async fn ggs_save_kifu(
    handle: tauri::AppHandle,
    kifu: String,
    name: String,
) -> Result<Option<String>, String> {
    use tauri_plugin_dialog::DialogExt;
    if kifu.is_empty() {
        return Err("err.record_empty".into());
    }
    let Some(path) = handle
        .dialog()
        .file()
        .add_filter(i18n::t("backend.filter.record"), &["ggf", "txt", "kifu"])
        .set_file_name(format!("{name}.txt"))
        .blocking_save_file()
    else {
        return Ok(None);
    };
    let p = path.into_path().map_err(|e| e.to_string())?;
    std::fs::write(&p, format!("{kifu}\n")).map_err(|e| e.to_string())?;
    Ok(Some(p.display().to_string()))
}

fn main() {
    let no_control = std::env::args().any(|a| a == "--no-control");
    hold_off_app_nap();
    let initial = take_handoff_kifu()
        .as_deref()
        .and_then(game_from_text)
        .unwrap_or_default();
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_notification::init())
        .manage(App {
            game: Mutex::new(initial),
            clocks: Mutex::new(Clocks::default()),
            engine: Arc::new(Mutex::new(None)),
            stop: Arc::new(Mutex::new(None)),
            ggs: Mutex::new(None),
            fs: Mutex::new(None),
            learn_on: Mutex::new(true),
            activity: Arc::new(Mutex::new(Activity::default())),
            cpu_meter: Mutex::new(None),
        })
        .setup(move |app| {
            let st = app.state::<App>();
            let act = st.activity.clone();
            play::learner().hold_while(
                "local",
                Arc::new(move || act.lock().unwrap().local.is_some()),
            );
            if std::env::var("KUROOBI_GGS_DEMO").is_ok() {
                return Ok(());
            }
            let handle = ggs::spawn(
                Arc::new(GuiHost {
                    app: app.handle().clone(),
                    activity: st.activity.clone(),
                }),
                st.stop.clone(),
            );
            let fs_handle = flipsight::manager::spawn(Arc::new(fs::FsHost {
                app: app.handle().clone(),
            }));
            let fs_tx = fs_handle.tx.clone();
            *st.fs.lock().unwrap() = Some(fs_handle);
            // Only one of GGS and FlipSight connects at launch: the one used last.
            let fs_first = flipsight::manager::connects_at_launch();
            let force = std::env::var("KUROOBI_GGS_AUTOCONNECT").is_ok();
            let demo = std::env::var("KUROOBI_AUTOPLAY").is_ok()
                || std::env::var("KUROOBI_GGS_AUTOVIEW").is_ok();
            let login = if (force || (!demo && !fs_first)) && !ggs::session_locked_by_other() {
                ggs::auto_account()
            } else {
                None
            };
            let tx = handle.tx.clone();
            // Auto-accept would take games it cannot play, so no weights means no auto login.
            preload_engine(
                st.engine.clone(),
                st.stop.clone(),
                st.activity.clone(),
                move || {
                    remember_found_weights();
                    if let Some((server, login, pw)) = login {
                        let _ = tx.send(ggs::Cmd::Connect { login, pw, server });
                    } else if fs_first && !demo {
                        let _ = fs_tx.send(flipsight::manager::Cmd::ConnectSaved);
                    }
                },
            );
            if force {
                if let Ok(id) = std::env::var("KUROOBI_GGS_AUTOLOOK") {
                    let tx = handle.tx.clone();
                    std::thread::spawn(move || {
                        std::thread::sleep(std::time::Duration::from_secs(12));
                        let _ = tx.send(ggs::Cmd::Look(id));
                    });
                }
                if let Ok(ids) = std::env::var("KUROOBI_GGS_AUTOWATCH") {
                    let tx = handle.tx.clone();
                    std::thread::spawn(move || {
                        std::thread::sleep(std::time::Duration::from_secs(12));
                        if ids.trim() == "auto" {
                            let _ = tx.send(ggs::Cmd::ListMatches);
                        } else {
                            for id in ids.split(',').filter(|s| !s.trim().is_empty()) {
                                let _ = tx.send(ggs::Cmd::Watch(id.trim().to_string()));
                            }
                        }
                    });
                }
            }
            *app.state::<App>().ggs.lock().unwrap() = Some(handle);
            control::init(app.handle().clone(), no_control);
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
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
            set_backend_strings,
            clocks,
            set_clock,
            run_clock,
            state,
            new_game,
            play,
            undo,
            goto,
            set_levels,
            set_use_book,
            set_book_tolerance,
            local_threads,
            set_local_threads,
            hash_sizes,
            set_hash_sizes,
            activity_status,
            set_learn,
            learn_game,
            learn_log,
            learn_undo,
            has_book,
            engine_ready,
            book_node,
            autoplay,
            theme_override,
            lang_override,
            system_lang,
            resource_status,
            pick_resource,
            set_resource,
            stop_search,
            think,
            apply_move,
            analyze_live,
            eval_at,
            export_kifu,
            save_kifu_text,
            read_kifu_file,
            load_kifu_text,
            load_board,
            preview_kifu,
            js_log,
            ggs_connect,
            ggs_accounts,
            ggs_connect_saved,
            ggs_set_info,
            ggs_set_list,
            ggs_notices_seen,
            ggs_change_password,
            ggs_forget_account,
            ggs_servers,
            ggs_save_server,
            ggs_forget_server,
            ggs_auto_account,
            ggs_set_auto_account,
            ggs_switch_account,
            ggs_disconnect,
            ggs_raw,
            ggs_ask,
            ggs_accept,
            ggs_decline,
            ggs_finger,
            ggs_who,
            ggs_top,
            ggs_rank,
            ggs_watch,
            ggs_close_match,
            ggs_look,
            ggs_ack,
            ggs_chat,
            ggs_match_cmd,
            ggs_set_formula,
            ggs_list_stored,
            ggs_list_matches,
            ggs_resume_stored,
            ggs_history,
            ggs_chat_seen,
            ggs_set_auto_play,
            ggs_set_open,
            ggs_set_open_requests,
            ggs_set_watch_analysis,
            ggs_set_td_join,
            ggs_set_ponder,
            ggs_set_log_channel,
            ggs_set_use_book,
            ggs_set_book_tolerance,
            ggs_set_learn,
            ggs_set_standby,
            ggs_snapshot,
            ggs_results,
            ggs_unfit,
            ggs_autoview,
            env_overrides,
            ggs_save_kifu,
            ggs_save_log,
            control_info,
            set_control,
            control_reply
        ])
        .build(tauri::generate_context!())
        .expect("tauri build")
        .run(|_, e| {
            if let tauri::RunEvent::Exit = e {
                control::stop();
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_goes_back_with_the_record() {
        use kuroobi::Color::{Black, White};
        let mut c = Clocks::default();
        c.reset(600);
        // Untimed plies before the clock ran (a loaded record) count as full.
        c.black = 500.0;
        c.moved(Black, 0, 1);
        c.white = 450.0;
        c.moved(White, 1, 3); // a move followed by a pass
        c.seek(2);
        assert_eq!(
            (c.black, c.white),
            (500.0, 450.0),
            "the ply after the move but before the pass"
        );
        c.seek(1);
        assert_eq!((c.black, c.white), (500.0, 600.0));
        c.seek(0);
        assert_eq!((c.black, c.white), (600.0, 600.0));
        // Going forward again finds the times the record had.
        c.seek(3);
        assert_eq!((c.black, c.white), (500.0, 450.0));
        // A new move from an earlier ply drops the later times.
        c.seek(1);
        c.white = 300.0;
        c.moved(White, 1, 2);
        assert_eq!(c.marks.len(), 3);
        c.seek(2);
        assert_eq!(c.white, 300.0);
    }

    #[test]
    fn clock_runs_only_while_played() {
        use kuroobi::Color::Black;
        let mut c = Clocks::default();
        c.reset(600);
        assert!(
            c.turn_started.is_none(),
            "a reset clock waits for the game to start"
        );
        c.run(true, Black);
        assert!(c.turn_started.is_some());
        c.run(false, Black);
        assert!(c.turn_started.is_none());
        assert!(c.black <= 600.0);
    }

    #[test]
    fn shape_and_absence_are_different_errors() {
        assert_eq!(
            setup_error("eval weights/nnue-h64.bin: accumulator width mismatch".into()),
            "err.eval_weights_shape|path=weights/nnue-h64.bin"
        );
        assert_eq!(
            setup_error("eval weights/x.bin: No such file or directory (os error 2)".into()),
            "err.eval_weights_missing|path=weights/x.bin"
        );
        assert_eq!(
            setup_error(
                "endgame weights/endgame.zst: No such file or directory (os error 2)".into()
            ),
            "err.endgame_weights_missing|path=weights/endgame.zst"
        );
    }

    #[test]
    fn reads_start_position_and_kifu() {
        let start = Board::new().to_string();
        let text = format!("{start}\nf5d6c3\n");
        assert!(find_board(&text).is_some());
        let g = game_from_text(&text).expect("parses");
        assert_eq!(g.move_count(), 3);
    }

    #[test]
    fn plain_kifu_still_works() {
        assert!(find_board("f5d6c3").is_none());
        let g = game_from_text("f5d6c3").expect("parses");
        assert_eq!(g.move_count(), 3);
    }

    #[test]
    fn reads_start_from_ggf() {
        let start = Board::new().to_string();
        let text = format!("(;GM[Othello]PC[GGS/os]BO[8 {start}]B[F5]W[D6];)");
        let g = game_from_text(&text).expect("parses");
        assert_eq!(g.move_count(), 2);
    }

    // The board alone, board + moves, and Othello Quest forms.
    #[test]
    fn reads_a_board_alone_in_any_letters() {
        let a =
            game_from_text("------------------XO------XXX------OXX-----O-------------------- O")
                .expect("parses");
        let b = game_from_text(
            "........\n........\n..01....\n..000...\n...100..\n...1....\n........\n........\nw",
        )
        .expect("parses");
        assert_eq!(
            (a.move_count(), a.board.black, a.board.white),
            (0, b.board.black, b.board.white)
        );
        assert_eq!(color_name(a.board.player()), "white");
    }

    #[test]
    fn an_edited_board_whose_side_cannot_move_starts_with_its_pass() {
        let g = board_game("----O-------------X-X-----------------------------O------X------ O")
            .expect("parses");
        assert_eq!(g.line(), vec![None]);
        assert_eq!(color_name(g.board.player()), "black");
        let dead = board_game(&format!("{}x", "-".repeat(64))).expect("parses");
        assert!(dead.is_game_over() && dead.move_count() == 0);
    }

    #[test]
    fn reads_a_board_then_moves_and_skips_move_numbers() {
        let g = game_from_text(
            "---------------------------OX------OXX-----O-------------------- X c3d3c4f4f6f3",
        )
        .expect("parses");
        assert_eq!(g.move_count(), 6);
        let p = game_from_text("F5 f4 2. F3 g4 3. H3 f6 4. G5 g6").expect("parses");
        assert_eq!(p.move_count(), 8);
    }

    #[test]
    fn reads_othello_quest_json() {
        let q = r#"{"name":"player","args":[{"gtype":"reversi1","position":{"moves":[{"t":1,"m":"e6"},{"t":218,"m":"f6"},{"t":639,"m":"f5"},{"t":467,"m":"d6"}]},"finished":false}]}"#;
        assert_eq!(game_from_text(q).expect("parses").move_count(), 4);
    }

    #[test]
    fn reads_a_ggf_with_passes_to_the_end() {
        let ggf = "(;GM[Othello]PC[]PB[b_player]PW[w_player]RE[-32]TI[0]TY[8]BO[8 ---------------------------O*------*O--------------------------- *]B[E6]W[F6]B[F5]W[D6]B[C3]W[G4]B[C6]W[F4]B[H4]W[F3]B[G5]W[E3]B[D3]W[C4]B[C5]W[G6]B[H6]W[H3]B[G3]W[E2]B[E1]W[D7]B[D8]W[B3]B[B5]W[F7]B[F8]W[D2]B[D1]W[C7]B[A3]W[H5]B[H2]W[C8]B[F2]W[E8]B[B8]W[E7]B[B4]W[A4]B[A6]W[A5]B[B6]W[H7]B[H8]W[G8]B[G7]W[A8]B[PA]W[A7]B[PA]W[B7]B[PA]W[A2]B[B2]W[G2]B[F1]W[H1]B[PA]W[A1]B[C2]W[G1]B[B1]W[C1];)";
        let g = game_from_text(ggf).expect("parses");
        assert_eq!(g.board.black.count_ones() + g.board.white.count_ones(), 64);
    }

    #[test]
    fn text_with_neither_board_nor_moves_is_no_record() {
        assert!(game_from_text("hello there").is_none());
    }

    #[test]
    fn drawn_opening_round_trips() {
        let mut drawn = Reversi::new();
        for _ in 0..5 {
            let p = drawn.board.movable_iter().next().unwrap();
            drawn.make_move(p).unwrap();
        }
        let start = drawn.board.to_string();
        let mut kifu = String::new();
        for _ in 0..3 {
            let p = drawn.board.movable_iter().next().unwrap();
            drawn.make_move(p).unwrap();
            kifu.push_str(&p.to_kifu().to_lowercase());
        }
        let g = game_from_text(&format!("{start}\n{kifu}")).expect("parses");
        assert_eq!(g.board.black, drawn.board.black);
        assert_eq!(g.board.white, drawn.board.white);
    }

    #[test]
    fn reads_ggf() {
        let ggf = "(;GM[Othello]PC[GGS/os]PB[nyanyan]RB[2658.9]PW[kestrel]RW[2585.8]\
                   BO[8 ---------------------------O*------*O--------------------------- *]\
                   B[F5]W[D6]B[C3];)";
        let g = game_from_text(ggf).expect("parses");
        assert_eq!(g.move_count(), 3);
        let plain = Reversi::from_kifu("f5d6c3").unwrap();
        assert_eq!(g.board.black, plain.board.black);
        assert_eq!(g.board.white, plain.board.white);
    }

    #[test]
    fn ggf_ignores_coordinates_inside_names() {
        let ggf = "(;GM[Othello]PB[player1]PW[a1ice]\
                   BO[8 ---------------------------O*------*O--------------------------- *]\
                   B[F5];)";
        let g = game_from_text(ggf).expect("parses");
        assert_eq!(g.move_count(), 1, "a1 / r1 in names are not moves");
    }

    #[test]
    fn ggf_round_trips_a_drawn_opening() {
        let mut drawn = Reversi::new();
        for _ in 0..5 {
            let p = drawn.board.movable_iter().next().unwrap();
            drawn.make_move(p).unwrap();
        }
        let bo = drawn.board.to_string().replace('X', "*");
        let mut tags = String::new();
        let mut black = bo.ends_with(" *");
        for _ in 0..3 {
            let p = drawn.board.movable_iter().next().unwrap();
            drawn.make_move(p).unwrap();
            tags.push_str(&format!(
                "{}[{}]",
                if black { "B" } else { "W" },
                p.to_kifu().to_uppercase()
            ));
            black = !black;
        }
        let ggf = format!("(;GM[Othello]BO[8 {bo}]{tags};)");
        let g = game_from_text(&ggf).expect("parses");
        assert_eq!(g.board.black, drawn.board.black);
        assert_eq!(g.board.white, drawn.board.white);
    }

    #[test]
    fn reads_ggf_from_ggs_archive() {
        let ggf = "(;GM[Othello]PC[GGS/os]DT[2026.07.30_17:36:36.MDT]PB[kuroobi]PW[fly]\
                   RB[1720]RW[1438.62]TI[15:00//02:00]TY[8]RE[+54.000]\
                   BO[8 -------- -------- -------- ---O*--- ---*O--- -------- -------- -------- *]\
                   B[E6]W[f4/-25.99/0.20]B[C3]W[d6/-25.99/0.04]B[F6]W[e7/-25.99/0.02];)";
        let g = game_from_text(ggf).expect("parses");
        assert_eq!(g.move_count(), 6);
        let plain = Reversi::from_kifu("e6f4c3d6f6e7").unwrap();
        assert_eq!(g.board.black, plain.board.black);
        assert_eq!(g.board.white, plain.board.white);
    }

    #[test]
    fn replays_a_whole_archived_game() {
        let ggf = "(;GM[Othello]PC[GGS/os]DT[2026.07.30_17:36:36.MDT]PB[kuroobi]PW[fly]RB[1720]RW[1438.62]TI[15:00//02:00]TY[8]RE[+54.000]BO[8 -------- -------- -------- ---O*--- ---*O--- -------- -------- -------- *]B[E6]W[f4/-25.99/0.20]B[C3]W[d6/-25.99/0.04]B[F6]W[e7/-25.99/0.02]B[F5]W[g5/-25.99]B[E3]W[g4/-28.23]B[C7]W[d3/24.23]B[F3]W[c4/0.23]B[C6]W[c5/-7.29]B[B4]W[b6/-7.81]B[D7]W[b5/-8.06]B[C2]W[a3/-7.84]B[F8]W[e8/-11.18]B[D8]W[c8/-15.07]B[B8]W[d2/-19.02]B[G3]W[e2/-19.46]B[A6]W[c1/-20.24]B[D1]W[e1/-20.44]B[F2]W[f1/-17.83]B[F7]W[h3/-18.89]B[A5]W[a7/-29.57]B[A8]W[b7/-35.51]B[G2]W[g8/-38.82]B[H8]W[g1/-45.44]B[B3]W[a4/-38.31]B[A2]W[b2]B[A1]W[b1]B[G7]W[g6]B[H6]W[h7]B[H5]W[h4]B[H2]W[pass]B[H1];)";
        let g = game_from_text(ggf).expect("parses");
        assert!(g.board.is_game_over(), "replays to the end of the game");
        let (b, w) = (
            g.board.black.count_ones() as i32,
            g.board.white.count_ones() as i32,
        );
        assert_eq!(b - w, 54, "disc difference matches RE");
        assert!(
            ggf.contains("W[pass]"),
            "this game contains an endgame pass"
        );
    }

    #[test]
    fn writes_ggf_that_reads_back() {
        let g = Reversi::from_kifu("e6f4c3d6f6e7").unwrap();
        let ggf = to_ggf(&g, "KUROOBI", "Player");
        assert!(ggf.contains("PB[KUROOBI]PW[Player]"), "{ggf}");
        assert!(ggf.contains("RE[?]"), "an unfinished game has no result");
        assert!(
            ggf.contains("B[E6]W[F4]"),
            "moves are upper case and coloured: {ggf}"
        );
        let back = game_from_text(&ggf).expect("parses");
        assert_eq!(back.board.black, g.board.black);
        assert_eq!(back.board.white, g.board.white);
    }

    #[test]
    fn writes_pass_and_result() {
        let src =
            "(;GM[Othello]BO[8 ---------------------------O*------*O--------------------------- *]\
                   B[E6]W[F4]B[C3]W[D6]B[F6]W[E7]B[F5]W[G5]B[E3]W[G4]B[C7]W[D3]B[F3]W[C4]\
                   B[C6]W[C5]B[B4]W[B6]B[D7]W[B5]B[C2]W[A3]B[F8]W[E8]B[D8]W[C8]B[B8]W[D2]\
                   B[G3]W[E2]B[A6]W[C1]B[D1]W[E1]B[F2]W[F1]B[F7]W[H3]B[A5]W[A7]B[A8]W[B7]\
                   B[G2]W[G8]B[H8]W[G1]B[B3]W[A4]B[A2]W[B2]B[A1]W[B1]B[G7]W[G6]B[H6]W[H7]\
                   B[H5]W[H4]B[H2]W[PASS]B[H1];)";
        let g = game_from_text(src).expect("parses");
        assert!(g.board.is_game_over());
        let ggf = to_ggf(&g, "a", "b");
        assert!(
            ggf.contains("W[PA]"),
            "dropping the pass would shift the side to move: {ggf}"
        );
        assert!(
            ggf.contains("RE[+54]"),
            "a finished game records the disc difference: {ggf}"
        );
        let back = game_from_text(&ggf).expect("parses");
        assert_eq!(back.board.black, g.board.black);
        assert_eq!(back.board.white, g.board.white);
    }

    #[test]
    fn writes_drawn_opening_start() {
        let mut drawn = Reversi::new();
        for _ in 0..5 {
            let p = drawn.board.movable_iter().next().unwrap();
            drawn.make_move(p).unwrap();
        }
        let start = drawn.board;
        let mut kifu = String::new();
        for _ in 0..4 {
            let p = drawn.board.movable_iter().next().unwrap();
            drawn.make_move(p).unwrap();
            kifu.push_str(&p.to_kifu());
        }
        let g = Reversi::from_kifu_with_start(&start.to_string(), &kifu).unwrap();
        let ggf = to_ggf(&g, "a", "b");
        assert!(
            ggf.contains(&format!("BO[8 {}", ggf_squares(&start))),
            "the start position is missing: {ggf}"
        );
        let back = game_from_text(&ggf).expect("parses");
        assert_eq!(back.board.black, g.board.black);
        assert_eq!(back.board.white, g.board.white);
    }

    #[test]
    fn tells_the_format_it_read() {
        let fmt = |t: &str| read_record(t).map(|(_, f)| f);
        assert_eq!(fmt("f5d6c3"), Some("moves"));
        assert_eq!(fmt("(;GM[Othello]B[F5]W[D6];)"), Some("ggf"));
        assert_eq!(fmt(r#"{"moves":[{"m":"f5"},{"m":"d6"}]}"#), Some("quest"));
        let board = board_line(&Board::new());
        assert_eq!(fmt(&board), Some("board"));
        assert_eq!(fmt(&format!("{board}\nf5d6")), Some("board_moves"));
    }

    #[test]
    fn board_and_moves_read_back_from_an_edited_start() {
        let mut start = Reversi::from_kifu("f5d6c3d3").unwrap();
        let p = start.board.movable_iter().next().unwrap();
        let mut g = Reversi::from_string(&start.board.to_string()).unwrap();
        g.make_move(p).unwrap();
        start.make_move(p).unwrap();
        let text = format!("{}\n{}", board_line(&start_board(&g)), p.to_kifu());
        let (back, fmt) = read_record(&text).expect("parses");
        assert_eq!(fmt, "board_moves");
        assert_eq!(back.move_count(), 1);
        assert_eq!(
            (back.board.black, back.board.white),
            (g.board.black, g.board.white)
        );
        let (shown, fmt) = read_record(&board_line(&g.board)).expect("parses");
        assert_eq!(fmt, "board");
        assert_eq!(
            shown.board.player, g.board.player,
            "the side to move survives"
        );
    }

    #[test]
    fn ggf_keeps_the_moves_ahead_of_the_shown_one() {
        let mut g = Reversi::from_kifu("e6f4c3d6f6e7").unwrap();
        g.undo().unwrap();
        g.undo().unwrap();
        let ggf = to_ggf(&g, "a", "b");
        assert!(ggf.contains("B[F6]W[E7]"), "{ggf}");
    }

    #[test]
    fn ggf_escapes_bracket_in_names() {
        let g = Reversi::from_kifu("e6").unwrap();
        let ggf = to_ggf(&g, "a]b", "c");
        assert!(
            !ggf.contains("a]b"),
            "an unescaped bracket would cut the tag short"
        );
        assert_eq!(game_from_text(&ggf).unwrap().move_count(), 1);
    }
}
