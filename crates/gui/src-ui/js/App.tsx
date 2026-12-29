import { useCallback, useEffect, useEffectEvent, useMemo, useRef, useState } from 'react';
import { PlayDock } from './PlayDock';
import { levelLabel, useGame, type EngineSide } from './state';
import { fmtSecs, secsText, useGgs } from './ggs';
import { flipped, usePrefs } from './prefs';
import type { FetchedGgf, FsSnapshot } from './types';
import { api, developerApi, emitApp, ggsApi, jsLog, onApp, serveControl, type ControlRequest } from './api';
import { useActivity, useEngineSettings, useEngineTurn, useGraph, useHints, useLearnLog, useStartGame, type AskArgs } from './engine';
import { connOf, evalsOf, ggsPlaying, movesOf, navBadges, sqName } from './adapt';
import { AppFrame, BoardFit, Body, Busy, Confirm, Divider, Dock, Main, Toolbar, WindowBar, useToolbarCompact } from './components/layout';
import { GgsScreen } from './GgsScreens';
import { FsScreen } from './fs/FsScreens';
import { useFs } from './fs';
import { ExportKifu, LoadKifu } from './Dialogs';
import { EditBoard, EditDock, EditTools, boardText, useBoardEdit, useEditKeys } from './BoardEdit';
import { Board, type Cell } from './components/board';
import { EvalGraph, MoveScrub, ScoreRow, StoneDot, srcIsBook, srcLabel } from './components/data';
import { useWeights, weightsDot } from './Weights';
import { bookDot, useBookFile } from './BookFile';
import { Nav, NavRow, navLocal, ggsNav, Toasts, NAV_IDS, type NavId, type NavItem, type NavSection } from './components/ggs';
import { Button, Progress, Segmented, Select, Toggle } from './components/primitives';
import { BookDock, BookPane, BookTree, useBookBrowse } from './BookScreen';
import { LearnLog } from './LearnLog';
import { KifuViewer } from './KifuViewer';
import { t, useLang, tErr } from './i18n';
import { SettingsScreen, SETTINGS_CATS, settingsTitle, type SettingsCat } from './SettingsScreen';
import { AskSheet, askSheet, useAskSheet } from './AskSheet';
import { onGgsFailure } from './ggsui';
import { markApplied, useApplied } from './applied';
import { Icon } from './components/Icons';
import { GlobalStatus } from './GlobalStatus';
import { wholeEval } from './evalfmt';
import { isWindows, keys, setTitleBar } from './platform';

function RolePicker({ value, onChange }: {
  value: EngineSide;
  onChange: (v: EngineSide) => void;
}) {
  if (useToolbarCompact()) {
    return <Select value={value} title={t('app.side.role')} width={116}
                   onChange={(v) => onChange(v as EngineSide)} options={sideChoices()} />;
  }
  return (
    <>
      <span style={{ fontSize: 'var(--fs-6)', color: 'var(--sub)' }}>KUROOBI</span>
      <Segmented value={value} onChange={onChange} options={sides()} />
    </>
  );
}

const sideChoices = (): [string, string][] => [
  ['black', t('app.color.black')],
  ['white', t('app.color.white')],
  ['both', t('app.side.both')],
  ['off', t('app.side.off')],
];

const sides = () => [
  { value: 'black' as const, label: <><StoneDot color="b" />{t('app.color.black')}</> },
  { value: 'white' as const, label: <><StoneDot color="w" />{t('app.color.white')}</> },
  {
    value: 'both' as const,
    label: <><span style={{ display: 'flex', gap: 2 }}>
      <StoneDot color="b" /><StoneDot color="w" />
    </span>{t('app.side.both')}</>,
  },
  { value: 'off' as const, label: t('app.side.off') },
];

/** What the autoplay pictures of the study screen and the record viewer show. */
const SAMPLE_KIFU = 'e6f4c3d6f6e7f5g5e3g4c7d3f3c4c6c5b4b6d7b5c2a3f8e8d8c8b8d2g3e2';

function reachable(raw: NavId, conn: ReturnType<typeof connOf>, fs: FsSnapshot | null): NavId {
  if (!__DEVELOPER__) return raw;
  if (raw.startsWith('fs-')) return fs?.bots.length || raw === 'fs-mine' ? raw : 'fs-mine';
  if (conn === 'online') return raw === 'ggs-login' ? 'ggs-play' : raw;
  return raw.startsWith('ggs-') && raw !== 'ggs-login' ? 'ggs-login' : raw;
}

/** FlipSight's rows: My bots alone until a bot is saved; the rest read its records, connected or not. */
function fsNav(fs: FsSnapshot | null): NavSection {
  const live = fs?.bots.reduce((n, b) => n + (b.view?.matches.length ?? 0), 0) ?? 0;
  const refused = fs?.bots.some((b) => b.conn === 'refused');
  const mine: NavItem = { id: 'fs-mine', label: t('fs.nav.mine'), icon: 'login', ...(refused ? { dot: 'bad' as const } : {}) };
  const items: NavItem[] = fs?.bots.length
    ? [{ id: 'fs-play', label: t('fs.nav.play'), icon: 'ggs-play', ...(live ? { count: live } : {}) },
       { id: 'fs-bots', label: t('fs.nav.bots'), icon: 'ggs-users' },
       { id: 'fs-results', label: t('fs.nav.results'), icon: 'results' }, mine]
    : [mine];
  const connecting = fs?.bots.some((b) => b.conn === 'connecting');
  return { key: 'fs', title: 'FlipSight', conn: fs?.connected ? 'online' : connecting ? 'connecting' : 'offline', items };
}

export function App() {
  useLang();
  const { prefs, set: setPref } = usePrefs();
  const applied = useApplied();
  const g = useGame(prefs.clockSecs, prefs.learnLocal);
  const ggs = useGgs();
  const fs = useFs();
  const [navRaw, setNavRaw] = useState<NavId>('play');
  const conn = connOf(ggs?.conn);
  const weights = useWeights();
  const bookFile = useBookFile();
  // Nothing works without weights, so the app stays on the screen that gets them.
  const locked = !!weights?.lack;
  const nav = locked ? 'settings' : reachable(navRaw, conn, fs);
  const isFs = nav.startsWith('fs-');
  const study = nav === 'study';
  const isBook = nav === 'book';
  const isGgs = nav.startsWith('ggs');
  const [bookTab, setBookTab] = useState('book');
  const [dockOpen, setDockOpen] = useState(false);
  const [graphOpen, setGraphOpen] = useState(false);

  const setHasBook = g.setHasBook;
  const checkBook = useCallback(() => {
    void api.hasBook().then(setHasBook).catch(() => { /* engine not started yet */ });
  }, [setHasBook]);

  useEngineSettings(g, prefs.learnGgs, prefs.bookTolLocal);
  useEngineTurn(g);
  const cpu = useActivity();
  const [ask, setAsk] = useState<(AskArgs & { done: (ok: boolean) => void }) | null>(null);
  const confirm = useCallback(
    (a: AskArgs) => new Promise<boolean>((done) => setAsk({ ...a, done })),
    [setAsk]);
  // A new game throws the record away (study shows the same one), so a board with moves on it asks first.
  const newGame = useCallback(async () => {
    if ((g.view?.moves.length ?? 0) > 0 && !(await confirm({
      title: t('app.play.new_game_title'), body: t('app.play.new_game_body'), ok: t('app.play.new_game'),
    }))) return;
    await g.newGame();
  }, [g, confirm]);
  const ggsMatch = ggsPlaying(ggs);
  const graph = useGraph(g, ggsMatch, confirm);
  useHints(g, graph.busy);
  const startGame = useStartGame(g, ggsMatch, graph, confirm);

  const chatMsgs = ggs?.chat ?? [];
  const chatSeen = ggs?.chat_seen ?? 0;
  const chatLatest = chatMsgs.length ? Math.max(...chatMsgs.map((m) => m.at)) : 0;
  const chatOpen = nav === 'ggs-chat';
  const chatUnread = chatOpen ? 0 : chatMsgs.filter((m) => m.at > chatSeen).length;

  const markChatRead = useCallback(() => {
    if (__DEVELOPER__ && chatLatest > chatSeen) void ggsApi.chatSeen(chatLatest);
  }, [chatLatest, chatSeen]);

  useEffect(() => {
    if (chatOpen) markChatRead();
  }, [chatOpen, markChatRead]);

  // A token the site refused shows on whatever screen is open (the OS is told by the backend).
  const say = g.say;
  const refused = (fs?.bots ?? []).filter((b) => b.conn === 'refused').map((b) => b.name).join('\n');
  const toldRefused = useRef('');
  useEffect(() => {
    if (!__DEVELOPER__) return;
    for (const name of refused.split('\n').filter(Boolean)) {
      if (!toldRefused.current.split('\n').includes(name)) say(t('fs.toast.refused', { name }));
    }
    toldRefused.current = refused;
  }, [refused, say]);

  const setMode = g.setMode;
  // Leaving the game for another screen pauses it, clock and all; "Start" takes it on from the same position.
  const { playing, stop } = g;
  const ed = useBoardEdit();
  const closeEdit = ed.close;
  const setNav = useCallback((id: NavId) => {
    if (locked) return;
    closeEdit();
    if (navRaw === 'ggs-chat' && id !== 'ggs-chat') markChatRead();
    if (navRaw === 'play' && id !== 'play' && playing) stop();
    setNavRaw(id);
    if (id === 'play' || id === 'study') setMode(id === 'study' ? 'study' : 'vs');
  }, [locked, setMode, navRaw, markChatRead, playing, stop, closeEdit]);

  // Settings shows how much of the book was learned, so it reads the book too.
  const book = useBookBrowse(isBook || nav === 'settings');
  // Learning that just ended changed the book: what is on screen is read again.
  const learning = !!cpu?.learn;
  const wasLearning = useRef(learning);
  const readBook = book.reload;
  const reloadBook = useCallback(() => { readBook(); checkBook(); }, [readBook, checkBook]);
  useEffect(() => {
    if (wasLearning.current && !learning) reloadBook();
    wasLearning.current = learning;
  }, [learning, reloadBook]);
  // Another book file: what was read of the one before is read again.
  useEffect(() => {
    const off = onApp('resources-changed', reloadBook);
    return () => { void off.then((f) => f()); };
  }, [reloadBook]);
  const { items: learnLog, reload: learnLogReload } = useLearnLog(
    isBook && bookTab === 'log', learning);

  const [viewer, setViewer] = useState<
    { title: string; kifu: string; pending?: string; archive?: string; parts?: string[] } | null
  >(null);
  // Records still being fetched for a viewer that was closed: they are dropped when they arrive.
  const dropped = useRef(new Set<string>());
  const closeViewer = () => {
    if (viewer?.pending && !viewer.kifu) dropped.current.add(viewer.pending);
    setViewer(null);
  };

  const [paste, setPaste] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [settingsCat, setSettingsCat] = useState<SettingsCat>('engine');
  const isSettings = nav === 'settings';
  // The right panel exists on the play/study screens and on the book tab when there is a book;
  // the toolbar's panel button and the room kept for the panel follow it.
  const bookDock = isBook && bookTab === 'book' && book.node?.size !== 0;
  const playDock = !isGgs && !isFs && !isBook && !isSettings;
  const editing = playDock && !!ed.st;
  // The board's live evals search until stopped and hold the engine, so they stop while the board is
  // off screen (the book and settings read the engine), and do not start again until it is back
  // (the hints effect restarts them). A game's own search and the graph analysis are left running.
  const setBoardShown = g.setBoardShown;
  // While editing, the board on screen is not the game's.
  const boardShown = playDock && !editing;
  useEffect(() => {
    setBoardShown(boardShown);
    if (!boardShown && !g.thinking && !graph.busy) void api.stopSearch().catch(() => {});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [boardShown]);
  const hasDock = bookDock || playDock;
  const asking = useAskSheet();
  // The sheet only shows while connected; a sheet left open across a disconnect would stay
  // invisible and still hold the keyboard shortcuts, so a lost connection closes it.
  const askOnline = ggs?.conn === 'online';
  useEffect(() => { if (!askOnline) askSheet.close(); }, [askOnline]);

  const started = useRef(false);
  const autoGraph = useRef<(() => void) | null>(null);
  const bookLine = useRef<((kifu: string) => void) | null>(null);
  const runAutoplay = useEffectEvent(() => {
    if (!__DEVELOPER__) return;
    void developerApi.autoplay().then(async (v) => {
      if (!v) return;
      const [who, lv] = v.split(':');
      if (v.endsWith(':nobook')) g.setUseBook(false);
      const mc = v.match(/:clock(\d+)$/);
      if (mc) { setPref('clockSecs', +mc[1]); void api.setClock(+mc[1]); }
      if (who === 'settings') {
        if (lv === 'view' || lv === 'engine') setSettingsCat(lv);
        if (lv === 'ggs') setSettingsCat('ggs-account');
        setNavRaw('settings');
        return;
      }
      if (who === 'overlay') {
        if (lv === 'paste') { setPaste(true); return; }
        if (lv === 'confirm') {
          void confirm({ title: t('app.autoplay.undo_title'),
                         body: t('app.autoplay.undo_body'),
                         ok: t('app.autoplay.undo_ok') });
          return;
        }
        if (lv === 'toast') {
          g.say(t('app.autoplay.toast_ggs_busy'), 'gold');
          setTimeout(() => g.say(t('app.study.no_record')), 150);
          return;
        }
        if (lv === 'viewer') {
          setViewer({ title: t('app.autoplay.viewer_title'),
                      kifu: SAMPLE_KIFU });
          return;
        }
        return;
      }
      if (who === 'yield') {
        g.setSide('both');
        g.setLevel(0);   // Fastest: end the game early so the import starts
        g.setPlaying(true);
        void (async () => {
          for (let i = 0; i < 240; i++) {
            await new Promise((r) => setTimeout(r, 500));
            const a = await api.activity().catch(() => null);
            if (a?.learn) break;
          }
          await g.newGame();
          g.setUseBook(false);
          g.setLevel(12);
          g.setPlaying(true);
        })();
        return;
      }
      if (who === 'tab') {
        if (v.endsWith(':custom')) { g.setCustom({ depth: 20, solve: 24 }); g.setLevel('custom'); }
        return;
      }
      if (who === 'book') {
        setNavRaw('book');
        if (lv === 'log') setBookTab('log');
        else if (lv) bookLine.current?.(lv);
        return;
      }
      if (who === 'study') {
        await new Promise((r) => setTimeout(r, 500));
        setNavRaw('study');
        g.setMode('study');
        await g.load(await api.loadKifuText(SAMPLE_KIFU));
        if (lv === 'hint') {
          // Study shows the evals from the start; the call here would set play's switch.
          g.setView(await api.goto(8));
        }
        if (lv === 'graph') setTimeout(() => autoGraph.current?.(), 400);
        return;
      }
      if (who === 'both') g.setSide('both');
      if (lv !== undefined && Number.isFinite(+lv)) g.setLevel(+lv);
      await g.newGame();
      // newGame set the clock it was made with (the saved one); the requested clock goes on top.
      if (mc) await g.resetClock(+mc[1]);
      g.setPlaying(true);
    }).catch((e) => jsLog('autoplay: ' + e));
  });
  useEffect(() => {
    if (started.current) return;
    started.current = true;
    runAutoplay();
  }, []);
  const sayNoEngine = useEffectEvent((e: unknown) => {
    setSettingsCat('engine');
    setNavRaw('settings');
    // The weights' row says what is wrong with them.
    if (!/^err\.(eval|endgame)_weights_/.test(String(e))) g.say(tErr(e));
  });
  useEffect(() => { api.engineReady().catch(sayNoEngine); }, []);
  const screenFromControl = useEffectEvent((r: ControlRequest) => {
    if (!__DEVELOPER__) return;
    switch (r.action ?? 'navigate') {
      case 'current': return { menu: nav, category: settingsCat };
      case 'text': return document.body.innerText.replace(/\n{3,}/g, '\n\n').trim();
      case 'navigate': break;
      default: throw new Error(`unknown action ${r.action}`);
    }
    if (!r.menu || !NAV_IDS.includes(r.menu as NavId)) throw new Error(`unknown menu; one of ${NAV_IDS.join(', ')}`);
    if (r.category) {
      if (!SETTINGS_CATS.includes(r.category as SettingsCat)) throw new Error(`unknown category; one of ${SETTINGS_CATS.join(', ')}`);
      setSettingsCat(r.category as SettingsCat);
    }
    setNav(r.menu as NavId);
    // A menu out of reach (Login while online, a bot's page with no bot, any without weights) shows another one.
    return { menu: locked ? 'settings' : reachable(r.menu as NavId, conn, fs), category: r.category ?? null };
  });
  const runFromControl = useEffectEvent(async (
    command: string, args: Record<string, unknown>, run: () => Promise<unknown>,
  ) => {
    if (!__DEVELOPER__) return;
    const value = await g.runOutside(command, args, run, graph.busy);
    switch (command) {
      case 'set_clock': setPref('clockSecs', args.secs as number); break;
      case 'set_learn': setPref('learnLocal', args.on as boolean); break;
      case 'set_book_tolerance': setPref('bookTolLocal', args.discs as number); break;
      case 'ggs_set_learn': setPref('learnGgs', args.on as boolean); break;
      case 'set_resource': case 'set_local_threads': case 'set_hash_sizes': emitApp('resources-changed'); break;
      case 'set_control': emitApp('control-changed'); break;
      case 'ggs_save_server': case 'ggs_forget_server': case 'ggs_forget_account': case 'ggs_set_auto_account':
        emitApp('servers-changed'); break;
    }
    return value;
  });
  useEffect(() => {
    if (!__DEVELOPER__) return;
    const off = serveControl(screenFromControl, runFromControl);
    return () => { void off.then((f) => f()); };
  }, []);
  useEffect(() => { autoGraph.current = () => void graph.update(); }, [graph]);
  useEffect(() => { bookLine.current = book.goto; }, [book.goto]);

  const [envOverrides, setEnvOverrides] = useState<[string, string][]>([]);
  useEffect(() => { if (__DEVELOPER__) void developerApi.envOverrides().then(setEnvOverrides).catch(() => {}); }, []);

  useEffect(() => {
    if (!__DEVELOPER__) return;
    void ggsApi.autoview().then((v) => {
      const to = v.split(':')[0];
      if (to) setNavRaw(('ggs-' + to) as NavId);
    }).catch(() => {});
  }, []);

  // Loading a record replaces the one play and study share, so a board with a record asks first
  // (the same question from every way in: open in study, load, paste).
  const replaceOk = async () => {
    const n = g.view?.moves.length ?? 0;
    return n === 0 || confirm({
      title: t('app.study.replace_title'), body: t('app.study.replace_body', { n }), ok: t('app.study.replace_ok'),
    });
  };
  const loadFromText = async (text: string, ply?: number) => {
    try {
      const v = await api.loadKifuText(text);
      setPaste(false);
      await g.load(v, ply);
    } catch (e) { g.say(tErr(e)); }
  };
  // "Open in study" from another screen replaces the record play and study share, so a record asks first.
  const openInStudy = async (text: string, ply?: number): Promise<boolean> => {
    if (!await replaceOk()) return false;
    setNav('study');
    await loadFromText(text, ply);
    return true;
  };

  const canEdit = playDock && !g.thinking && (study ? !graph.busy : !g.playing);
  const edOpen = ed.open;
  const gameView = g.view;
  const openEdit = useCallback(() => {
    if (canEdit && gameView) edOpen(gameView.cells as Cell[], gameView.player);
  }, [canEdit, gameView, edOpen]);
  const startFromEdit = async (to: 'play' | 'study') => {
    if (!ed.st || ed.dead || !await replaceOk()) return;
    try {
      await g.load(await api.loadBoard(boardText(ed.st.pos)));
      setNav(to);
    } catch (e) { g.say(tErr(e)); }
  };
  useEditKeys(ed, closeEdit, () => void startFromEdit('play'));

  // A GGS action a person asked for that failed (the screens report it through ggsui).
  const sayFailure = g.say;
  useEffect(() => onGgsFailure((e) => sayFailure(tErr(e))), [sayFailure]);
  const notice = ggs?.notice ?? '';
  const fetched = ggs?.fetched_ggf ?? null;
  useEffect(() => {
    if (!__DEVELOPER__ || !notice) return;
    void (async () => {
      sayFailure(tErr(notice));
      await ggsApi.ack().catch(() => {});
    })();
  }, [notice, sayFailure]);
  // Reads the viewer and study as they are when the record arrives; only its arrival runs it.
  const onFetched = useEffectEvent((fetched: FetchedGgf) => {
    if (!__DEVELOPER__) return;
    void (async () => {
      // Acknowledged first: opening it may wait on a question.
      await ggsApi.ack().catch(() => {});
      if (dropped.current.delete(fetched.id)) return;
      if (fetched.ggf) {
        setViewer((cur) => (cur && cur.pending === fetched.id
          ? { ...cur, kifu: fetched.ggf, parts: fetched.parts }
          : cur));
        if (!viewer?.pending) await openInStudy(fetched.ggf);
      } else {
        setViewer(null);
        g.say(fetched.error ? tErr(fetched.error) : t('app.ggs.fetch_failed'));
      }
    })();
  });
  useEffect(() => {
    if (fetched) onFetched(fetched);
  }, [fetched]);

  const v = g.view;
  const moves = useMemo(
    () => (v ? movesOf(v, g.moveSource, graph.values) : []),
    [v, g.moveSource, graph.values]);
  const evals = g.autoHint ? evalsOf(g.hints) : undefined;
  const blunder = useMemo(() => {
    let best: { at: number; loss: number } | undefined;
    for (const m of moves) if (m.loss && (!best || m.loss > best.loss)) best = { at: m.n, loss: m.loss };
    return best;
  }, [moves]);

  const cur = v && v.cursor > 0 ? moves[v.cursor - 1] : undefined;
  const curMoveMeta = cur && cur.score !== undefined ? (
    <span style={{ display: 'flex', alignItems: 'center', gap: 'var(--sp-3)' }}>
      {t('app.study.move_eval')}
      <b style={{
        fontSize: 'var(--fs-3)', fontWeight: 600, color: 'var(--text)',
        fontVariantNumeric: 'tabular-nums',
      }}>{wholeEval(cur.score)}</b>
      {!!cur.loss && (
        <span style={{ color: 'var(--bad)', fontVariantNumeric: 'tabular-nums' }}>
          ▼{Math.round(cur.loss)}
        </span>
      )}
      <span>{cur.pass ? t('app.moves.pass') : cur.move} · {t(cur.color === 'b' ? 'app.color.black' : 'app.color.white')}</span>
      {cur.src && <span style={{ color: srcIsBook(cur.src) ? 'var(--gold)' : 'var(--sub)' }}>{srcLabel(cur.src)}</span>}
    </span>
  ) : undefined;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement | null;
      if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.isContentEditable)) return;
      if (paste || exporting || ask || viewer || asking) return;
      // Any dialog a screen opened itself (a delete question, the server editor) holds the keys too.
      if (document.querySelector('[data-k-overlay]')) return;
      const cmd = e.metaKey || e.ctrlKey;
      const key = e.key.toLowerCase();
      if (cmd && key === ',') { e.preventDefault(); setNav('settings'); return; }
      if (cmd && key === 'b') { e.preventDefault(); setNav('book'); return; }
      // The editor keeps the board's keys for itself (BoardEdit's useEditKeys).
      if (editing) return;
      // The game shortcuts act on the local board, so only where it is on screen (play and study);
      // elsewhere ⌘Z stays the text fields' own undo.
      if (cmd && key === 'n' && playDock) { e.preventDefault(); if (!g.thinking) void newGame(); return; }
      if (cmd && key === 's' && playDock) { e.preventDefault(); setExporting(true); return; }
      if (cmd && key === 'o' && playDock) { e.preventDefault(); setPaste(true); return; }
      if (cmd && key === 'e' && playDock) { e.preventDefault(); openEdit(); return; }
      if (cmd && key === 'z' && playDock) {
        e.preventDefault();
        if (!g.thinking && v && v.move_count > 0) void g.undo();
        return;
      }
      if (isBook) {
        // The arrows walk the book; the learning log tab has nothing for them to move.
        if (bookTab !== 'book') return;
        if (e.key === 'ArrowLeft') { e.preventDefault(); book.back(); }
        if (e.key === 'ArrowUp') { e.preventDefault(); book.reset(); }
        if (e.key === 'ArrowRight' && book.node?.moves.length) {
          e.preventDefault();
          book.push(book.node.moves[0].pos);
        }
        return;
      }
      if (!study || !v) return;
      const step = e.shiftKey ? 10 : 1;
      if (e.key === 'ArrowLeft') { e.preventDefault(); void g.jumpTo(cmd ? 0 : Math.max(0, v.cursor - step)); }
      if (e.key === 'ArrowRight') {
        e.preventDefault();
        void g.jumpTo(cmd ? v.moves.length : Math.min(v.moves.length, v.cursor + step));
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [setNav, paste, exporting, ask, viewer, asking, editing, openEdit, isBook, bookTab, playDock, study, book, g, v, newGame]);

  // Studying a record, the record's own next move just steps forward; another move drops the rest, so it asks.
  // On KUROOBI's turn the board takes no move, so it shows none under the pointer either.
  const kuroobiTurn = !study && !!v && !v.over && g.engineSides().includes(v.player);
  const playAt = async (sq: number) => {
    if (study && v && v.cursor < v.moves.length) {
      if (v.moves[v.cursor] === sq) {
        let n = v.cursor + 1;
        while (n < v.moves.length && v.moves[n] == null) n++;   // a forced pass comes with the move
        await g.jumpTo(n);
        return;
      }
      if (!(await confirm({
        title: t('app.study.branch_title'),
        body: t('app.study.branch_body', { n: v.cursor + 1, m: v.moves.length - v.cursor }),
        ok: t('app.study.branch_ok'),
      }))) return;
    }
    // A move before "Start" starts the game and KUROOBI answers it; with no side for KUROOBI it is just a move.
    if (!study && v && !v.over && !g.playing && g.side !== 'off') {
      await g.play(sq);
      await startGame();
      return;
    }
    await g.play(sq);
  };

  const over = v?.over ?? false;
  const result = v?.over
    ? t(v.black === v.white ? 'app.result.draw'
        : v.black > v.white ? 'app.result.black_wins' : 'app.result.white_wins')
    : undefined;
  const anyThink = g.thinkTotal.black > 0 || g.thinkTotal.white > 0;
  const clockLabel = (c: 'b' | 'w') => {
    if (g.clockSecs) {
      // In play the dock shows the time left; only study needs it here.
      if (!study) return undefined;
      const v = c === 'b' ? g.clock?.black : g.clock?.white;
      return v === undefined ? undefined : fmtSecs(v);
    }
    return !study && anyThink ? fmtSecs(c === 'b' ? g.thinkTotal.black : g.thinkTotal.white) : undefined;
  };

  const nodes = g.stat && g.stat.nodes > 0 ? g.stat.nodes : 0;
  const nps = nodes && g.stat && g.stat.secs > 0 ? nodes / g.stat.secs : 0;
  const lv = levelLabel(g.level);
  // Playing to a clock, KUROOBI's strength is the clock.
  const playLv = prefs.clockSecs > 0 ? secsText(prefs.clockSecs) : lv;
  const ggsItems = __DEVELOPER__ ? ggsNav(conn, navBadges(ggs, chatUnread)) : [];
  const sections = __DEVELOPER__ ? [fsNav(fs)] : [];
  const screenTitle = isSettings ? t('settings.title')
    : [...navLocal(), ...ggsItems, ...sections.flatMap((s) => s.items)].find((i) => i.id === nav)?.label ?? 'KUROOBI';
  const screenSub = isGgs || isFs || isSettings || isBook ? undefined
    // Studying, KUROOBI plays no side; its level is the analysis strength.
    : study ? t('app.study.analysis_level', { lv })
    : `${playLv} · ${t(g.side === 'both' ? 'app.side.both'
        : g.side === 'off' ? 'app.side.none_assigned'
        : g.side === 'black' ? 'app.color.black' : 'app.color.white')}`;

  const osTitle = [screenTitle, screenSub, 'KUROOBI'].filter(Boolean).join(' - ');
  useEffect(() => { if (isWindows) setTitleBar(osTitle); }, [osTitle]);

  const sideColor = g.side === 'black' ? 'white' : g.side === 'white' ? 'black' : '';

  return (
    <AppFrame>
      {isWindows
        // The title is in the window's own bar there; this one is left for the override tags.
        ? envOverrides.length > 0 && <WindowBar title="" right={<EnvTags items={envOverrides} />} />
        : <WindowBar title={screenTitle} sub={screenSub} right={<EnvTags items={envOverrides} />} />}

      <Body>

      <Nav items={navLocal()} ggsItems={ggsItems} conn={conn}
           sections={sections} active={nav} onSelect={setNav} locked={locked}
           footer={<NavRow item={{ id: 'settings', label: t('ggs.nav.settings'), icon: 'prefs', hint: keys('⌘,'),
                                   dot: (weightsDot(weights) || bookDot(bookFile)) && !isSettings ? 'gold' : undefined }}
                           active={isSettings} onSelect={setNav} />} />

      <Main inset={dockOpen && hasDock}>
      {isSettings && (
        <Toolbar>
          <span style={{ fontSize: 'var(--fs-3)', fontWeight: 600, whiteSpace: 'nowrap' }}>{settingsTitle(settingsCat)}</span>
          {applied && (
            <span style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 'var(--sp-1)',
                           fontSize: 'var(--fs-6)', color: 'var(--ok)', whiteSpace: 'nowrap' }}>
              <Icon name="check" size={14} />{t('settings.applied')}
            </span>
          )}
        </Toolbar>
      )}
      {editing && (
        <Toolbar dock={{ open: dockOpen, onToggle: () => setDockOpen(o => !o) }}>
          <EditTools ed={ed} />
        </Toolbar>
      )}
      {!isGgs && !isFs && !isSettings && !editing && <Toolbar
          dock={hasDock ? { open: dockOpen, onToggle: () => setDockOpen(o => !o) } : undefined}
          graph={study
            ? { open: graphOpen, onToggle: () => setGraphOpen(o => !o) } : undefined}
          aux={isBook
            ? (cpu?.learn
              ? <Busy>{t('app.book.importing')}<span style={{ color: 'var(--sub)', fontVariantNumeric: 'tabular-nums' }}>
                    {t('app.book.import_count', { done: cpu.learn[0].toLocaleString(),
                                                  total: cpu.learn[1].toLocaleString() })}
                  </span>
                </Busy>
              : undefined)
            : undefined}>
          {isBook ? (
            <>
              <Segmented value={bookTab} onChange={setBookTab}
                         options={[{ value: 'book', label: t('app.book.tab_book') },
                                   { value: 'log', label: t('app.book.tab_learn_log') }]} />
              {bookTab === 'book' && <>
                <Divider />
                <Button disabled={!book.line.length} onClick={book.back}>{t('app.book.back')}</Button>
                <Button disabled={!book.line.length} onClick={book.reset}>{t('app.book.reset')}</Button>
                <span style={{ marginLeft: 'var(--sp-3)', fontSize: 'var(--fs-6)', color: 'var(--sub)' }}>
                  {book.line.length ? t('app.book.ply', { n: book.line.length }) : t('app.book.initial')}
                </span>
              </>}
            </>
          ) : study ? (
            <>
              <Button variant="primary" disabled={graph.busy || !v?.moves.length}
                      onClick={() => void graph.update()}>{t('app.study.analyze')}</Button>
              <Toggle checked={g.autoHint} onChange={g.setAutoHint} label={t('app.play.show_evals')} />
              <Divider />
              <span style={{ fontSize: 'var(--fs-6)', color: 'var(--sub)' }}>
                {v && v.moves.length
                  ? t('app.study.ply_of', { n: v.cursor, total: v.moves.length })
                  : t('app.study.no_record')}
              </span>
            </>
          ) : (
            <>
              <Button variant={g.playing ? 'danger' : 'primary'}
                      // Nothing to start when KUROOBI plays no side and there is no clock to run.
                      disabled={!g.playing && (over || g.thinking || (g.side === 'off' && !prefs.clockSecs))}
                      onClick={startGame}>
                {t(g.playing ? 'app.play.stop' : 'app.play.start')}
              </Button>
              <Button title={keys('⌘N')} disabled={g.thinking} onClick={() => void newGame()}>{t('app.play.new_game')}</Button>
              <Button title={keys('⌘Z')} disabled={g.thinking || !v || v.move_count === 0}
                      onClick={() => void g.undo()}>{t('app.play.undo')}</Button>
              <Divider />
              <RolePicker value={g.side} onChange={g.setSide} />
              <Divider />
              <Toggle checked={g.autoHint} onChange={g.setAutoHint} label={t('app.play.show_evals')} />
            </>
          )}
      </Toolbar>}

        {isSettings ? <SettingsScreen weights={weights} book={bookFile} cat={settingsCat} onCat={setSettingsCat} prefs={prefs}
                                       setPref={(k, v) => { setPref(k, v); markApplied(); }} snap={ggs}
                                       onLogin={() => setNav('ggs-login')}
                                       learn={{ on: g.learnOn, set: (on) => { setPref('learnLocal', on); markApplied(); },
                                                stored: book.node?.size, learned: book.node?.learned_size,
                                                onLog: () => { setBookTab('log'); setNav('book'); } }} />
         : __DEVELOPER__ && isFs ? <FsScreen nav={nav} fs={fs} ggs={ggs} onNav={setNav} prefs={prefs} confirm={confirm} say={g.say}
                           onKifu={(title, kifu, parts) => setViewer({ title, kifu, parts })} />
         : __DEVELOPER__ && isGgs ? <GgsScreen nav={nav} snap={ggs} onNav={setNav} prefs={prefs}
                       onKifu={(title, kifu, archive) => {
                         if (archive) {
                           setViewer({ title, kifu: '', pending: archive, archive });
                           void ggsApi.look(archive);
                         } else {
                           setViewer({ title, kifu });
                         }
                       }} />
         : isBook ? (
          bookTab === 'book' ? (
            <div style={{ flex: 1, minHeight: 0, display: 'flex' }}>
              {book.node?.size !== 0 && (
                <BookTree b={book}
                          onStudy={(kifu) => void openInStudy(kifu)} />
              )}
              <BookPane b={book} coords={prefs.coords} grain={prefs.grain}
                        flip={flipped(prefs.facing, '')} onSettings={() => { setSettingsCat('engine'); setNav('settings'); }} />
            </div>
          ) : (
            <div style={{ flex: 1, minHeight: 0, display: 'flex' }}>
              <LearnLog items={learnLog}
                onBook={(kifu) => { setBookTab('book'); book.goto(kifu); }}
                onUndo={(e) => void (async () => {
                  if (!await confirm({
                    title: t('app.learn.undo_title'),
                    body: t('app.learn.undo_body'),
                    ok: t('app.learn.undo_ok'), danger: true,
                  })) return;
                  try {
                    await api.learnUndo(e.at, e.kifu);
                    learnLogReload();
                    reloadBook();
                  } catch (err) { g.say(tErr(err)); }
                })()}
                onOpen={(e, ply) => void openInStudy(e.start ? e.start + '\n' + e.kifu : e.kifu, ply)} />
            </div>
          )
        ) : editing ? (
          <EditBoard ed={ed} coords={prefs.coords} grain={prefs.grain}
                     flip={flipped(prefs.facing, study ? '' : sideColor)} />
        ) : (
        <div style={{
          flex: 1, minHeight: 'calc(200px + var(--h-bar))',
          display: 'flex', flexDirection: 'column',
        }}>
          <BoardFit minHeight={200} padding="var(--sp-2) var(--sp-4)">
            {v && <Board cells={v.cells as Cell[]} legal={v.legal} last={v.last} evals={evals}
                         turn={v.player === 'white' ? 'w' : 'b'}
                         coords={prefs.coords} grain={prefs.grain}
                         flip={flipped(prefs.facing, study ? '' : sideColor)}
                         disabled={g.thinking || kuroobiTurn}
                         onPlay={(sq) => void playAt(sq)} />}
          </BoardFit>
          <ScoreRow black={v?.black ?? 2} white={v?.white ?? 2}
                    turn={!v || v.over ? undefined : v.player === 'black' ? 'b' : 'w'}
                    meta={study ? curMoveMeta : result}
                    blackClock={clockLabel('b')} whiteClock={clockLabel('w')} />
        </div>
        )}

        {study && !editing && v && (
          <MoveScrub plies={v.moves.length} cursor={v.cursor} blunder={blunder}
                     onSeek={(n) => void g.jumpTo(n)} />
        )}

        {study && !editing && (
          <EvalGraph points={graph.values ?? []} plies={v?.moves.length} cursor={v?.cursor}
                     blunder={blunder} busy={graph.busy} onJump={(n) => void g.jumpTo(n)}
                     open={graphOpen}
                     moveName={(n) => { if (!v || n < 1 || n > v.moves.length) return undefined; const m = v.moves[n - 1]; return m == null ? t('app.moves.pass') : sqName(m); }}
                     extra={<>
                       {graph.prog && (
                         <span style={{ display: 'flex', alignItems: 'center', gap: 'var(--sp-2)' }}>
                           {t('app.status.analyzing')} <b style={{ color: 'var(--text)' }}>{graph.prog.done}</b>/{graph.prog.total}
                           <span style={{ width: 72 }}>
                             <Progress value={graph.prog.total > 0 ? graph.prog.done / graph.prog.total : 0} />
                           </span>
                         </span>
                       )}
                       {graph.busy && (
                         <Button variant="danger" onClick={() => graph.stop()}>{t('app.study.stop_analysis')}</Button>
                       )}
                     </>} />
        )}

      </Main>

      {bookDock && (
        <Dock open={dockOpen}>
          <BookDock b={book} />
        </Dock>
      )}

      {editing && <EditDock ed={ed} open={dockOpen} onCancel={closeEdit}
                            onStudy={() => void startFromEdit('study')} onPlay={() => void startFromEdit('play')} />}

      {playDock && !editing && (
        <PlayDock g={g} prefs={prefs} setClockSecs={(secs) => { setPref('clockSecs', secs); void g.resetClock(secs); }}
                  setBookTol={(d) => setPref('bookTolLocal', d)}
                  open={dockOpen}
                  onLoad={() => setPaste(true)} onExport={() => setExporting(true)} onEdit={openEdit} editOff={!canEdit}
                  study={study} moves={moves} />
      )}

      </Body>

        <GlobalStatus snap={ggs} fs={fs} cpu={cpu} analyzing={graph.busy ? graph.prog : null} thinking={g.thinking}
                      thinkSecs={g.thinkSecs} nodes={nodes} nps={nps} />

      {__DEVELOPER__ && viewer && (
        <KifuViewer title={viewer.title} kifu={viewer.kifu}
                    parts={viewer.parts}
                    onClose={closeViewer}
                    onRefetch={viewer.archive && viewer.pending !== viewer.archive
                      ? () => {
                          const id = viewer.archive!;
                          setViewer((cur) => (cur ? { ...cur, kifu: '', pending: id } : cur));
                          void ggsApi.look(id);
                        }
                      : undefined}
                    onStudy={(text) => openInStudy(text)} />
      )}

      {paste && (
        <LoadKifu onCancel={() => setPaste(false)}
                  onLoad={(text, ply) => void (async () => { if (await replaceOk()) await loadFromText(text, ply); })()} />
      )}
      {exporting && (
        <ExportKifu format={prefs.exportFormat} onFormat={(f) => setPref('exportFormat', f)}
                    names={ggfNames(g.side)} onClose={() => setExporting(false)} />
      )}

      {__DEVELOPER__ && asking && ggs?.conn === 'online' && <AskSheet snap={ggs} init={asking} />}

      {/* Last, so a question asked over the viewer or the paste dialog sits on top of it. */}
      {ask && (
        <Confirm title={ask.title} body={ask.body} ok={ask.ok} danger={ask.danger}
                 onCancel={() => { ask.done(false); setAsk(null); }}
                 onOk={() => { ask.done(true); setAsk(null); }} />
      )}

      <Toasts items={g.toasts} onDismiss={g.dismiss} />
    </AppFrame>
  );
}

const envLabels = (): Record<string, string> => ({
  KUROOBI_NO_RATED: t('app.env.no_rated'),
  KUROOBI_GGS_DEMO: t('app.env.ggs_demo'),
  KUROOBI_GGS_AUTOCONNECT: t('app.env.autoconnect'),
  KUROOBI_GGS_AUTOVIEW: t('app.env.autoview'),
  KUROOBI_GGS_AUTOWATCH: t('app.env.autowatch'),
  KUROOBI_GGS_AUTOLOOK: t('app.env.autolook'),
  KUROOBI_AUTOPLAY: t('app.env.autoplay'),
  KUROOBI_THEME: t('app.env.theme'),
  KUROOBI_LEARN_LOG: t('app.env.learn_log'),
  KUROOBI_SESSION_LOCK: t('app.env.session_lock'),
  KUROOBI_WEIGHTS_DIR: t('app.env.weights_dir'),
});

function EnvTags({ items }: { items: [string, string][] }) {
  if (!__DEVELOPER__ || !items.length) return null;
  const title = items.map(([k, v]) => `${k}=${v}`).join('\n');
  const names = envLabels();
  return (
    <div className="k-env" title={title}>
      {items.map(([k, v]) => {
        const label = names[k] ?? k.replace(/^KUROOBI_/, '');
        const val = v === '1' || v.includes('/') ? '' : v;
        return (
          <span key={k} className="k-env-tag">
            {label}
            {val && <span className="k-env-val">{val}</span>}
          </span>
        );
      })}
    </div>
  );
}

function ggfNames(side: 'black' | 'white' | 'both' | 'off'): [string, string] {
  const me = t('kifu.player');
  if (side === 'both') return ['KUROOBI', 'KUROOBI'];
  if (side === 'black') return ['KUROOBI', me];
  if (side === 'white') return [me, 'KUROOBI'];
  return [me, me];
}
