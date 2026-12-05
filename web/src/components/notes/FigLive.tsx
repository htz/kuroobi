// A figure KUROOBI fills in on the reader's device: the board, what to run, and what it took. The engine loads only
// when the reader first presses a button; the table or the bars under the board gain a row per run.
import React from 'react';
import { t, type Lang } from '../../i18n';
import type { Engine } from '../../engine/client';
import { useEngine } from '../../engine/useEngine';
import { MODEL_INDEX, type ModelIndex } from '../../engine/protocol';
import { FFO_SETS } from '../../lib/ffo';
import { legal, replay, squareName, type Position } from '../../lib/othello';
import { Board, BoardDefs, EvalLegend, type EvalInfo } from '../Board';
import { Busy, Button, compact, Progress, Select } from '../ui';
import { fmt } from './figure';

export type LiveDemo = 'solve' | 'selective' | 'tt' | 'clock';

const PROBLEMS = [40, 41, 44];
/** The middle game the table and the clock read: the solver empties its own table every solve, so only the
 *  midgame search shows a table kept between runs. */
const MIDGAME = replay('f5d6c4d3c3f4f6f3e6e7f7c5e3e2g3b4g5g6d8h5b5b3h4f2').pos;
const TT_DEPTH = 20;
const CLOCKS = [60, 10, 3];

const problem = (no: number) => FFO_SETS.flatMap((s) => s.problems.map((p) => ({ set: s.name, p }))).find((x) => x.p.no === no)!;

/** A run, given the engine once it is ready. */
/** `dropped` tells whether Stop was pressed since the job began: a stopped search still answers, cut short. */
type Job = (engine: Engine, dropped: () => boolean) => Promise<void>;
type Row = { label: string; cells: string[] };
/** `live` while the search runs: `used` is then the time since the budget came. */
type ClockRow = { s: number; budget: number; used: number; live?: boolean; move?: number; score?: number; depth?: number; nodes?: number };

export function FigLive({ lang, demo, caption }: { lang: Lang; demo: LiveDemo; caption: string }) {
  const L = (key: string, vars?: Record<string, string | number>) => t(lang, 'live.' + key, vars);
  const K = (key: string, vars?: Record<string, string | number>) => t(lang, 'kifu.' + key, vars);
  const P = (key: string) => t(lang, 'play.' + key);
  const sec = (ms: number, digits = 2) => K('seconds', { s: (ms / 1000).toFixed(digits) });

  const [wanted, setWanted] = React.useState(false);
  const { engine, progress, ready, failed } = useEngine(wanted);
  const [size, setSize] = React.useState<number | null>(null);
  const [job, setJob] = React.useState<null | Job>(null);
  const [running, setRunning] = React.useState(false);

  const [no, setNo] = React.useState(PROBLEMS[0]);
  const [secs, setSecs] = React.useState(10);
  const [evals, setEvals] = React.useState<Record<number, EvalInfo>>({});
  const [kv, setKv] = React.useState<[string, string][]>([]);
  const [rows, setRows] = React.useState<Row[]>([]);
  const [clockRows, setClockRows] = React.useState<ClockRow[]>([]);
  const tick = React.useRef(0);
  const gen = React.useRef(0);
  const tt = React.useRef({ runs: 0, cleared: true });
  const [ttCleared, setTtCleared] = React.useState(true);

  const midgame = demo === 'tt' || demo === 'clock';
  const pos: Position = midgame ? MIDGAME : problem(no).p.pos;
  const empties = pos.cells.filter((c) => c === 0).length;

  React.useEffect(() => {
    fetch(MODEL_INDEX, { cache: 'no-cache' }).then((r) => (r.ok ? r.json() : null)).then((m: ModelIndex | null) => {
      if (m) setSize([m, m.order, m.book].reduce((n, f) => n + (f ? f.sent ?? f.bytes : 0), 0));
    }, () => {});
  }, []);

  // A press before the engine is ready waits here for it.
  React.useEffect(() => {
    if (!job || !ready || !engine) return;
    setJob(null);
    setRunning(true);
    const g = gen.current;
    job(engine, () => g !== gen.current).catch((e: unknown) => console.error(e)).finally(() => setRunning(false));
  }, [job, ready, engine]);

  const start = (f: Job) => {
    setWanted(true);
    setJob(() => f);
  };
  const stop = () => {
    cancelAnimationFrame(tick.current);
    setClockRows((rs) => rs.filter((r) => !r.live));
    setJob(null);
    setRunning(false);
    gen.current++;
    engine?.cancel();
  };
  const pick = (v: number) => {
    setNo(v);
    setEvals({});
    setKv([]);
    setRows([]);
  };

  const solve = () => start(async (e, dropped) => {
    await e.newGame();
    const r = await e.analyzeTimed(pos.cells, pos.turn, empties);
    if (dropped()) return;
    setEvals(Object.fromEntries(r.moves.map((m, i) => [m.move, { score: m.score, best: i === 0, src: 'solve' as const }])));
    setKv([
      [L('value'), fmt(Math.round(r.moves[0]?.score ?? 0), { sign: true })],
      [L('best'), r.moves[0] ? squareName(r.moves[0].move) : '—'],
      [K('nodesLabel'), Math.round(r.nodes).toLocaleString('en')],
      [K('timeLabel'), sec(r.ms)],
      [K('npsLabel'), compact(r.ms > 0 ? r.nodes / (r.ms / 1000) : 0)],
    ]);
  });

  const selective = (exact: boolean) => start(async (e, dropped) => {
    await e.newGame();
    // One square short of the solve, the levels' rule reads it selectively at its mildest cut.
    const c = await e.choose(pos.cells, pos.turn, { depth: 60, solve: exact ? empties : empties - 1 }, false);
    if (dropped()) return;
    const row: Row = {
      label: exact ? L('exact') : L('selective'),
      cells: [fmt(Math.round(c.score), { sign: true }), c.selective ? c.selective + '%' : '—', Math.round(c.nodes).toLocaleString('en'), sec(c.ms)],
    };
    // Selective above exact, whichever ran first.
    setRows((rs) => [L('selective'), L('exact')].flatMap((l) => (l === row.label ? [row] : rs.filter((r) => r.label === l))));
  });

  const read = () => start(async (e, dropped) => {
    if (tt.current.runs === 0) await e.newGame();
    const c = await e.choose(pos.cells, pos.turn, { depth: TT_DEPTH, solve: 0 }, false);
    if (dropped()) return;
    const n = ++tt.current.runs;
    const label = tt.current.cleared && n > 1 ? L('cleared', { n }) : L('nth', { n });
    tt.current.cleared = false;
    setTtCleared(false);
    setRows((rs) => [...rs, { label, cells: [Math.round(c.nodes).toLocaleString('en'), sec(c.ms)] }]);
  });
  const clear = () => start(async (e) => {
    await e.newGame();
    tt.current.cleared = true;
    setTtCleared(true);
  });

  const clock = () => start(async (e, dropped) => {
    // Each move starts from an empty table, as a game's first move on this clock would.
    await e.newGame();
    const put = (row: ClockRow) => setClockRows((rs) => [...rs.filter((r) => r.s !== secs), row].sort((a, b) => b.s - a.s));
    let first = 0;
    const c = await e.clock(pos.cells, pos.turn, secs * 1000, (budget) => {
      first = budget;
      const t0 = performance.now();
      const frame = () => {
        put({ s: secs, budget, used: performance.now() - t0, live: true });
        tick.current = requestAnimationFrame(frame);
      };
      frame();
    }, false);
    cancelAnimationFrame(tick.current);
    if (dropped()) return;
    // A hard position lengthens the budget while it reads; a move taken without a search has none and keeps the first.
    put({ s: secs, budget: c.budget || first, used: c.ms, move: c.move, score: c.score, depth: c.depth, nodes: c.nodes });
  });

  const loading = wanted && !ready && !failed;
  const busy = running || (job !== null && !failed);
  const off = !!failed || (loading && job === null);
  // The run's own button turns into Stop while it reads; the others wait.
  const primary = (label: string, onClick: () => void) =>
    busy
      ? <Button kind="secondary" disabled={loading} onClick={stop}>{P('stop')}</Button>
      : <Button kind="primary" disabled={off} onClick={onClick}>{label}</Button>;
  const second = (label: string, onClick: () => void, disabled = false) =>
    <Button kind="secondary" disabled={off || busy || disabled} onClick={onClick}>{label}</Button>;

  const buttons = demo === 'solve' ? [primary(L('solve'), solve)]
    : demo === 'selective' ? [primary(L('selective'), () => selective(false)), second(L('exact'), () => selective(true))]
    : demo === 'tt' ? [primary(L('read'), read), second(L('clear'), clear, ttCleared)]
    : [primary(L('choose'), clock)];

  const mb = (b: number) => (b / 1e6).toFixed(1);
  const head = demo === 'selective' ? [L('how'), L('value'), L('confidence'), K('nodesLabel'), K('timeLabel')]
    : [L('run'), K('nodesLabel'), K('timeLabel')];
  const shownEvals = demo === 'solve' && Object.keys(evals).length > 0;
  // The clock's moves carry their values on the board, the latest run's over an earlier one on the same square.
  const clockEvals: Record<number, EvalInfo> = Object.fromEntries(
    clockRows.filter((r) => r.move !== undefined && r.move >= 0).map((r) => [r.move!, { score: Math.round(r.score ?? 0), best: false }]));
  const boardEvals = shownEvals ? evals : demo === 'clock' && clockRows.length > 0 ? clockEvals : undefined;

  return (
    <figure className="fg">
      <BoardDefs />
      <div className="fg-body">
        <div className="fg-boardfig" style={{ alignItems: 'flex-start' }}>
          <div style={{ width: 'min(300px, 100%)', flex: 'none', display: 'flex', flexDirection: 'column', gap: 8 }}>
            <Board lang={lang} cells={pos.cells} legal={shownEvals ? Object.keys(evals).map(Number) : legal(pos.cells, pos.turn)}
              evals={boardEvals} turn={pos.turn === 1 ? 'b' : 'w'} coords disabled />
            {shownEvals && <EvalLegend lang={lang} />}
          </div>
          <div style={{ flex: '1 1 240px', minWidth: 0, display: 'flex', flexDirection: 'column', gap: 16 }}>
            {!midgame && (
              <Select label={L('position')} value={String(no)} disabled={busy} onChange={(v) => pick(Number(v))}
                options={PROBLEMS.map((n) => {
                  const { set, p } = problem(n);
                  return [String(n), L('empties', { set, no: n, e: p.empties })];
                })} />
            )}
            {demo === 'clock' && (
              <Select label={L('clock')} value={String(secs)} disabled={busy} onChange={(v) => setSecs(Number(v))}
                options={CLOCKS.map((s) => [String(s), K('seconds', { s })])} />
            )}
            <div className="pa-buttons" style={buttons.length === 1 ? { gridTemplateColumns: '1fr' } : undefined}>
              {buttons.map((b, i) => <React.Fragment key={i}>{b}</React.Fragment>)}
            </div>
            {!wanted && size !== null && <span className="pa-meta">{L('size', { mb: mb(size) })}</span>}
            {loading && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                <Busy>{P('loading')}</Busy>
                <Progress value={progress ? progress.loaded / progress.total : 0} label={P('loadingAria')} />
                {/* Progress counts the files as read; the reader is told what downloads. */}
                {progress && size !== null && <span className="pa-mono">{mb((progress.loaded / progress.total) * size)} / {mb(size)} MB</span>}
              </div>
            )}
            {failed && (
              <div className="pa-failed" role="alert">
                <span className="pa-strong">{P('loadFailed')}</span>
                <Button style={{ marginLeft: 'auto' }} onClick={() => location.reload()}>{P('reload')}</Button>
              </div>
            )}
            {running && <Busy>{L('reading')}</Busy>}
            {demo === 'solve' && kv.length > 0 && (
              <dl className="fg-kv" style={{ flex: 'none', alignContent: 'start' }}>
                {kv.map(([k, v]) => [<dt key={k + 't'}>{k}</dt>, <dd key={k}>{v}</dd>])}
              </dl>
            )}
          </div>
        </div>
        {(demo === 'selective' || demo === 'tt') && rows.length > 0 && (
          <div className="na-table" style={{ margin: '24px 0 0' }}>
            <table>
              <thead><tr>{head.map((h, i) => <th key={h} style={i ? { textAlign: 'right' } : undefined}>{h}</th>)}</tr></thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.label}>
                    <td>{r.label}</td>
                    {r.cells.map((c, i) => <td key={i} style={{ textAlign: 'right', fontFamily: 'var(--ff-code)' }}>{c}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {demo === 'clock' && clockRows.length > 0 && (
          <div style={{ marginTop: 24 }}>
            <div className="fg-legend">
              <span><i className="fg-key fg-key-quiet" />{L('budget')}</span>
              <span><i className="fg-key" />{L('used')}</span>
              {clockRows.some((r) => r.used > r.budget) && <span><i className="fg-key fg-key-bad" />{L('over')}</span>}
            </div>
            <div className="na-table fg-clock">
              <table>
                <thead>
                  <tr>
                    <th>{L('clock')}</th>
                    <th className="fg-time">{K('timeLabel')}</th>
                    <th>{K('move')}</th>
                    {[K('evalLabel'), K('depthLabel'), K('nodesLabel')].map((h) => <th key={h} style={{ textAlign: 'right' }}>{h}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {clockRows.map((r) => {
                    // The budget sits at 80% from the press, so an overrun runs on past its mark; past the whole
                    // track the track rescales.
                    const full = Math.max(r.budget / 0.8, r.used, 1);
                    const pct = (x: number) => (x / full) * 100 + '%';
                    const over = r.used > r.budget;
                    const done = r.move !== undefined;
                    return (
                      <tr key={r.s}>
                        <td>{K('seconds', { s: r.s })}</td>
                        <td>
                          <div className="fg-bar-track">
                            <i className="fg-bar fg-quiet" style={{ left: 0, width: pct(r.budget) }} />
                            <i className="fg-bar" style={{ left: 0, width: pct(Math.min(r.used, r.budget)) }} />
                            {over && <i className="fg-bar fg-over" style={{ left: pct(r.budget), width: pct(r.used - r.budget) }} />}
                            <i className="fg-bar-mark" style={{ left: pct(r.budget) }} />
                          </div>
                          <div className={over ? 'fg-bar-val fg-over' : 'fg-bar-val'}>{(r.used / 1000).toFixed(2)} / {sec(r.budget)}</div>
                        </td>
                        <td className="fg-code" data-label={K('move')}>{done && r.move! >= 0 ? squareName(r.move!) : '—'}</td>
                        <td className="fg-num" data-label={K('evalLabel')}>{done ? fmt(Math.round(r.score ?? 0), { sign: true }) : '—'}</td>
                        <td className="fg-num" data-label={K('depthLabel')}>{done ? r.depth : '—'}</td>
                        <td className="fg-num" data-label={K('nodesLabel')}>{done ? Math.round(r.nodes ?? 0).toLocaleString('en') : '—'}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
      <figcaption>
        <b className="fg-n" />
        <span>{caption}</span>
      </figcaption>
    </figure>
  );
}
