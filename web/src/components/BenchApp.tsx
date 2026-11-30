import { navigate } from 'astro:transitions/client';
import React from 'react';
import { useEngine } from '../engine/useEngine';
import { href, t, type Lang } from '../i18n';
import { FFO_SETS, readObf, solvedRight, type ProblemSet } from '../lib/ffo';
import { legal, squareName } from '../lib/othello';
import { boardText } from '../lib/record';
import { Board, BoardDefs, type EvalInfo } from './Board';
import { BenchTable, Button, Field, Panel, Progress, Segmented, Select, SolveBar, Toast, type BenchRow } from './ui';

/** Each problem is solved to the end from empty tables, as FFO times are taken. */
const SOLVE_ALL = { depth: 1, solve: 64 };

type Got = NonNullable<BenchRow['got']>;

/** The file is read whole in the page; past this a phone's browser would struggle. */
const OBF_MAX_BYTES = 10 << 20;

// Kept for the visit, so leaving for study (another page) and coming back finds the results and the loaded obfs again.
let kept: { sets: ProblemSet[]; which: number; got: (Got | undefined)[]; picked: number[]; selected: number } | null = null;

export default function BenchApp({ lang }: { lang: Lang }) {
  const L = (key: string, vars?: Record<string, string | number>) => t(lang, 'play.' + key, vars);
  const B = (key: string, vars?: Record<string, string | number>) => t(lang, 'bench.' + key, vars);
  const { engine, progress, ready, failed } = useEngine(true);
  const [sets, setSets] = React.useState<ProblemSet[]>(FFO_SETS);
  const [which, setWhich] = React.useState(2);
  const [note, setNote] = React.useState<string | null>(null);
  const picker = React.useRef<HTMLInputElement>(null);
  const [got, setGot] = React.useState<(Got | undefined)[]>([]);
  const [picked, setPicked] = React.useState<number[]>([]);
  const [running, setRunning] = React.useState<{ at: number; done: number; total: number } | null>(null);
  const [selected, setSelected] = React.useState(0);
  const gen = React.useRef(0);
  // After hydration, which has to match the server's render; before paint, so the defaults never show.
  React.useLayoutEffect(() => {
    if (!kept) return;
    setSets(kept.sets);
    setWhich(kept.which);
    setGot(kept.got);
    setPicked(kept.picked);
    setSelected(kept.selected);
  }, []);
  const first = React.useRef(true);
  React.useEffect(() => {
    // The first render's defaults must not take the place of what is being restored.
    if (first.current) first.current = false;
    else kept = { sets, which, got, picked, selected };
  }, [sets, which, got, picked, selected]);
  const set = sets[which];
  const problem = set.problems[selected];

  const pick = (i: number) => {
    setWhich(i);
    setGot([]);
    setPicked([]);
    setSelected(0);
  };

  const flash = (text: string) => {
    setNote(text);
    setTimeout(() => setNote(null), 2000);
  };
  // A file read in becomes a set of its own, chosen at once; its problems are numbered from 1.
  const load = async (f: File | undefined) => {
    if (!f) return;
    if (f.size > OBF_MAX_BYTES) {
      flash(B('tooBig'));
      return;
    }
    const problems = readObf(await f.text());
    if (!problems.length) {
      flash(B('loadBad'));
      return;
    }
    const added = { name: f.name, label: f.name, problems };
    setSets((all) => [...all, added]);
    pick(sets.length);
  };

  const run = async (problems: number[]) => {
    if (!engine) return;
    const g = ++gen.current;
    const todo = [...problems].sort((a, b) => a - b);
    for (const [done, i] of todo.entries()) {
      const p = set.problems[i];
      setRunning({ at: i, done, total: todo.length });
      setSelected(i);
      await engine.newGame();
      const c = await engine.choose(p.pos.cells, p.pos.turn, SOLVE_ALL);
      if (g !== gen.current) return;
      const r: Got = { move: squareName(c.move), score: c.score, right: solvedRight(p, c.move, c.score), ms: c.ms, nodes: c.nodes };
      setGot((all) => { const next = all.slice(); next[i] = r; return next; });
      setPicked((all) => all.filter((x) => x !== i));
    }
    setRunning(null);
  };

  const stop = () => {
    gen.current++;
    engine?.restart();
    setRunning(null);
  };

  const rows: BenchRow[] = set.problems.map((p, i) => ({
    no: p.no, empties: p.empties, got: got[i], running: running?.at === i,
    answer: p.best && p.score !== undefined ? { moves: p.best, score: p.score } : undefined,
  }));
  const everyOne = set.problems.map((_, i) => i);
  const unsolved = everyOne.filter((i) => !got[i]);
  const rest = unsolved.length ? unsolved : everyOne;
  const study = () => void navigate(href(lang, '/play/study/') + '?' + new URLSearchParams({ start: boardText(problem.pos) }));
  // The obf's values on the board, the best in bold; no mark, as nothing says how they were found.
  const evals: Record<number, EvalInfo> = Object.fromEntries((problem.values ?? []).map((v) =>
    [v.sq, { score: v.score, best: v.score === problem.score }]));
  const busy = running !== null;

  return (
    <div className="pa">
      <BoardDefs />
      <div className="pa-bar">
        <h1 className="pa-title">Kuroobi for web</h1>
        <Segmented label={L('modes')} items={[
          { label: L('title'), href: href(lang, '/play/'), on: false },
          { label: L('studyTitle'), href: href(lang, '/play/study/'), on: false },
          { label: L('benchTitle'), href: href(lang, '/play/bench/'), on: true },
        ]} />
      </div>

      {note && <Toast>{note}</Toast>}

      {failed && (
        <div role="alert" className="pa-failed">
          <span className="pa-strong">{L('loadFailed')}</span>
          <Button onClick={() => location.reload()} style={{ marginLeft: 'auto' }}>{L('reload')}</Button>
        </div>
      )}

      {!ready && !failed && (
        <div role="status" className="pa-loading">
          <span className="pa-strong">{L('loading')}</span>
          <span className="pa-loading-bar"><Progress value={progress?.total ? progress.loaded / progress.total : 0} label={L('loadingAria')} /></span>
          <span className="pa-mono">
            {progress ? `${(progress.loaded / 1e6).toFixed(1)}${progress.total ? ` / ${(progress.total / 1e6).toFixed(1)}` : ''} MB` : ''}
          </span>
        </div>
      )}

      <div className="pa-cols">
        <div className="pa-left">
          <div className="pa-o-kifu">
            <Panel id="bench-results" title={B('results')} note={B('done', { done: rows.filter((r) => r.got).length, n: rows.length })}>
              <BenchTable lang={lang} rows={rows} current={selected} onSelect={setSelected} locked={busy} picked={picked}
                onPick={(i) => setPicked((all) => (all.includes(i) ? all.filter((x) => x !== i) : [...all, i]))}
                onPickAll={(on) => setPicked((all) => [...all.filter((i) => !rest.includes(i)), ...(on ? rest : [])])} />
            </Panel>
          </div>
        </div>
        <div className="pa-right">
          <div className="pa-o-main">
            <Panel id="bench-run" title={B('panel')} note={ready && engine ? B('threads', { n: engine.threads }) : undefined}>
              <Field label={B('set')}>
                <Select label={B('set')} value={String(which)} disabled={busy} onChange={(v) => pick(+v)}
                  options={sets.map((s, i) => [String(i), s.label] as [string, string])} />
              </Field>
              <Button icon="file" disabled={busy} onClick={() => picker.current?.click()}>{B('loadObf')}</Button>
              <input ref={picker} type="file" hidden
                onChange={(e) => { void load(e.target.files?.[0]); e.target.value = ''; }} />
              <Button kind="primary" disabled={!ready || busy} onClick={() => void run(picked.length ? picked : rest)}>
                {picked.length
                  ? B(picked.length === 1 ? 'runOne' : 'run', { n: picked.length })
                  : B(!unsolved.length ? 'solveAgain' : rest.length < everyOne.length ? 'solveRest' : 'solveAll', { n: rest.length })}
              </Button>
            </Panel>
          </div>
          <div className="pa-o-board pa-bench-board">
            <figure className="pa-figure">
              <div className={'pa-board' + (ready ? '' : ' pa-dim')}>
                <Board lang={lang} cells={problem.pos.cells} legal={legal(problem.pos.cells, problem.pos.turn)}
                  evals={evals} turn={problem.pos.turn === 1 ? 'b' : 'w'} last={null} coords disabled onPlay={() => {}} />
              </div>
              <figcaption className="pa-meta">
                {B('caption', { set: set.name, no: problem.no, e: problem.empties, side: L(problem.pos.turn === 1 ? 'black' : 'white') })}
              </figcaption>
              <Button disabled={busy} onClick={study}>{t(lang, 'notes.openInStudy')}</Button>
            </figure>
          </div>
        </div>
      </div>

      {(picked.length > 0 || busy) && (
        <SolveBar lang={lang} count={picked.length} running={running ?? undefined} disabled={!ready}
          onClear={() => setPicked([])} onSolve={() => void run(picked)} onStop={stop} />
      )}
    </div>
  );
}
