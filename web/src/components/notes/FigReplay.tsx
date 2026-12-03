// A record the reader steps through. The board and its StepNav are always there; every other part is asked for by
// the note: the record as a list, lines to switch between, values per move (and a strip of them), a second record
// beside the first, a word on a move.
import React from 'react';
import { t, type Lang } from '../../i18n';
import { legal, parseSquare, play, START, type Position } from '../../lib/othello';
import { Board, BoardDefs } from '../Board';
import { KifuTable, Segmented, StepNav, type Move } from '../ui';
import { cx, Figure, fmt } from './figure';

/** A word on the move that reaches ply n: its value, coloured by `role`, and a note. */
export type ReplayNote = { value?: string; text?: string; role?: 'ok' | 'bad' };
export type ReplayLine = { label: string; moves: string; notes?: Record<number, ReplayNote> };
/** One value per move (null where there is none, such as the other side's moves). */
export type ReplaySeries = { label: string; values: (number | null)[]; unit?: string; digits?: number; bars?: boolean };

type Step = { pos: Position; last: number | null };

/** Every position of a record, [0] the start; it stops at the first illegal move. */
function steps(record: string): { steps: Step[]; moves: Move[] } {
  let pos: Position = { cells: START.slice(), turn: 1 };
  const out: Step[] = [{ pos, last: null }];
  const moves: Move[] = [];
  for (const m of record.toLowerCase().match(/[a-h][1-8]/g) ?? []) {
    const sq = parseSquare(m);
    const color = pos.turn === 1 ? 'b' : 'w';
    const next = play(pos, sq);
    if (!next) break;
    pos = next;
    out.push({ pos, last: sq });
    moves.push({ n: moves.length + 1, move: m, color });
  }
  return { steps: out, moves };
}

const same = (a: Position, b: Position) => a.turn === b.turn && a.cells.every((c, i) => c === b.cells[i]);

export function FigReplay({ lang, caption, moves, lines, at: start = 0, nav = true, list, series, compare, label, notes, marks }: {
  lang: Lang;
  caption: string;
  /** The record (`f5d6c3…`), or several `lines` the reader switches between. */
  moves?: string;
  lines?: ReplayLine[];
  /** The ply shown first. */
  at?: number;
  nav?: boolean;
  /** The record as a list beside the board; a row pressed goes there. */
  list?: boolean;
  series?: ReplaySeries[];
  /** A second record on its own board, stepped with the first; `label` names the first. */
  compare?: { label: string; moves: string };
  label?: string;
  notes?: Record<number, ReplayNote>;
  /** Squares outlined at a ply, as `a1b1…`; a ply not listed has none. */
  marks?: Record<number, string>;
}) {
  const R = (key: string) => t(lang, 'replay.' + key);
  const all: ReplayLine[] = lines ?? [{ label: label ?? '', moves: moves ?? '', notes }];
  const [lineAt, setLine] = React.useState(0);
  const line = all[Math.min(lineAt, all.length - 1)];
  const main = React.useMemo(() => steps(line.moves), [line.moves]);
  const other = React.useMemo(() => (compare ? steps(compare.moves) : null), [compare?.moves]);
  const total = Math.max(main.moves.length, other?.moves.length ?? 0);
  const [at, setAt] = React.useState(Math.min(start, total));
  const go = (n: number) => setAt(Math.max(0, Math.min(total, n)));
  // A shorter line keeps the ply only as far as it goes.
  const pickLine = (i: number) => {
    setLine(i);
    setAt((a) => Math.min(a, steps(all[i].moves).moves.length));
  };
  const here = (s: Step[]) => s[Math.min(at, s.length - 1)];

  const marked = (marks?.[at]?.toLowerCase().match(/[a-h][1-8]/g) ?? []).map(parseSquare);
  const board = (s: Step, own = true) => (
    <Board lang={lang} cells={s.pos.cells} legal={legal(s.pos.cells, s.pos.turn)} last={s.last} marks={own ? marked : undefined} turn={s.pos.turn === 1 ? 'b' : 'w'} coords disabled />
  );
  const stepNav = nav && <StepNav lang={lang} at={at} total={total} onJump={go} />;

  if (compare && other) {
    const sequence = (ms: Move[]) => (
      <span className="rp-seq">
        {ms.slice(0, at).map((m, i) => <React.Fragment key={i}>{i === at - 1 ? <b>{m.move}</b> : m.move}{' '}</React.Fragment>)}
      </span>
    );
    return (
      <Figure caption={caption}>
        <BoardDefs />
        <div className="rp-two">
          {[[label ?? '', main], [compare.label, other]].map(([name, r], i) => {
            const rec = r as ReturnType<typeof steps>;
            return (
              <div key={i}>
                <span className="rp-head">{name as string}</span>
                {board(here(rec.steps), false)}
                {sequence(rec.moves)}
              </div>
            );
          })}
        </div>
        {at > 0 && same(here(main.steps).pos, here(other.steps).pos) && <div className="rp-same"><span>{R('same')}</span></div>}
        {stepNav && <div className="rp-nav">{stepNav}</div>}
      </Figure>
    );
  }

  const note = line.notes?.[at];
  const facts = (series ?? []).map((s) => {
    const v = at > 0 ? s.values[at - 1] : null;
    return [s.label, v === null || v === undefined ? '—' : fmt(v, { digits: s.digits, unit: s.unit })] as const;
  });
  const strip = series?.find((s) => s.bars);
  const side = list || all.length > 1 || note || facts.length > 0;

  return (
    <Figure caption={caption}>
      <BoardDefs />
      <div className={cx(side ? 'fg-boardfig' : 'rp-solo')} style={side ? { alignItems: 'flex-start' } : undefined}>
        <div className="rp-left">
          {board(here(main.steps))}
          {stepNav}
        </div>
        {side && (
          <div className="rp-col">
            {all.length > 1 && (
              <Segmented label={R('lines')} items={all.map((l, i) => ({ label: l.label, on: i === lineAt, onSelect: () => pickLine(i) }))} />
            )}
            {note && (
              <div className="rp-note">
                {at > 0 && <span className="rp-move">{at}. {main.moves[at - 1]?.move}</span>}
                {note.value && <span className={cx(note.role && 'rp-' + note.role)}>{note.value}</span>}
                {note.text && <span className="rp-text">{note.text}</span>}
              </div>
            )}
            {facts.length > 0 && (
              <dl className="fg-kv" style={{ flex: 'none', alignContent: 'start' }}>
                {facts.map(([k, v]) => [<dt key={k + 't'}>{k}</dt>, <dd key={k}>{v}</dd>])}
              </dl>
            )}
            {list && (
              <div className="rp-list">
                <KifuTable lang={lang} moves={main.moves} current={at} onSelect={go} columns="none" />
              </div>
            )}
          </div>
        )}
      </div>
      {strip && <Strip series={strip} at={at} onJump={go} />}
    </Figure>
  );
}

/** One column per move, the moves played so far in `accent`, the current one in `text`; pressed or dragged, it moves
 *  there, as the eval graph does. */
function Strip({ series, at, onJump }: { series: ReplaySeries; at: number; onJump: (n: number) => void }) {
  const n = series.values.length;
  const top = Math.max(0, ...series.values.map((v) => v ?? 0)) || 1;
  const jump = (e: React.PointerEvent<HTMLDivElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    onJump(Math.floor(((e.clientX - r.left) / r.width) * n) + 1);
  };
  return (
    <div className="rp-tl">
      <div className="rp-tl-head"><span>{series.label}</span><span>{fmt(top, { digits: series.digits, unit: series.unit })}</span></div>
      <div className="rp-tl-cols" style={{ gridTemplateColumns: `repeat(${n}, 1fr)` }} aria-hidden="true"
        onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); jump(e); }}
        onPointerMove={(e) => { if (e.buttons) jump(e); }}>
        {series.values.map((v, i) => (
          <i key={i} className={cx(v === null && 'q', i === at - 1 ? 'now' : i < at - 1 && 'past')}
            style={{ height: ((v ?? 0) / top) * 100 + '%' }} />
        ))}
      </div>
      <div className="rp-tl-axis" style={{ gridTemplateColumns: `repeat(${n}, 1fr)` }} aria-hidden="true">
        {series.values.map((_, i) => <span key={i}>{i === 0 || (i + 1) % 10 === 0 ? i + 1 : ''}</span>)}
      </div>
    </div>
  );
}

