// Kind A: a flow down one main line, branches to its right, side inputs into it, parallel columns and loops back up.
import type { ReactNode } from 'react';
import { cx, Figure, rich, type LegendItem, type Role } from './figure';

export interface FlowNode {
  /** The box's text; `code` between backticks. */
  n: string;
  /** A second line in `t-meta` `sub`. */
  sub?: string;
  /** A value in the box, large and bold (a tree's backed-up values). */
  val?: string;
  role?: Role;
  /** A decision: a pill. */
  dec?: boolean;
}
/** A box beside the main line, and the edge to it (or, for `from`, from it). */
export interface FlowBranch extends FlowNode {
  label?: string;
  dashed?: boolean;
}
export interface FlowStep extends FlowNode {
  /** The edge arriving here from the step above: its label, dashed, arrow heads at both ends. */
  label?: string;
  dashed?: boolean;
  both?: boolean;
  /** Named, so that a later step's `back` can return here. */
  id?: string;
  /** Branches to the right, the first beside this box, the others under it. */
  to?: FlowBranch | FlowBranch[];
  /** A side input pointing into this box from the right. */
  from?: FlowBranch;
  /** A loop from this box back up to the step with that id. */
  back?: { to: string; label?: string };
}
/** Two columns side by side, split from the main line and joined back into it. */
export interface FlowPar {
  par: [FlowStep[], FlowStep[]];
}
export type FlowItem = FlowStep | FlowPar;

const isPar = (s: FlowItem): s is FlowPar => 'par' in s;

function Node({ s }: { s: FlowNode }) {
  return (
    <div className={cx('fg-node', s.dec && 'fg-dec', s.role && 'fg-' + s.role)}>
      {rich(s.n)}
      {s.val !== undefined && <span className="fg-val">{s.val}</span>}
      {s.sub && <small>{rich(s.sub)}</small>}
    </div>
  );
}

function Down({ s, short }: { s: { label?: string; dashed?: boolean; both?: boolean }; short?: boolean }) {
  return (
    <div className={cx('fg-down', s.dashed && 'fg-dash', s.both && 'fg-both', short && !s.label && 'fg-short')}>
      {s.both && <i className="fg-head-up" />}
      {rich(s.label)}
    </div>
  );
}

export function FigFlow({ caption, steps, legend }: { caption: string; steps: FlowItem[]; legend?: LegendItem[] }) {
  // Which rows a loop runs past: from its target's box down to the box it leaves.
  const ids = new Map<string, number>();
  steps.forEach((s, i) => !isPar(s) && s.id && ids.set(s.id, i));
  const loop: { top: number; bot: number }[] = [];
  steps.forEach((s, i) => {
    if (isPar(s) || !s.back) return;
    const top = ids.get(s.back.to);
    if (top === undefined || top > i) throw new Error(`FigFlow: back.to "${s.back.to}" names no step above`);
    loop.push({ top, bot: i });
  });
  const inLoop = (i: number, edge = false) => loop.some((l) => (edge ? i > l.top && i <= l.bot : i >= l.top && i <= l.bot));
  const narrow = steps.every((s) => !isPar(s) && !s.to && !s.from && !s.back);

  const rows: ReactNode[] = [];
  steps.forEach((s, i) => {
    const last = i === steps.length - 1;
    const afterPar = i > 0 && isPar(steps[i - 1]);
    if (isPar(s)) {
      rows.push(<div key={i + 's'} className="fg-split" />);
      rows.push(
        <div key={i} className="fg-par">
          {s.par.map((col, c) => (
            <div key={c} className="fg-col">
              {col.map((t, j) => [<Down key={j + 'e'} s={t} short={j === 0} />, <Node key={j} s={t} />])}
            </div>
          ))}
        </div>,
      );
      rows.push(<div key={i + 'm'} className="fg-merge" />);
      return;
    }
    if (i > 0) {
      rows.push(
        <div key={i + 'e'} className={cx('fg-step', inLoop(i, true) && 'fg-lp')}>
          <Down s={s} short={afterPar} />
          {inLoop(i, true) && <i className="fg-loop" />}
        </div>,
      );
    }
    const to = s.to ? (Array.isArray(s.to) ? s.to : [s.to]) : [];
    const beside = s.from ? { b: s.from, back: true } : to.length ? { b: to[0], back: false } : null;
    const under = s.from ? to : to.slice(1);
    const lp = inLoop(i);
    const top = loop.some((l) => l.top === i);
    rows.push(
      <div key={i} className={cx('fg-step', (!last || under.length > 0) && 'fg-cont', lp && 'fg-lp')}>
        <div className={cx('fg-node', s.dec && 'fg-dec', s.role && 'fg-' + s.role)}>
          {rich(s.n)}
          {s.val !== undefined && <span className="fg-val">{s.val}</span>}
          {s.sub && <small>{rich(s.sub)}</small>}
          {top && <i className="fg-loop fg-loop-top" />}
          {s.back && <i className="fg-loop fg-loop-bot" />}
        </div>
        {beside && (
          <div className={cx('fg-right', beside.back && 'fg-back', beside.b.dashed && 'fg-dash')}>
            <span>{rich(beside.b.label)}</span>
          </div>
        )}
        {beside && <Node s={beside.b} />}
        {s.back?.label && <span className="fg-loop-label">{rich(s.back.label)}</span>}
        {lp && !top && !s.back && <i className="fg-loop" />}
      </div>,
    );
    under.forEach((b, j) => {
      const end = last && j === under.length - 1;
      rows.push(
        <div key={i + 't' + j} className={cx('fg-step', !end && 'fg-cont', lp && !s.back && 'fg-lp')}>
          <div className={cx('fg-tee', end && 'fg-end')} />
          <div className={cx('fg-right', b.dashed && 'fg-dash')}><span>{rich(b.label)}</span></div>
          <Node s={b} />
          {lp && !s.back && <i className="fg-loop" />}
        </div>,
      );
    });
  });

  return (
    <Figure caption={caption} legend={legend}>
      <div className={cx('fg-flow', narrow && 'fg-narrow')}>{rows}</div>
    </Figure>
  );
}
