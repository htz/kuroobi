// Kind B: lanes of steps compared one above the other, and a sequence of messages between participants.
import type { CSSProperties } from 'react';
import { cx, Figure, rich, type LegendItem, type Role } from './figure';

export interface LaneStep {
  n: string;
  sub?: string;
  role?: Role;
}
export interface Lane {
  head: string;
  /** Beside the head, in `sub`. */
  note?: string;
  steps: LaneStep[];
  /** Its arrows carry something over (`ok`, thick); `foot` says what. */
  strong?: boolean;
  foot?: string;
}

export function FigLanes({ caption, lanes, legend }: { caption: string; lanes: Lane[]; legend?: LegendItem[] }) {
  const n = Math.max(...lanes.map((l) => l.steps.length));
  return (
    <Figure caption={caption} legend={legend}>
      <div className={cx('fg-lanes', n > 3 && 'fg-lanes-long')} style={{ '--n': n } as CSSProperties}>
        {lanes.map((l, i) => (
          <div key={i} className="fg-lane-box">
            <div className="fg-lane-head">
              {rich(l.head)}
              {l.note && <small>{rich(l.note)}</small>}
            </div>
            <div className="fg-lane">
              {l.steps.map((s, j) => [
                j > 0 && <i key={j + 'a'} className={cx('fg-to', l.strong && 'fg-strong')} />,
                <div key={j} className={cx('fg-node', s.role && 'fg-' + s.role)}>
                  {rich(s.n)}
                  {s.sub && <small>{rich(s.sub)}</small>}
                </div>,
              ])}
            </div>
            {l.foot && (
              <div className="fg-lane-note">
                <i className={cx('fg-to', l.strong && 'fg-strong')} />
                {rich(l.foot)}
              </div>
            )}
          </div>
        ))}
      </div>
    </Figure>
  );
}

type Who = number | string;
export type SeqStep =
  | { from: Who; to: Who; text: string; dashed?: boolean }
  | { self: Who; text: string }
  | { note: Who; text: string };

export function FigSequence({ caption, who, steps, legend }: { caption: string; who: string[]; steps: SeqStep[]; legend?: LegendItem[] }) {
  const n = who.length;
  const at = (w: Who) => {
    const i = typeof w === 'number' ? w : who.indexOf(w);
    if (i < 0 || i >= n) throw new Error(`FigSequence: no participant ${w}`);
    return i;
  };
  // A participant's lifeline runs down the middle of its column.
  const x = (i: number) => ((2 * i + 1) / (2 * n)) * 100;
  return (
    <Figure caption={caption} legend={legend}>
      <div className="fg-seq" style={{ gridTemplateColumns: `repeat(${n}, minmax(0, 1fr))` }}>
        {who.map((_, i) => <i key={'l' + i} className="fg-seq-life" style={{ left: x(i) + '%' }} />)}
        {who.map((w, i) => <div key={'w' + i} className="fg-seq-who">{rich(w)}</div>)}
        {steps.map((s, k) => {
          if ('note' in s) {
            return <div key={k} className="fg-seq-note" style={{ gridColumn: at(s.note) + 1 }}>{rich(s.text)}</div>;
          }
          if ('self' in s) {
            const i = at(s.self);
            // The label goes to the side with more room; the loop always turns right.
            const left = i >= n / 2;
            const style = left ? { right: `calc(${100 - x(i)}% + 8px)`, textAlign: 'right' as const } : { left: `calc(${x(i)}% + 36px)` };
            return (
              <div key={k} className="fg-seq-msg">
                <span style={style}>{rich(s.text)}</span>
                <i className="fg-seq-self" style={{ left: x(i) + '%' }} />
              </div>
            );
          }
          const a = at(s.from), b = at(s.to);
          const l = Math.min(x(a), x(b)), w = Math.abs(x(b) - x(a));
          return (
            <div key={k} className="fg-seq-msg">
              <span style={{ left: `calc(${l}% + 6px)` }}>{rich(s.text)}</span>
              <i className={cx(b > a ? 'fg-r' : 'fg-l', s.dashed && 'fg-dash')} style={{ left: l + '%', width: w + '%' }} />
            </div>
          );
        })}
      </div>
    </Figure>
  );
}
