// The frame every figure in a note shares (design-system/web: Figures), and what the figure components have in common.
import type { ReactNode } from 'react';

/** What a box or a bar stands for: its edge and tint come from the colour tokens. */
export type Role = 'main' | 'ok' | 'bad' | 'approx' | 'fixed' | 'ref';
/** A legend's mark: a role's swatch, a quiet (grey) one, a line, a mask's light square, or the strong arrow. */
export type KeyKind = Role | 'quiet' | 'line' | 'line-quiet' | 'm1' | 'strong';
export type LegendItem = [label: string, key: KeyKind];

/** Figure text: the parts between backticks are set as code. */
export function rich(s: string | number | undefined): ReactNode {
  if (s === undefined || s === '') return null;
  const parts = String(s).split('`');
  return parts.length === 1 ? parts[0] : parts.map((p, i) => (i % 2 ? <code key={i}>{p}</code> : p));
}

export const cx = (...c: (string | false | undefined | null)[]) => c.filter(Boolean).join(' ');

export function Legend({ items }: { items: LegendItem[] }) {
  return (
    <div className="fg-legend">
      {items.map(([label, key]) => (
        <span key={label}>
          <i className={key === 'line' || key === 'line-quiet' || key === 'strong' ? 'fg-key-' + key : 'fg-key fg-key-' + key} />
          {rich(label)}
        </span>
      ))}
    </div>
  );
}

/** The frame: the article's 1px border and 12px corners, the caption in a foot bar numbered by the article (図 n / Fig. n). */
export function Figure({ caption, legend, children }: { caption: string; legend?: LegendItem[]; children: ReactNode }) {
  return (
    <figure className="fg">
      <div className="fg-body">
        {legend && legend.length > 0 && <Legend items={legend} />}
        {children}
      </div>
      <figcaption>
        <b className="fg-n" />
        <span>{rich(caption)}</span>
      </figcaption>
    </figure>
  );
}

/** A value as a figure shows it: fixed decimals when asked, a true minus, a plus when asked, then the unit. */
export function fmt(v: number, { digits, sign, unit = '' }: { digits?: number; sign?: boolean; unit?: string } = {}) {
  const abs = digits === undefined ? String(Math.abs(v)) : Math.abs(v).toFixed(digits);
  const s = v < 0 && Number(abs) !== 0 ? '−' : sign && v > 0 ? '+' : '';
  return s + abs + unit;
}

/** Round ticks over [lo, hi]: 3 to 6 of them at a step of 1, 2, 2.5 or 5 times a power of ten. */
export function niceTicks(lo: number, hi: number, fromZero: boolean): number[] {
  if (fromZero) lo = Math.min(0, lo);
  const span = hi - lo || Math.abs(hi) || 1;
  const raw = span / 4;
  const p = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => span / s <= 5) ?? 10 * p;
  const a = Math.floor(lo / step) * step;
  const b = Math.max(Math.ceil(hi / step) * step, a + step);
  const out: number[] = [];
  for (let v = a; v <= b + step / 1e6; v += step) out.push(Number(v.toFixed(10)));
  return out;
}

/** Board squares by name (a1 … h8): index in the grid read from a1 along the rank, rank 1 at the top. */
export function squareIndex(name: string): number {
  const f = name.charCodeAt(0) - 97;
  const r = Number(name.slice(1)) - 1;
  return r * 8 + f;
}
