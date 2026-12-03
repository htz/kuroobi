// Kind C: horizontal bars (one value per row, two per row, or diverging from 0 with a noise band), and kind D's
// ranges on a number line, which share their rows: label | track | value, the label over its track on a phone.
import { Fragment } from 'react';
import { cx, Figure, fmt, rich, type LegendItem } from './figure';

export type BarRow = [label: string, ...values: number[]] | { label: string; values: number | number[]; text?: string | string[] };

const pct = (v: number) => v + '%';

export function FigBars({
  caption, rows, series, unit, digits, band, bandLabel, min, max, legend,
}: {
  caption: string;
  rows: BarRow[];
  /** Two values per row: the series' names, the first drawn quiet (the baseline), the second in `accent`. */
  series?: [string, string];
  unit?: string;
  digits?: number;
  /** Diverging from 0: values within ±band are drawn quiet, the band shaded behind every row. */
  band?: number;
  bandLabel?: string;
  min?: number;
  max?: number;
  legend?: LegendItem[];
}) {
  const data = rows.map((r) => {
    const label = Array.isArray(r) ? r[0] : r.label;
    const values = Array.isArray(r) ? (r.slice(1) as number[]) : [r.values].flat();
    const text = Array.isArray(r) || r.text === undefined ? [] : [r.text].flat();
    return { label, values, text };
  });
  const all = data.flatMap((d) => d.values);
  const diverging = band !== undefined || all.some((v) => v < 0);
  // Bars start at 0; a diverging chart reaches a tenth past its lowest end so the zero line never touches the label.
  let lo = min ?? Math.min(0, ...all, -(band ?? 0));
  const hi = max ?? Math.max(0, ...all, band ?? 0);
  if (min === undefined && lo < 0) lo -= (hi - lo) * 0.1;
  const at = (v: number) => ((v - lo) / (hi - lo || 1)) * 100;
  const paired = series !== undefined;
  return (
    <Figure caption={caption} legend={legend ?? (paired ? ([[series[0], 'quiet'], [series[1], 'main']] satisfies LegendItem[]) : undefined)}>
      <div className="fg-bars">
        {band !== undefined && bandLabel && (
          <>
            <i className="fg-sp fg-sp-lead" />
            <div className="fg-band-label"><span style={{ left: pct(at(-band)) }}>{rich(bandLabel)}</span></div>
            <i className="fg-sp" />
          </>
        )}
        {data.map((d, i) => (
          <Fragment key={i}>
            <div className="fg-bar-label">{rich(d.label)}</div>
            <div className={cx('fg-bar-track', paired && 'fg-two')}>
              {band !== undefined && <i className="fg-band" style={{ left: pct(at(-band)), width: pct(at(band) - at(-band)) }} />}
              {diverging && <i className="fg-zero" style={{ left: pct(at(0)) }} />}
              {d.values.map((v, j) => {
                const quiet = paired ? j === 0 : band !== undefined && Math.abs(v) <= band;
                return <i key={j} className={cx('fg-bar', quiet && 'fg-quiet')} style={{ left: pct(Math.min(at(0), at(v))), width: pct(Math.abs(at(v) - at(0))) }} />;
              })}
            </div>
            <div className={cx('fg-bar-val', paired && 'fg-two')}>
              {d.values.map((v, j) => {
                const quiet = paired ? j === 0 : band !== undefined && Math.abs(v) <= band;
                return <span key={j} className={cx(quiet && 'fg-quiet')}>{d.text[j] ?? fmt(v, { digits, unit, sign: diverging })}</span>;
              })}
            </div>
          </Fragment>
        ))}
      </div>
    </Figure>
  );
}

export interface RangeRow {
  label: string;
  from: number;
  to: number;
  /** A point inside the range (the exact value), drawn as a ring. */
  at?: number;
  /** Drawn in `sub`: the other of two methods, say. */
  quiet?: boolean;
  text?: string;
}

/** Ranges on one number line, a row each, with the line's ticks under them. */
export function FigRange({ caption, rows, min, max, ticks, unit, legend }: {
  caption: string; rows: RangeRow[]; min: number; max: number; ticks?: number[]; unit?: string; legend?: LegendItem[];
}) {
  const at = (v: number) => ((v - min) / (max - min)) * 100;
  const tk = ticks ?? [min, (min + max) / 2, max];
  return (
    <Figure caption={caption} legend={legend}>
      <div className="fg-bars fg-ranges">
        {rows.map((r, i) => (
          <Fragment key={i}>
            <div className="fg-bar-label">{rich(r.label)}</div>
            <div className="fg-bar-track">
              {min < 0 && max > 0 && <i className="fg-zero" style={{ left: pct(at(0)) }} />}
              <i className={cx('fg-range', r.quiet && 'fg-quiet')} style={{ left: pct(at(r.from)), width: pct(at(r.to) - at(r.from)) }} />
              {r.at !== undefined && <i className={cx('fg-range-at', r.quiet && 'fg-quiet')} style={{ left: pct(at(r.at)) }} />}
            </div>
            <div className={cx('fg-bar-val', r.quiet && 'fg-quiet')}>{r.text ?? `[${fmt(r.from)}, ${fmt(r.to)}]${unit ?? ''}`}</div>
          </Fragment>
        ))}
        <i className="fg-sp fg-sp-lead" />
        <div className="fg-range-ticks">
          {tk.map((t) => (
            <span key={t} className={cx(t === min && 'fg-first', t === max && 'fg-last')} style={{ left: pct(at(t)) }}>{fmt(t)}</span>
          ))}
        </div>
        <i className="fg-sp" />
      </div>
    </Figure>
  );
}
