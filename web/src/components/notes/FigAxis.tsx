// Kind D: charts over an ordered x axis — columns, and lines (two series, or curves over a numeric x). The plot
// stretches with its box; every text (ticks, values, labels) is HTML in screen pixels, so it stays at 13px.
import { Fragment, type CSSProperties, type ReactNode } from 'react';
import { cx, Figure, fmt, niceTicks, rich, type LegendItem } from './figure';

const pct = (v: number) => v + '%';

/** The y axis, its gridlines and the x axis's title around a plot. */
function Axis({ ticks, lo, hi, yLabel, xLabel, x, height, gap, children }: {
  ticks: number[]; lo: number; hi: number; yLabel?: string; xLabel?: string; x: ReactNode; height: number; gap?: number; children: ReactNode;
}) {
  const y = (v: number) => pct(((v - lo) / (hi - lo)) * 100);
  const labels = ticks.map((t) => fmt(t));
  // Mono digits are 0.6em wide: the axis is as wide as its longest tick.
  const w = Math.max(...labels.map((l) => l.length)) * 8 + 4;
  return (
    <div className="fg-axis" style={{ '--h': height + 'px', '--gap': (gap ?? 6) + 'px' } as CSSProperties}>
      {yLabel && <div className="fg-y-title">{rich(yLabel)}</div>}
      <div className="fg-y" style={{ width: w }}>
        {ticks.map((t, i) => <span key={t} style={{ bottom: y(t) }}>{labels[i]}</span>)}
      </div>
      <div className="fg-plot">
        {ticks.map((t) => <i key={t} className="fg-grid" style={{ bottom: y(t) }} />)}
        {children}
      </div>
      {x}
      {xLabel && <div className="fg-x-title">{rich(xLabel)}</div>}
    </div>
  );
}

export function FigColumns({ caption, x, values, ticks, yLabel, xLabel, labels, digits, unit, height = 200, legend }: {
  caption: string;
  x: (string | number)[];
  values: number[];
  ticks?: number[];
  yLabel?: string;
  xLabel?: string;
  /** Values over the columns: all, the highest only, or none. All by default up to 8 columns, the highest beyond. */
  labels?: 'all' | 'peak' | 'none';
  digits?: number;
  unit?: string;
  height?: number;
  legend?: LegendItem[];
}) {
  const tk = ticks ?? niceTicks(0, Math.max(...values), true);
  const lo = Math.min(0, tk[0]), hi = tk[tk.length - 1];
  const n = values.length;
  const peak = Math.max(...values);
  const show = labels ?? (n > 8 ? 'peak' : 'all');
  // On a phone a column under ~36px cannot hold its value: past 7 columns only the highest keeps it there.
  const crowded = n > 7;
  const h = (v: number) => pct(((v - lo) / (hi - lo)) * 100);
  const gap = n > 10 ? 4 : 6;
  return (
    <Figure caption={caption} legend={legend}>
      <Axis ticks={tk} lo={lo} hi={hi} yLabel={yLabel} xLabel={xLabel} height={height} gap={gap}
        x={<div className={cx('fg-x', n > 10 && 'fg-thin')}>{x.map((l, i) => <span key={i}>{l}</span>)}</div>}>
        <div className="fg-cols">
          {values.map((v, i) => {
            const label = show === 'all' || (show === 'peak' && v === peak);
            return (
              <div key={i}>
                <b style={{ height: h(Math.max(v, lo)) }} />
                {label && <em className={cx(crowded && v !== peak && 'fg-wide')} style={{ bottom: h(v) }}>{fmt(v, { digits, unit })}</em>}
              </div>
            );
          })}
        </div>
      </Axis>
    </Figure>
  );
}

export interface LineSeries {
  name: string;
  /** One value per category of `x`. */
  values?: number[];
  /** Or points over a numeric x: [x, y]. */
  points?: [number, number][];
}

/** One or two series: the first solid in `accent` with filled dots and its values above, the second dashed in `sub` with
 *  rings and its values below. Lines need not start at 0. */
export function FigLines({ caption, x, series, ticks, xTicks, yLabel, xLabel, labels, dots, digits, shade, height = 220, legend }: {
  caption: string;
  /** Categories, spaced evenly; leave out for numeric x (`points` and `xTicks`). */
  x?: (string | number)[];
  series: LineSeries[];
  ticks?: number[];
  xTicks?: number[];
  yLabel?: string;
  xLabel?: string;
  /** Values beside the points: on by default up to 8 points a series. */
  labels?: boolean;
  /** Dots on the points: on by default up to 12 points a series. */
  dots?: boolean;
  digits?: number;
  /** A shaded span of x (numeric x), with its label at the top. */
  shade?: { from: number; to: number; label?: string };
  height?: number;
  legend?: LegendItem[];
}) {
  const pts = series.map((s) => s.points ?? (s.values ?? []).map((v, i) => [i, v] as [number, number]));
  const ys = pts.flat().map((p) => p[1]);
  const tk = ticks ?? niceTicks(Math.min(...ys), Math.max(...ys), false);
  const lo = tk[0], hi = tk[tk.length - 1];
  const numeric = !x;
  const xs = pts.flat().map((p) => p[0]);
  const xt = xTicks ?? (numeric ? niceTicks(Math.min(...xs), Math.max(...xs), false) : []);
  const x0 = numeric ? xt[0] : 0, x1 = numeric ? xt[xt.length - 1] : x!.length;
  // Categories sit in the middle of equal bands; numbers at their place between the first and last tick.
  const px = (v: number) => (numeric ? ((v - x0) / (x1 - x0)) * 100 : ((v + 0.5) / x1) * 100);
  const py = (v: number) => 100 - ((v - lo) / (hi - lo)) * 100;
  const most = Math.max(...pts.map((p) => p.length));
  const showLabels = labels ?? most <= 8;
  const showDots = dots ?? most <= 12;
  const xAxis = numeric ? (
    <div className="fg-x fg-x-abs">
      {xt.map((t, i) => <span key={t} className={cx(i === 0 && 'fg-first', i === xt.length - 1 && 'fg-last')} style={{ left: pct(px(t)) }}>{fmt(t)}</span>)}
    </div>
  ) : (
    <div className="fg-x">{x!.map((l, i) => <span key={i}>{l}</span>)}</div>
  );
  return (
    <Figure caption={caption} legend={legend ?? series.map((s, i): LegendItem => [s.name, i ? 'line-quiet' : 'line'])}>
      <Axis ticks={tk} lo={lo} hi={hi} yLabel={yLabel} xLabel={xLabel} height={height} x={xAxis}>
        {shade && (
          <div className="fg-shade" style={{ left: pct(px(shade.from)), width: pct(px(shade.to) - px(shade.from)) }}>
            {shade.label && <span>{rich(shade.label)}</span>}
          </div>
        )}
        <svg className="fg-line" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          {pts.map((p, i) => (
            <polyline key={i} className={cx(i > 0 && 'fg-quiet')} points={p.map(([a, b]) => px(a) + ',' + py(b)).join(' ')} vectorEffect="non-scaling-stroke" />
          )).reverse()}
        </svg>
        {pts.map((p, i) =>
          p.map(([a, b], j) => (
            <Fragment key={i + '-' + j}>
              {showDots && <i className={cx('fg-dot', i > 0 && 'fg-quiet')} style={{ left: pct(px(a)), top: pct(py(b)) }} />}
              {showLabels && (
                <span className={cx('fg-pt', i > 0 && 'fg-pt-down')} style={{ left: pct(px(a)), top: pct(py(b)) }}>{fmt(b, { digits })}</span>
              )}
            </Fragment>
          )),
        )}
      </Axis>
    </Figure>
  );
}
