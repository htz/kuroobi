// Kind E: one board with text on its squares, highlighted and dimmed squares, and facts beside it; kind F: a grid of
// small 8×8 masks. Both draw in the board's and the stones' tokens; the play screen's Board (an SVG of stones and eval
// marks) has no text of a figure's own on a square, so they are their own grids.
import { cx, Figure, rich, squareIndex, type LegendItem } from './figure';

const FILES = 'abcdefgh'.split('');

export function FigBoard({ caption, black = [], white = [], text, hi = [], dim, kv, coords = true, legend }: {
  caption: string;
  /** Squares holding a stone (a1 … h8); a stone hides its square's text. */
  black?: string[];
  white?: string[];
  /** Per square: 64 strings read from a1 along the rank (a1, b1 … h1, a2 …), or by square name. */
  text?: string[] | Record<string, string>;
  /** Squares outlined in `accent`. */
  hi?: string[];
  /** Squares dimmed (their text hidden), or `rest` for every square not in `hi`. */
  dim?: string[] | 'rest';
  /** Facts beside the board: a `sub` name and a mono value per row. */
  kv?: [string, string][];
  coords?: boolean;
  legend?: LegendItem[];
}) {
  const at = (names: string[]) => new Set(names.map(squareIndex));
  const b = at(black), w = at(white), h = at(hi);
  const d = dim === 'rest' ? new Set([...Array(64).keys()].filter((i) => !h.has(i))) : at(dim ?? []);
  const label = (i: number) => (Array.isArray(text) ? text[i] : text?.[FILES[i % 8] + (Math.floor(i / 8) + 1)]) ?? '';
  const squares = [...Array(64).keys()].map((i) => (
    <div key={i} className={cx('fg-sq', h.has(i) && 'fg-hi', d.has(i) && 'fg-dim')}>
      {b.has(i) ? <i className="fg-stone fg-b" /> : w.has(i) ? <i className="fg-stone fg-w" /> : rich(label(i))}
    </div>
  ));
  return (
    <Figure caption={caption} legend={legend}>
      <div className="fg-boardfig">
        <div className={cx('fg-board-wrap', !coords && 'fg-nocoords')}>
          {coords && <div className="fg-files" aria-hidden="true">{FILES.map((f) => <span key={f}>{f}</span>)}</div>}
          {coords && <div className="fg-ranks" aria-hidden="true">{FILES.map((_, r) => <span key={r}>{r + 1}</span>)}</div>}
          <div className="fg-board">{squares}</div>
        </div>
        {kv && (
          <dl className="fg-kv">
            {kv.map(([k, v]) => [<dt key={k + 't'}>{rich(k)}</dt>, <dd key={k}>{v}</dd>])}
          </dl>
        )}
      </div>
    </Figure>
  );
}

/** Masks: per mask its name, 64 cells read from a1 along the rank ('2' the shape as drawn, '1' its other orientations,
 *  anything else empty), and its size under it. */
export function FigMasks({ caption, masks, keys, legend }: {
  caption: string;
  masks: [name: string, size: string, cells: string][];
  /** The legend's names for '2' and '1'. */
  keys?: [string, string];
  legend?: LegendItem[];
}) {
  return (
    <Figure caption={caption} legend={legend ?? (keys ? ([[keys[0], 'main'], [keys[1], 'm1']] satisfies LegendItem[]) : undefined)}>
      <div className="fg-masks">
        {masks.map(([name, size, cells]) => (
          <div key={name}>
            <div className="fg-mask-name">{rich(name)}</div>
            <div className="fg-mask" aria-hidden="true">
              {[...cells.padEnd(64, '.').slice(0, 64)].map((c, i) => <i key={i} className={c === '2' ? 'fg-m2' : c === '1' ? 'fg-m1' : undefined} />)}
            </div>
            <div className="fg-mask-size">{rich(size)}</div>
          </div>
        ))}
      </div>
    </Figure>
  );
}
