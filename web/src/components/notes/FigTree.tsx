// A game tree the reader steps through: only the leaves have values at first, and each step settles one position
// from the bottom up until the root's value is known. `negamax` keeps every value from the side to move, so each
// edge shows the child's value negated.
import React from 'react';
import { t, type Lang } from '../../i18n';
import { StepNav } from '../ui';
import { cx, Figure, fmt } from './figure';

/** A leaf's value, or a position's children. */
export type TreeNode = number | TreeNode[];

type Laid = { id: number; depth: number; x: number; leaf?: number; kids: number[]; parent: number };
type Settle = { id: number; val: number; seen: number[]; pick: number };

function layout(tree: TreeNode) {
  const nodes: Laid[] = [];
  let leaves = 0;
  const walk = (n: TreeNode, depth: number, parent: number): number => {
    const id = nodes.length;
    const me: Laid = { id, depth, x: 0, kids: [], parent };
    nodes.push(me);
    if (typeof n === 'number') {
      me.leaf = n;
      me.x = leaves++;
    } else {
      me.kids = n.map((c) => walk(c, depth + 1, id));
      me.x = (nodes[me.kids[0]].x + nodes[me.kids[me.kids.length - 1]].x) / 2;
    }
    return id;
  };
  walk(tree, 0, -1);
  return { nodes, leaves, depth: Math.max(...nodes.map((n) => n.depth)) + 1 };
}

/** The order positions are settled in (children first), with the value each takes and the child it takes it from. */
function settle(nodes: Laid[], nega: boolean): { steps: Settle[]; value: number[] } {
  const value: number[] = nodes.map((n) => n.leaf ?? 0);
  const steps: Settle[] = [];
  const visit = (id: number) => {
    const n = nodes[id];
    if (n.leaf !== undefined) return;
    n.kids.forEach(visit);
    const seen = n.kids.map((k) => (nega ? -value[k] : value[k]));
    const max = nega || n.depth % 2 === 0;
    const val = max ? Math.max(...seen) : Math.min(...seen);
    value[id] = val;
    steps.push({ id, val, seen, pick: n.kids[seen.indexOf(val)] });
  };
  visit(0);
  return { steps, value };
}

const ROW = 104;
const BOX = 46;

export function FigTree({ lang, caption, tree, negamax = false }: { lang: Lang; caption: string; tree: TreeNode; negamax?: boolean }) {
  const T = (key: string, vars?: Record<string, string | number>) => t(lang, 'tree.' + key, vars);
  const { nodes, leaves, depth } = React.useMemo(() => layout(tree), [tree]);
  const { steps } = React.useMemo(() => settle(nodes, negamax), [nodes, negamax]);
  const total = steps.length;
  const [at, setAt] = React.useState(0);
  const done = new Map(steps.slice(0, at).map((s) => [s.id, s]));
  const cur = at > 0 ? steps[at - 1] : undefined;
  const final = at === total;

  // The line both sides play: from the root down through each position's pick, once the root is settled.
  const best = new Set<number>();
  if (final) for (let id = 0; done.has(id); id = done.get(id)!.pick) best.add(done.get(id)!.pick), best.add(id);

  const sv = (v: number) => fmt(v, { sign: true });
  const xOf = (n: Laid) => ((n.x + 0.5) / leaves) * 100 + '%';
  const yOf = (n: Laid) => n.depth * ROW;
  const pct = (a: Laid, b: Laid) => ((a.x + b.x + 1) / 2 / leaves) * 100 + '%';

  const levels = Array.from({ length: depth }, (_, d) =>
    d === depth - 1
      ? [T('leaf'), T('eval')]
      : [T(d % 2 === 0 ? 'me' : 'opp'), T(negamax ? (d % 2 === 0 ? 'mine' : 'theirs') : d % 2 === 0 ? 'max' : 'min')],
  );

  let note: React.ReactNode;
  if (!cur) note = T(negamax ? 'startNega' : 'start');
  else {
    const who = T(nodes[cur.id].depth % 2 === 0 ? 'me' : 'opp');
    const vals = cur.seen.map(sv).join(T('sep'));
    const key = negamax ? 'pickNega' : nodes[cur.id].depth % 2 === 0 ? 'pickMax' : 'pickMin';
    const [a, b] = T(key, { who, vals }).split('{v}');
    note = <>{a}<b>{sv(cur.val)}</b>{b}</>;
  }

  const edges: React.ReactNode[] = [];
  const labels: React.ReactNode[] = [];
  for (const n of nodes) {
    if (n.parent < 0) continue;
    const p = nodes[n.parent];
    const s = done.get(p.id);
    const taken = s?.pick === n.id;
    const lit = (final && best.has(n.id) && best.has(p.id)) || (cur === s && taken);
    edges.push(<line key={n.id} x1={xOf(p)} y1={yOf(p) + BOX / 2} x2={xOf(n)} y2={yOf(n) + BOX / 2}
      className={lit ? 'fg-tree-lit' : taken ? 'fg-tree-taken' : undefined} />);
    if (negamax && s) {
      labels.push(<span key={n.id} className={cx('fg-tree-neg', cur === s && 'fg-tree-cur')}
        style={{ left: pct(p, n), top: (yOf(p) + yOf(n)) / 2 + BOX / 2 }}>{sv(s.seen[p.kids.indexOf(n.id)])}</span>);
    }
  }

  const legend = (
    <div className="fg-legend">
      <span><i className="fg-key-tree-lit" />{T(final ? 'best' : 'decided')}</span>
      <span><i className="fg-key-tree-taken" />{T('picked')}</span>
      {negamax && <span><i className="fg-key-tree-neg">{sv(-3)}</i>{T('negated')}</span>}
    </div>
  );

  return (
    <Figure caption={caption}>
      {legend}
      <ul className="fg-tree-rows">
        {levels.map(([a, b], d) => <li key={d}><span>{T('row', { n: d + 1 })}</span><b>{a}</b> · {b}</li>)}
      </ul>
      <div className="fg-tree">
        <div className="fg-tree-levels">
          {levels.map(([a, b], d) => <div key={d} style={{ top: d * ROW }}><b>{a}</b>{b}</div>)}
        </div>
        <div className="fg-tree-area" style={{ height: (depth - 1) * ROW + BOX }}>
          <svg aria-hidden="true">{edges}</svg>
          {labels}
          {nodes.map((n) => {
            const s = done.get(n.id);
            const v = n.leaf ?? s?.val;
            const lit = final ? best.has(n.id) : cur?.id === n.id;
            return (
              <div key={n.id} className={cx('fg-node fg-tree-node', n.leaf !== undefined && 'fg-tree-leaf', v === undefined && 'fg-tree-open', lit && 'fg-main')}
                style={{ left: xOf(n), top: yOf(n) }}>
                {v === undefined ? <span className="fg-tree-q">?</span> : <span className="fg-val">{sv(v)}</span>}
              </div>
            );
          })}
        </div>
      </div>
      <p className="fg-tree-note" aria-live="polite">{note}</p>
      <div className="fg-tree-nav"><StepNav lang={lang} at={at} total={total} onJump={(n) => setAt(Math.max(0, Math.min(total, n)))} /></div>
    </Figure>
  );
}
