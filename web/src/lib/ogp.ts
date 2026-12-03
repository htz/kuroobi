import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Resvg } from '@resvg/resvg-js';
import type { Lang } from '../i18n';

/**
 * An article's share image, as the canvas draws it (design/web/project/OgpNote.dc.html): the drawing for the
 * article's first tag at the top, the title in the middle and the logo at the foot, over the site's board laid
 * flat and faint. All three sit in the middle 630px, so a square crop keeps them.
 */

const W = 1200;
const H = 630;
// The dark theme's tokens, as the canvas sets them on the image
const C = {
  bg: '#16191d',
  text: '#e8ebee',
  accent: '#4d9fff',
  board: '#77914e',
  line: '#3d5226',
  grain: '#33421d',
  black: '#111213',
  blackEdge: '#2c2e30',
  white: '#f1f1f1',
  whiteEdge: '#c9cdd1',
  shadow: 'rgba(0,0,0,.25)',
};

/** The board: 8 columns of 150px across the whole width, d4's corner at (450, 165), the four stones centred. */
function board(): string {
  const CELL = 150;
  const top = (r: number) => 165 + (r - 3) * CELL;
  const grain: string[] = [];
  for (let c = 0; c < 8; c++) {
    for (let r = 0; r < 8; r++) {
      const x = c * CELL;
      const y = top(r);
      if (y + CELL < 0 || y > H) continue;
      // The board's tatami: 7 lines a cell, turned a quarter between neighbours
      for (let i = 1; i < 8; i++) {
        const d = (i * CELL) / 8;
        grain.push((c + r) % 2 === 0 ? `M${x} ${y + d}H${x + CELL}` : `M${x + d} ${y}V${y + CELL}`);
      }
    }
  }
  const grid: string[] = [];
  for (let i = 0; i <= 8; i++) grid.push(`M${i * CELL} 0V${H}`);
  for (let r = 0; r <= 8; r++) if (top(r) >= 0 && top(r) <= H) grid.push(`M0 ${top(r)}H${W}`);
  const stones = [
    [3, 3, false],
    [4, 3, true],
    [3, 4, true],
    [4, 4, false],
  ] as const;
  const stone = ([c, r, black]: readonly [number, number, boolean]) => {
    const x = c * CELL + CELL / 2;
    const y = top(r) + CELL / 2;
    return (
      `<circle cx="${x}" cy="${y + 3}" r="60" fill="${C.shadow}"/>` +
      `<circle cx="${x}" cy="${y}" r="60" fill="${black ? C.black : C.white}" stroke="${black ? C.blackEdge : C.whiteEdge}" stroke-width="3"/>`
    );
  };
  return (
    `<g opacity="0.16"><rect width="${W}" height="${H}" fill="${C.board}"/>` +
    `<path d="${grain.join('')}" stroke="${C.grain}" stroke-opacity="0.07" stroke-width="3.6"/>` +
    `<path d="${grid.join('')}" stroke="${C.line}" stroke-width="3"/></g>` +
    `<g opacity="0.09">${stones.map(stone).join('')}</g>`
  );
}

/** One line drawing per tag, in a 240×200 box. */
function motif(tag: string): string {
  const dot = (x: number, y: number, r: number) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${C.bg}"/>`;
  switch (tag) {
    case 'search': {
      let s = '';
      for (const x of [40, 120, 200]) {
        s += `<path d="M120 20L${x} 95M${x} 95L${x - 22} 175M${x} 95L${x + 22} 175"/>`;
      }
      for (const x of [40, 120, 200]) s += dot(x, 95, 9) + dot(x - 22, 175, 9) + dot(x + 22, 175, 9);
      return s + dot(120, 20, 9);
    }
    case 'eval': {
      const pts = [[10, 150], [45, 120], [80, 135], [115, 80], [150, 95], [185, 45], [230, 60]];
      return '<path d="M10 185H230M10 15V185"/>' + `<path d="M${pts.map((p) => p.join(' ')).join('L')}"/>` + pts.map(([x, y]) => dot(x, y, 6)).join('');
    }
    case 'board': {
      const on = new Set(['1,1', '2,2', '3,3', '4,4', '5,5', '2,5', '5,2', '3,4', '4,3']);
      let s = '';
      for (let c = 0; c < 8; c++) {
        for (let r = 0; r < 8; r++) {
          s += `<rect x="${26 + c * 24}" y="${6 + r * 24}" width="16" height="16" rx="3" stroke-width="3" fill="${on.has(`${c},${r}`) ? 'currentColor' : 'none'}"/>`;
        }
      }
      return s;
    }
    case 'book':
      return (
        '<path d="M120 40C90 22 50 22 20 32V180C50 170 90 170 120 188C150 170 190 170 220 180V32C190 22 150 22 120 40Z"/><path d="M120 40V188"/>' +
        '<path d="M40 70C62 64 84 64 104 72M40 105C62 99 84 99 104 107M136 72C156 64 178 64 200 70M136 107C156 99 178 99 200 105"/>'
      );
    default:
      return (
        '<rect x="15" y="25" width="210" height="160" rx="10"/><path d="M15 60H225"/>' +
        '<circle cx="38" cy="43" r="5" fill="currentColor"/><circle cx="56" cy="43" r="5" fill="currentColor"/>' +
        '<path d="M80 150L105 95L130 130L150 110L170 150"/>'
      );
  }
}

const LOGO =
  '<path d="M16 14 V50"/><path d="M44 14 L20 32 L44 50"/><path d="M65 14 V36 A14 14 0 0 0 93 36 V14"/>' +
  '<path d="M114 50 V14 H127 A11 11 0 0 1 127 36 H114"/><path d="M127 36 L138 50"/><circle cx="177" cy="32" r="18"/>' +
  '<circle cx="234" cy="32" r="18" fill="currentColor"/><path d="M273 32 H288 A9 9 0 0 1 288 50 H273 V14 H288 A9 9 0 0 1 288 32 H273"/><path d="M318 14 V50"/>';

/** Width of one character in em for Noto Sans JP 700. Estimated, so the column keeps 16px of slack. */
function em(c: string): number {
  const k = c.codePointAt(0) ?? 0;
  if (k >= 0x2e80) return 1;
  if (c === ' ') return 0.25;
  if ('iljI|'.includes(c)) return 0.28;
  if ('ftr'.includes(c)) return 0.4;
  if ('mwMW'.includes(c)) return 0.86;
  if ('()[]'.includes(c)) return 0.34;
  if ('.,:;'.includes(c)) return 0.27;
  if (c === '-') return 0.36;
  if (/[A-Z]/.test(c)) return 0.68;
  if (/[0-9]/.test(c)) return 0.58;
  if (/[a-z]/.test(c)) return 0.56;
  return 0.6;
}
const width = (s: string) => [...s.trim()].reduce((a, c) => a + em(c), 0);

const HIRA = /^[ぁ-ゟー]+$/;
const KATA_END = /[゠-ヿ]$/;
const KATA_START = /^[゠-ヿ]/;

/** The places a title may break: between phrases in Japanese, at spaces in English. A space stays with the phrase before it. */
function phrases(title: string, lang: Lang): string[] {
  if (lang === 'en') return title.replace(/ +/g, ' ​').split('​').filter(Boolean);
  const out: string[] = [];
  let open = '';
  for (const { segment: s } of new Intl.Segmenter('ja', { granularity: 'word' }).segment(title)) {
    const prev = out[out.length - 1];
    if (/^[\s]*[(（「]$/.test(s)) {
      open += s;
      continue;
    }
    const glue =
      prev !== undefined &&
      !open &&
      ((HIRA.test(s) && s.length <= 2) || /^[\s・)）」]+$/.test(s) || /^[)）」]/.test(s) || (KATA_END.test(prev) && KATA_START.test(s)) || /^[ぁ-ゟ]/.test(s) && /[一-鿿]$/.test(prev) && s.length <= 2);
    if (glue) out[out.length - 1] += s;
    else {
      // An opening bracket goes with what follows it; the space before it stays on the line before.
      if (open && out.length) {
        const sp = open.match(/^\s+/)?.[0] ?? '';
        out[out.length - 1] += sp;
        open = open.slice(sp.length);
      }
      out.push(open + s);
      open = '';
    }
  }
  return out;
}

const STEPS = [
  { px: 80, lines: 2 },
  { px: 68, lines: 2 },
  { px: 56, lines: 3 },
  { px: 48, lines: 3 },
];
const COLUMN = 560;

/** The largest step at which the title fits the column; within it the fewest lines, then the most even split. */
export function layoutTitle(title: string, lang: Lang): { px: number; lines: string[] } {
  const segs = phrases(title, lang);
  for (const s of STEPS) {
    let best: { lines: string[]; widest: number } | null = null;
    const limit = COLUMN / s.px;
    const go = (i: number, acc: string[]) => {
      if (i === segs.length) {
        const widest = Math.max(...acc.map(width));
        if (!best || acc.length < best.lines.length || (acc.length === best.lines.length && widest < best.widest)) best = { lines: acc.slice(), widest };
        return;
      }
      if (acc.length === s.lines) return;
      let line = '';
      for (let j = i; j < segs.length; j++) {
        line += segs[j];
        if (width(line) > limit) break;
        acc.push(line);
        go(j + 1, acc);
        acc.pop();
      }
    };
    go(0, []);
    if (best) return { px: s.px, lines: (best as { lines: string[] }).lines.map((l) => l.trim()) };
  }
  throw new Error(`share image: the title does not fit in ${STEPS.at(-1)!.lines} lines at ${STEPS.at(-1)!.px}px: ${title}`);
}

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

export function ogpSvg(title: string, tag: string, lang: Lang): string {
  const { px, lines } = layoutTitle(title, lang);
  const lh = px * (lang === 'en' ? 1.12 : 1.25);
  // The title's box is x 312-888, y 226-486; its lines are centred in it.
  const y0 = 226 + (260 - lh * lines.length) / 2;
  const text = lines
    .map((l, i) => `<text x="600" y="${(y0 + lh * i + lh / 2).toFixed(1)}" dominant-baseline="central">${esc(l)}</text>`)
    .join('');
  return (
    `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">` +
    `<rect width="${W}" height="${H}" fill="${C.bg}"/>` +
    board() +
    `<svg x="510" y="52" width="180" height="150" viewBox="0 0 240 200" color="${C.accent}"><g fill="none" stroke="currentColor" stroke-width="8" stroke-linecap="round" stroke-linejoin="round">${motif(tag)}</g></svg>` +
    `<g font-family="Noto Sans JP" font-weight="700" font-size="${px}" fill="${C.text}" text-anchor="middle"${lang === 'en' ? ` letter-spacing="${(-0.01 * px).toFixed(2)}"` : ''}>${text}</g>` +
    `<svg x="492" y="548" width="216" height="31.25" viewBox="11.5 9.5 311 45" color="${C.text}"><g fill="none" stroke="currentColor" stroke-width="8" stroke-linecap="round" stroke-linejoin="round">${LOGO}</g></svg>` +
    `</svg>`
  );
}

const fonts = new Map<string, Promise<string>>();
let fontDir = '';

/** A file of Noto Sans JP 700 holding just the given characters, from Google Fonts (which answers a plain client with TrueType). */
function font(chars: string): Promise<string> {
  const key = [...new Set(chars)].sort().join('');
  let f = fonts.get(key);
  if (!f) {
    const name = `${fonts.size}.ttf`;
    f = (async () => {
      const css = await (await get(`https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@700&text=${encodeURIComponent(key)}`)).text();
      const url = css.match(/src: url\((.+?)\) format\('(?:truetype|opentype)'\)/)?.[1];
      if (!url) throw new Error('share image: Google Fonts sent no TrueType font');
      if (!fontDir) {
        const dir = mkdtempSync(join(tmpdir(), 'kuroobi-ogp-'));
        fontDir = dir;
        process.once('exit', () => rmSync(dir, { recursive: true, force: true }));
      }
      const file = join(fontDir, name);
      writeFileSync(file, Buffer.from(await (await get(url)).arrayBuffer()));
      return file;
    })();
    fonts.set(key, f);
  }
  return f;
}

async function get(url: string): Promise<Response> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`share image: ${url} answered ${res.status}`);
  return res;
}

export async function ogpPng(title: string, tag: string, lang: Lang): Promise<Buffer> {
  const svg = ogpSvg(title, tag, lang);
  const r = new Resvg(svg, { font: { fontFiles: [await font(title)], loadSystemFonts: false, defaultFontFamily: 'Noto Sans JP' } });
  return r.render().asPng();
}
