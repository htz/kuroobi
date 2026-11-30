import type { APIRoute } from 'astro';
import { TAGS } from '../content.config';
import { href, LANGS, type Lang } from '../i18n';
import { notesIn, slugOf } from '../lib/notes';

type Entry = { path: string; langs: Lang[]; lastmod?: string };

/** Every page, in the languages it has; a tag without articles is left out. */
async function entries(): Promise<Entry[]> {
  const fixed = Object.keys(import.meta.glob('./**/*.astro'))
    .map((f) => f.replace(/^\./, '').replace(/index\.astro$/, ''))
    .filter((p) => p.endsWith('/') && !p.startsWith('/en/'));
  const out: Entry[] = fixed.map((path) => ({ path, langs: [...LANGS] }));
  const notes = await Promise.all(LANGS.map(async (lang) => ({ lang, notes: await notesIn(lang) })));
  for (const tag of TAGS) {
    const langs = notes.filter((n) => n.notes.some((x) => x.data.tags.includes(tag))).map((n) => n.lang);
    if (langs.length) out.push({ path: `/notes/tags/${tag}/`, langs });
  }
  const slugs = new Map<string, Entry>();
  for (const { lang, notes: list } of notes) {
    for (const n of list) {
      const path = `/notes/${slugOf(n)}/`;
      const e = slugs.get(path) ?? { path, langs: [], lastmod: n.data.date.toISOString().slice(0, 10) };
      e.langs.push(lang);
      slugs.set(path, e);
    }
  }
  return [...out, ...slugs.values()];
}

export const GET: APIRoute = async ({ site }) => {
  const abs = (lang: Lang, path: string) => new URL(href(lang, path), site).href;
  const urls = (await entries()).flatMap(({ path, langs, lastmod }) =>
    langs.map((lang) => [
      '<url>',
      `<loc>${abs(lang, path)}</loc>`,
      ...(lastmod ? [`<lastmod>${lastmod}</lastmod>`] : []),
      ...langs.map((l) => `<xhtml:link rel="alternate" hreflang="${l}" href="${abs(l, path)}"/>`),
      '</url>',
    ].join('')));
  return new Response(
    '<?xml version="1.0" encoding="UTF-8"?>\n' +
      '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:xhtml="http://www.w3.org/1999/xhtml">\n' +
      urls.join('\n') + '\n</urlset>\n',
    { headers: { 'Content-Type': 'application/xml' } },
  );
};
