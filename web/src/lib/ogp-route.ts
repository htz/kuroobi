import type { APIRoute } from 'astro';
import type { Lang } from '../i18n';
import { notesIn, slugOf, type Note } from './notes';
import { ogpPng } from './ogp';

/** `<article>/ogp.png` for every article in one language. */
export const ogpPaths = async (lang: Lang) =>
  (await notesIn(lang)).map((note) => ({ params: { slug: slugOf(note) }, props: { note } }));

export const ogpRoute =
  (lang: Lang): APIRoute =>
  async ({ props }) => {
    const { note } = props as { note: Note };
    const png = await ogpPng(note.data.title, note.data.tags[0], lang);
    return new Response(new Uint8Array(png), { headers: { 'Content-Type': 'image/png' } });
  };
