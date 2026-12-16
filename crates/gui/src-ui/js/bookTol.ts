import { t } from './i18n';

/** Discs below the best book move a random pick may go; 0 always plays the best. */
const BOOK_TOLS = [0, 0.5, 1, 2, 4];

/** The choices, with `now` among them: `kuroobi-mcp` may set any value. */
export function bookTolOptions(now: number): [string, string][] {
  return [...new Set([...BOOK_TOLS, now])].sort((a, b) => a - b).map((d) => [String(d), d === 0 ? t('book_tol.none') : t('book_tol.discs', { n: d })]);
}
