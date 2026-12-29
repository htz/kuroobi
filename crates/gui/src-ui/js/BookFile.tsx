import { useEffect, useState } from 'react';
import { api, emitApp, onApp, type BookRelease, type BookStatus } from './api';
import { t, tErr } from './i18n';
import { markApplied } from './applied';
import { fmtSize, SettingRow, type FileInfo } from './Dialogs';
import { Button, TextField } from './components/primitives';

export function useBookFile(): BookStatus | null {
  const [status, setStatus] = useState<BookStatus | null>(null);
  useEffect(() => {
    let alive = true;
    const load = () => { void api.bookStatus().then((v) => { if (alive) setStatus(v); }).catch(() => {}); };
    load();
    const offs = ['book-changed', 'resources-changed'].map((name) => onApp(name, load));
    return () => { alive = false; offs.forEach((off) => void off.then((f) => f())); };
  }, []);
  return status;
}

/** Whether to point at Settings > Engine. */
export const bookDot = (b: BookStatus | null) => !!b?.offer && !!b.used;

const name = (r: BookRelease) => t('settings.book.release', { version: r.version });

async function chooseFile() {
  const path = await api.pickResource('book');
  if (!path) return;
  await api.setResource('book', path);
  emitApp('resources-changed');
  markApplied();
}

/** The book in use, and its update or download; `info` is the file as the engine finds it. */
export function BookRow({ book: b, info }: { book: BookStatus | null; info?: FileInfo }) {
  const used = b?.used;
  const offer = b?.offer;
  const missing = !used && !!info?.p && !info.ok;
  const facts = b?.downloading
    ? [offer && name(offer), offer && fmtSize(offer.bytes)]
    : used
      ? [fmtSize(used.bytes), used.created, b?.newest && t('settings.book.newest')]
      : info?.ok ? [t('settings.file.loaded'), fmtSize(info.size)] : [];
  return (
    <SettingRow label={t('settings.book.title')}
                help={facts.some(Boolean) ? <span style={{ fontVariantNumeric: 'tabular-nums' }}>{facts.filter(Boolean).join(' · ')}</span> : undefined}
                error={b?.error ? tErr(b.error) : missing && t('settings.file.book_missing')}>
      <span style={{ display: 'flex', gap: 'var(--sp-2)', width: '100%', maxWidth: 'var(--w-control)' }}>
        <span style={{ flex: 1, minWidth: 0, display: 'flex' }}>
          <TextField mono={!used} value={used ? name(used) : info?.p ?? ''} placeholder={t('settings.file.unset')} invalid={missing} />
        </span>
        {b?.downloading
          ? <Button disabled>{t('settings.book.downloading')}</Button>
          : <>
              <Button onClick={() => void chooseFile()}>{t('settings.file.choose')}</Button>
              {b && (!used && b.downloaded
                ? <Button onClick={() => void api.bookReset().then(markApplied)}>{t('settings.book.reset')}</Button>
                : used && !offer
                ? <Button disabled={b.checking} onClick={() => void api.bookCheck()}>
                    {b.checking ? t('settings.book.checking') : t('settings.book.check')}
                  </Button>
                : <Button variant={used ? 'primary' : 'secondary'} disabled={b.checking}
                          onClick={() => void api.bookDownload()}>
                    {b.checking ? t('settings.book.checking')
                      : b.error ? t('settings.book.again')
                        : used && offer ? t('settings.book.update', { version: offer.version })
                          : t('settings.book.download')}
                  </Button>)}
            </>}
      </span>
    </SettingRow>
  );
}
