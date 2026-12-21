import { useEffect, useState } from 'react';
import { api, type WeightsStatus } from './api';
import { t, tErr, useLang } from './i18n';
import { Modal, Overlay } from './components/layout';
import { Button } from './components/primitives';
import { SettingGroup, SettingRow } from './Dialogs';

const numbers = { fontVariantNumeric: 'tabular-nums', lineHeight: 'var(--h-ctrl)' } as const;

function platform(os: string, arch: string): string {
  const name = (key: string, fallback: string) => {
    const s = t(key);
    return s === key ? fallback : s;
  };
  return t('settings.about.platform', {
    os: name(`settings.about.os.${os}`, os),
    arch: name(`settings.about.arch.${os === 'macos' ? `mac_${arch}` : arch}`, arch),
  });
}

function Link({ page, children }: { page: 'site' | 'source'; children: string }) {
  const [error, setError] = useState('');
  return (
    <span style={{ display: 'flex', alignItems: 'center', gap: 'var(--sp-3)', lineHeight: 'var(--h-ctrl)' }}>
      <a href="#" onClick={(e) => { e.preventDefault(); api.openPage(page).then(() => setError(''), (err) => setError(tErr(String(err)))); }}>
        {children}
      </a>
      {error && <span style={{ fontSize: 'var(--fs-6)', color: 'var(--bad)' }}>{error}</span>}
    </span>
  );
}

/** KUROOBI's licence and every component's, one text as `tools/licenses.mjs` wrote it. */
function Licenses({ onClose }: { onClose: () => void }) {
  const [text, setText] = useState('');
  useEffect(() => { void api.licenses().then(setText).catch(() => {}); }, []);
  return (
    <Overlay onClose={onClose}>
      <Modal title={t('settings.about.licenses')} width="var(--w-modal-wide)" onClose={onClose}>
        <div className="k-scroll k-sel" style={{
          height: 'min(440px, 60vh)', padding: 'var(--sp-3) var(--sp-4)',
          border: '1px solid var(--border)', borderRadius: 'var(--r-3)', background: 'var(--card)',
          font: 'var(--fs-6)/1.6 var(--ff-mono)', whiteSpace: 'pre-wrap', overflowWrap: 'anywhere',
        }}>{text}</div>
      </Modal>
    </Overlay>
  );
}

/** Settings > About: the version, the links and the licences. */
export function AboutSettings({ weights }: { weights: WeightsStatus | null }) {
  useLang();
  const [about, setAbout] = useState<{ version: string; os: string; arch: string } | null>(null);
  const [licenses, setLicenses] = useState(false);
  useEffect(() => { void api.about().then(setAbout).catch(() => {}); }, []);
  const used = weights?.used;
  return (
    <>
      <SettingGroup title="KUROOBI">
        <SettingRow label={t('settings.about.version')}><span style={numbers}>{about?.version ?? ''}</span></SettingRow>
        <SettingRow label={t('settings.about.build')}>
          <span style={{ lineHeight: 'var(--h-ctrl)' }}>{about ? platform(about.os, about.arch) : ''}</span>
        </SettingRow>
        {used && <SettingRow label={t('settings.weights.title')}>
          <span style={numbers}>{t('settings.weights.release', { version: used.version })}</span>
        </SettingRow>}
      </SettingGroup>
      <SettingGroup title={t('settings.about.links')}>
        <SettingRow label={t('settings.about.site')}><Link page="site">{t('settings.about.site_url')}</Link></SettingRow>
        <SettingRow label={t('settings.about.source')}><Link page="source">{t('settings.about.source_url')}</Link></SettingRow>
      </SettingGroup>
      <SettingGroup title={t('settings.about.licenses')}>
        <SettingRow label="KUROOBI"><span style={{ lineHeight: 'var(--h-ctrl)' }}>{t('settings.about.kuroobi_license')}</span></SettingRow>
        <SettingRow label={t('settings.about.open_source')}>
          <Button onClick={() => setLicenses(true)}>{t('settings.about.licenses')}</Button>
        </SettingRow>
      </SettingGroup>
      {licenses && <Licenses onClose={() => setLicenses(false)} />}
    </>
  );
}
