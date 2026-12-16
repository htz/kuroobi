export const isWindows = navigator.userAgent.includes('Windows');

/** Windows keeps its own title bar above the page: its text and colours are set from here. */
export function setTitleBar(title: string): void {
  void window.__TAURI__?.core.invoke('plugin:window|set_title', { label: 'main', value: title });
}

export function setTitleBarTheme(theme: 'dark' | 'light' | 'os'): void {
  void window.__TAURI__?.core.invoke('plugin:window|set_theme', { label: 'main', value: theme === 'os' ? null : theme });
}

/** A shortcut written the Mac way, as this machine's keyboard names it: `⇧⌘Z` is `Ctrl+Shift+Z` on Windows. */
export function keys(mac: string): string {
  if (!isWindows) return mac;
  const key = mac.replace(/[⇧⌘]/g, '').replace('↩', 'Enter');
  return (mac.includes('⌘') ? 'Ctrl+' : '') + (mac.includes('⇧') ? 'Shift+' : '') + key;
}
