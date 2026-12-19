// What a design system's bundle reads React through: the page's own window.React and window.ReactDOM.
const HOOKS = ['useState','useEffect','useRef','useMemo','useCallback','useLayoutEffect','useSyncExternalStore','useContext','createContext','Fragment','createElement','forwardRef','memo','useId','useReducer'];

export const reactShims = {
  react: `const R = window.React; export default R; export const { ${HOOKS.join(', ')} } = R;`,
  'react-dom': `export default window.ReactDOM;`,
  // jsxs gets a static children array; spread it so React does not ask for keys.
  'react/jsx-runtime': `const R = window.React;
    const withKey = (p, k) => (k === undefined ? p : { ...p, key: k });
    export const jsx = (t, p, k) => R.createElement(t, withKey(p, k));
    export const jsxs = (t, p, k) => { const { children, ...rest } = p; return R.createElement(t, withKey(rest, k), ...children); };
    export const Fragment = R.Fragment;`,
};
