/** An eval as shown: a whole number with its sign; zero carries none. */
export const wholeEval = (v: number): string => {
  const r = Math.round(v);
  return (r > 0 ? '+' : r < 0 ? '−' : '') + Math.abs(r);
};
