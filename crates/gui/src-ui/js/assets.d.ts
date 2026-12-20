declare module '*.svg?raw' {
  const content: string;
  export default content;
}
declare module '*.yaml' {
  const data: Record<string, unknown>;
  export default data;
}

/** False in the app handed out (`npm run build:release`), which has no GGS, FlipSight or AI control. */
declare const __DEVELOPER__: boolean;
