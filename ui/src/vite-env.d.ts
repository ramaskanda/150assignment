/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Public URL of the API service. Inlined into the bundle at build time. */
  readonly VITE_API_URL?: string;
  /** Shared key the API checks (X-API-Key). Inlined into the bundle, so it is
   * not a secret from visitors; it keeps out scanners and stray scripts. */
  readonly VITE_API_KEY?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
