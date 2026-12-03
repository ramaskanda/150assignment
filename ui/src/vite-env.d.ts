/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Public URL of the API service. Inlined into the bundle at build time. */
  readonly VITE_API_URL?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
