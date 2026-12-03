import { defineConfig } from 'vite'

export default defineConfig({
  esbuild: { jsx: 'automatic' },
  worker: { format: 'es', rollupOptions: { external: ['/static/ml/xgboost.mjs', '/static/ml/lightgbm.mjs'] } },
})
