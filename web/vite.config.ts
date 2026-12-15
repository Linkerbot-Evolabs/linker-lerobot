import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import { fileURLToPath, URL } from 'node:url'

// Production build goes straight into the Python package so FastAPI can serve it.
export default defineConfig({
  plugins: [vue()],
  resolve: { alias: { '@': fileURLToPath(new URL('./src', import.meta.url)) } },
  build: {
    outDir: '../src/linker_lerobot/web/static', emptyOutDir: true,
    rollupOptions: { input: { workbench: 'index.html', picoVr: 'pico-vr.html' } },
  },
  server: {
    port: 5173,
    proxy: {
      '/simulation-tools': { target: 'http://127.0.0.1:8899' },
      '/api': { target: 'http://127.0.0.1:8899', changeOrigin: false, ws: true },
    },
  },
})
