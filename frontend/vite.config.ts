import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { loadEnv } from 'vite'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, '.', '')
  return {
    plugins: [react()],
    server: {
      proxy: {
        '/api': {
          target: env.FACTCHECK_API_PROXY || 'http://127.0.0.1:8000',
          changeOrigin: true,
          headers: env.FACTCHECK_API_KEY
            ? { 'X-API-Key': env.FACTCHECK_API_KEY }
            : undefined,
        },
      },
    },
  }
})