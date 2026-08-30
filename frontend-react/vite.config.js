import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Чистый SPA: данные тянутся с внешнего FastAPI на клиенте → SSR не нужен.
// `npm run build` кладёт статику в dist/ → хостить на Vercel/Netlify/HF-Static (постоянно, бесплатно).
export default defineConfig({
  plugins: [react()],
})
