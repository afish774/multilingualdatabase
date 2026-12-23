import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import path from "path";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
  server: {
    port: 5173,
    proxy: {
      "/ask": "http://127.0.0.1:8000",
      "/datasets": "http://127.0.0.1:8000",
      "/upload_dataset": "http://127.0.0.1:8000",
      "/upload_json": "http://127.0.0.1:8000",
      "/connect_mongo": "http://127.0.0.1:8000",
      "/health": "http://127.0.0.1:8000",
      "/metrics": "http://127.0.0.1:8000",
      "/feedback": "http://127.0.0.1:8000",
      "/auth": "http://127.0.0.1:8000",
      "/chats": "http://127.0.0.1:8000",
    },
  },
  build: {
    outDir: "dist",
    sourcemap: false,
    rollupOptions: {
      output: {
        manualChunks: {
          vendor: ["react", "react-dom", "react-router-dom"],
          motion: ["gsap"],
        },
      },
    },
  },
});
