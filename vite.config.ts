import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { fileURLToPath, URL } from "node:url";

/**
 * Cross-origin isolation lets the in-browser AI use several CPU threads.
 * The same headers are set for Netlify (public/_headers) and Vercel (vercel.json).
 */
const isolationHeaders = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "credentialless",
};

/**
 * hunspell-asm (the spelling checker used by the word review) and its loader import some
 * CommonJS modules "as a namespace" and then call them, which only works in old Node builds.
 * Fix those imports while bundling: the engine and `unixify` become default imports (the
 * module itself), and `nanoid` a small local id generator with the same behaviour.
 */
function fixHunspellImports(): Plugin {
  const nanoid = /import \* as nanoid from ['"]nanoid['"];/;
  const callable = /import \* as (runtime|unixify) from (['"][^'"]+['"]);/g;
  return {
    name: "fix-hunspell-imports",
    enforce: "pre",
    transform(code, id) {
      if (!/[\\/](hunspell-asm|emscripten-wasm-loader)[\\/]/.test(id)) return null;
      if (!nanoid.test(code) && !/import \* as (runtime|unixify) /.test(code)) return null;
      return code
        .replace(
          nanoid,
          "const nanoid = (size = 21) => Array.from(crypto.getRandomValues(new Uint8Array(size)), (b) => " +
            "'useandom-26T198340PX75pxJACKVERYMINDBUSHWOLF_GQZbfghjklqvwyzrict'[b & 63]).join('');",
        )
        .replace(callable, "import $1 from $2;");
    },
  };
}

export default defineConfig({
  // Relative base so the build works on any host or sub-folder (GitHub Pages, Netlify, etc.).
  base: "./",
  plugins: [fixHunspellImports(), react(), tailwindcss()],
  resolve: {
    alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) },
  },
  optimizeDeps: {
    exclude: ["@ffmpeg/ffmpeg", "@ffmpeg/util", "@huggingface/transformers", "hunspell-asm", "emscripten-wasm-loader"],
  },
  worker: { format: "es", plugins: () => [fixHunspellImports()] },
  build: { target: "es2022", chunkSizeWarningLimit: 2000 },
  server: { headers: isolationHeaders },
  preview: { headers: isolationHeaders },
});
