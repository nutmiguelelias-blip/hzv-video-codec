// Minimal Node 24 WASI runner for hz-wasm32-wasi.wasm
// Usage: node portable/wasm/run_wasi.mjs <wasm-path> [args...]
import { readFile } from "node:fs/promises";
import { WASI } from "node:wasi";
import { argv, exit } from "node:process";

const wasmPath = argv[2];
if (!wasmPath) {
  console.error("Usage: node run_wasi.mjs <hz.wasm> [--mount host:guest] [hz args...]");
  exit(2);
}

const preopens = {};
const cliArgs = ["hz"];
for (let i = 3; i < argv.length; i++) {
  if (argv[i] === "--mount" && i + 1 < argv.length) {
    const spec = argv[++i];
    const sep = spec.lastIndexOf("=");
    if (sep > 0) {
      const guest = spec.slice(0, sep);
      const host = spec.slice(sep + 1);
      preopens[guest] = host;
    } else {
      preopens["/work"] = spec;
    }
  } else {
    cliArgs.push(argv[i]);
  }
}

// Default: mount current working directory at /work if no explicit mounts
if (Object.keys(preopens).length === 0) {
  preopens["."] = ".";
}

const wasi = new WASI({
  version: "preview1",
  args: cliArgs,
  env: {},
  preopens,
  returnOnExit: true,
});

const bytes = await readFile(wasmPath);
const { instance } = await WebAssembly.instantiate(bytes, wasi.getImportObject());
const code = wasi.start(instance);
exit(code ?? 0);
