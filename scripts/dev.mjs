/**
 * Unified live launcher for `npm start` and `npm run dev`.
 * Starts Ollama (background if needed), FastAPI backend (8080), and React + Vite frontend (5173).
 */

import { spawn } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import net from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const BACKEND_DIR = path.join(ROOT, "backend");
const FRONTEND_DIR = path.join(ROOT, "frontend");
const VENV_PYTHON = path.join(ROOT, ".venv", "Scripts", "python.exe");

function readEnvPort(fallback) {
  if (process.env.BACKEND_PORT) return Number(process.env.BACKEND_PORT) || fallback;
  try {
    const envText = fs.readFileSync(path.join(ROOT, ".env"), "utf-8");
    const m = envText.match(/^\s*BACKEND_PORT\s*=\s*(\d+)/m);
    if (m) return Number(m[1]) || fallback;
  } catch {}
  return fallback;
}

const BACKEND_PORT = readEnvPort(8080);
const FRONTEND_PORT = 5173;
const OLLAMA_URL = "http://127.0.0.1:11434/api/tags";

function checkHttp(url, timeoutMs = 1500) {
  return new Promise((resolve) => {
    const req = http.get(url, { timeout: timeoutMs }, (res) => {
      let body = "";
      res.on("data", (chunk) => (body += chunk));
      res.on("end", () => resolve({ ok: res.statusCode >= 200 && res.statusCode < 500, body }));
    });
    req.on("error", () => resolve({ ok: false, body: "" }));
    req.on("timeout", () => {
      req.destroy();
      resolve({ ok: false, body: "" });
    });
  });
}

function checkPortOpen(host, port, timeoutMs = 1000) {
  return new Promise((resolve) => {
    const socket = net.createConnection({ host, port });
    const done = (val) => {
      socket.destroy();
      resolve(val);
    };
    socket.setTimeout(timeoutMs);
    socket.on("connect", () => done(true));
    socket.on("timeout", () => done(false));
    socket.on("error", () => done(false));
  });
}

async function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function ensureOllamaBackground() {
  let status = await checkHttp(OLLAMA_URL, 1500);
  if (!status.ok) {
    console.log("[ollama] Starting Ollama silently in the background...");
    try {
      const child = spawn("ollama", ["serve"], {
        detached: true,
        stdio: "ignore",
        windowsHide: true,
      });
      child.unref();
      for (let i = 0; i < 12; i++) {
        await sleep(1000);
        status = await checkHttp(OLLAMA_URL, 1500);
        if (status.ok) break;
      }
    } catch {
      console.log("[ollama] Warning: could not auto-start Ollama. Ensure Ollama is installed.");
    }
  }
  if (status.ok) {
    let models = [];
    try {
      models = (JSON.parse(status.body).models || []).map((m) => m.name);
    } catch {}
    console.log(`[ollama] Connected (${models.join(", ") || "ready"})`);
  }
}

function prefixStream(stream, label) {
  let buf = "";
  stream.on("data", (chunk) => {
    buf += chunk.toString();
    const lines = buf.split(/\r?\n/);
    buf = lines.pop() ?? "";
    for (const line of lines) {
      if (line.trim()) console.log(`[${label}] ${line}`);
    }
  });
}

async function main() {
  if (!fs.existsSync(VENV_PYTHON) || !fs.existsSync(path.join(FRONTEND_DIR, "node_modules"))) {
    console.error("[ERROR] Dependencies missing. Please run `npm install` first.");
    process.exit(1);
  }

  await ensureOllamaBackground();
  const mongoUp = await checkPortOpen("127.0.0.1", 27017);
  console.log(
    mongoUp
      ? "[mongodb] Connected on mongodb://127.0.0.1:27017 (Q&A revision memory enabled)"
      : "[mongodb] Not running on 127.0.0.1:27017 (using local in-memory Q&A fallback)"
  );

  const children = [];
  const backendAlreadyUp = await checkPortOpen("127.0.0.1", BACKEND_PORT);
  const frontendAlreadyUp = await checkPortOpen("127.0.0.1", FRONTEND_PORT);

  if (backendAlreadyUp) {
    console.log(`[backend] Already running on http://127.0.0.1:${BACKEND_PORT}`);
  } else {
    const backend = spawn(
      VENV_PYTHON,
      [
        "-m",
        "uvicorn",
        "app.main:app",
        "--app-dir",
        BACKEND_DIR,
        "--host",
        "127.0.0.1",
        "--port",
        String(BACKEND_PORT),
      ],
      { cwd: ROOT, stdio: ["ignore", "pipe", "pipe"] }
    );
    prefixStream(backend.stdout, "backend");
    prefixStream(backend.stderr, "backend");
    children.push(backend);
  }

  if (frontendAlreadyUp) {
    console.log(`[frontend] Already running on http://localhost:${FRONTEND_PORT}`);
  } else {
    const isWin = process.platform === "win32";
    const frontend = spawn(
      isWin ? "cmd.exe" : "npm",
      isWin
        ? ["/d", "/s", "/c", "npm", "--prefix", FRONTEND_DIR, "run", "dev"]
        : ["--prefix", FRONTEND_DIR, "run", "dev"],
      {
        cwd: ROOT,
        stdio: ["ignore", "pipe", "pipe"],
      }
    );
    prefixStream(frontend.stdout, "frontend");
    prefixStream(frontend.stderr, "frontend");
    children.push(frontend);
  }

  // Wait briefly for both servers to become reachable before printing the live link banner
  for (let i = 0; i < 20; i++) {
    const [bOk, fOk] = await Promise.all([
      checkPortOpen("127.0.0.1", BACKEND_PORT),
      checkPortOpen("127.0.0.1", FRONTEND_PORT),
    ]);
    if (bOk && fOk) break;
    await sleep(500);
  }

  console.log("\n==============================================================");
  console.log("  KLH Course & Campus Policy Copilot is LIVE!");
  console.log(`  Open Web App : http://localhost:${FRONTEND_PORT}`);
  console.log(`  API Docs     : http://127.0.0.1:${BACKEND_PORT}/docs`);
  console.log("  Press Ctrl+C to stop both servers.");
  console.log("==============================================================\n");

  const shutdown = () => {
    for (const child of children) {
      if (child.pid) {
        if (process.platform === "win32") {
          spawn("taskkill", ["/pid", String(child.pid), "/T", "/F"], { stdio: "ignore" });
        } else {
          child.kill("SIGTERM");
        }
      }
    }
    process.exit(0);
  };

  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);

  if (children.length === 0) {
    // Both servers were already running externally; keep process alive only briefly or exit cleanly
    return;
  }

  for (const child of children) {
    child.on("exit", (code) => {
      if (code && code !== 0) {
        console.error(`A server process exited with code ${code}`);
      }
    });
  }
}

main().catch((err) => {
  console.error("[ERROR]", err);
  process.exit(1);
});
