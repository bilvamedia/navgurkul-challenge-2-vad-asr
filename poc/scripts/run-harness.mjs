#!/usr/bin/env node
/*
 * Drive a harness page (soak.html / bench*.html) in headless Chrome over CDP
 * and write window.__SOAK__ (or window.__BENCH__) to a JSON file.
 *
 * Usage: node scripts/run-harness.mjs <url> <out.json> [maxWaitMin=40] [chromePath]
 * Requires Node >= 22 (global fetch + WebSocket). No npm dependencies.
 */
import { spawn } from "node:child_process";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [, , url, outFile, maxWaitMinArg = "40", chromeArg] = process.argv;
if (!url || !outFile) {
  console.error("usage: node scripts/run-harness.mjs <url> <out.json> [maxWaitMin=40] [chromePath]");
  process.exit(2);
}
const maxWaitMs = Number(maxWaitMinArg) * 60000;
const chromePath = chromeArg || "C:/Program Files/Google/Chrome/Application/chrome.exe";
const port = 9333 + Math.floor(Math.random() * 200);
const userDir = mkdtempSync(join(tmpdir(), "harness-chrome-"));

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const chrome = spawn(chromePath, [
  "--headless=new",
  `--remote-debugging-port=${port}`,
  "--remote-allow-origins=*",
  `--user-data-dir=${userDir}`,
  "--enable-precise-memory-info",
  "--no-first-run",
  "--no-default-browser-check",
  "--disable-extensions",
  "--autoplay-policy=no-user-gesture-required",
  "about:blank",
], { stdio: "ignore" });

let ws = null;
let msgId = 0;
const pending = new Map();

function send(method, params = {}) {
  return new Promise((resolve, reject) => {
    const id = ++msgId;
    pending.set(id, { resolve, reject });
    ws.send(JSON.stringify({ id, method, params }));
  });
}

async function evaluate(expr) {
  const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error("eval failed: " + (r.exceptionDetails.exception?.description || r.exceptionDetails.text));
  return r.result.value;
}

async function cleanup(code) {
  try { if (ws) { ws.close(); } } catch {}
  try { chrome.kill(); } catch {}
  await sleep(500);
  try { rmSync(userDir, { recursive: true, force: true }); } catch {}
  process.exit(code);
}

async function main() {
  // Wait for the DevTools endpoint.
  let version = null;
  for (let i = 0; i < 60 && !version; i++) {
    try {
      const r = await fetch(`http://127.0.0.1:${port}/json/version`);
      if (r.ok) version = await r.json();
    } catch {}
    if (!version) await sleep(250);
  }
  if (!version) throw new Error("Chrome DevTools endpoint did not come up on port " + port);
  console.log("[runner] browser:", version.Browser);

  const targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
  const page = targets.find((t) => t.type === "page");
  if (!page) throw new Error("no page target");

  ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((res, rej) => { ws.addEventListener("open", res, { once: true }); ws.addEventListener("error", rej, { once: true }); });
  ws.addEventListener("message", (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) {
      const { resolve, reject } = pending.get(m.id);
      pending.delete(m.id);
      m.error ? reject(new Error(m.error.message)) : resolve(m.result);
    } else if (m.method === "Runtime.consoleAPICalled" && (m.params.type === "error" || m.params.type === "warning")) {
      console.log(`[page:${m.params.type}]`, m.params.args.map((a) => a.value ?? a.description ?? "").join(" ").slice(0, 200));
    } else if (m.method === "Runtime.exceptionThrown") {
      console.log("[page:exception]", (m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text || "").slice(0, 300));
    }
  });
  await send("Runtime.enable");
  await send("Page.enable");
  await send("Page.navigate", { url });
  console.log("[runner] navigating:", url);

  const t0 = Date.now();
  let lastLog = "";
  let result = null;
  while (Date.now() - t0 < maxWaitMs) {
    await sleep(5000);
    let snap;
    try {
      snap = await evaluate(`(() => {
        const done = !!(window.__SOAK_DONE__ || window.__BENCH_DONE__ || window.__WER_DONE__);
        const r = window.__SOAK__ || window.__BENCH__ || window.__WER__ || null;
        if (!r) return JSON.stringify({ done: false, status: "booting" });
        let atAudioMin = null, turns = null, heap = null, wasm = null;
        if (r.samples) { const s = r.samples[r.samples.length - 1]; atAudioMin = s.atAudioMin; turns = s.turns; heap = s.jsHeapMB; wasm = s.wasmMemMB; }
        return JSON.stringify({ done, status: r.status, atAudioMin, turns, heap, wasm, wallMs: r.wallMs || null });
      })()`);
    } catch (e) {
      console.log("[runner] eval retry:", e.message.slice(0, 120));
      continue;
    }
    const s = JSON.parse(snap);
    const line = `[runner] wall ${((Date.now() - t0) / 1000).toFixed(0)}s status=${s.status} audioMin=${s.atAudioMin ?? "-"} turns=${s.turns ?? "-"} heap=${s.heap ?? "-"}MB wasm=${s.wasm ?? "-"}MB`;
    if (line !== lastLog) { console.log(line); lastLog = line; }
    if (s.done) {
      result = JSON.parse(await evaluate(`JSON.stringify(window.__SOAK_DONE__ ? window.__SOAK__ : window.__WER_DONE__ ? window.__WER__ : window.__BENCH__)`));
      break;
    }
  }
  if (!result) throw new Error("harness did not finish within " + maxWaitMinArg + " minutes");
  writeFileSync(outFile, JSON.stringify(result, null, 2));
  console.log("[runner] wrote", outFile);
  await cleanup(result.status === "done" ? 0 : 1);
}

main().catch(async (e) => {
  console.error("[runner] ERROR:", e.message);
  await cleanup(1);
});
