#!/usr/bin/env node
/*
 * Process-footprint probe: fresh headless Chrome -> PoC page -> load engines ->
 * measure OS working set (RSS) per process before/after loading and after a
 * decode run. Chrome's SystemInfo.getProcessInfo returns no processes on this
 * headless build, so the process tree is read from the OS: every chrome.exe
 * whose command line carries this run's unique --user-data-dir token.
 *
 * Usage: node scripts/mem-probe.mjs <out.json> [baseUrl]
 *        baseUrl default http://127.0.0.1:8765/challenge-2-vad-asr/poc
 */
import { spawn, execFileSync } from "node:child_process";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [, , outFile, baseArg] = process.argv;
if (!outFile) {
  console.error("usage: node scripts/mem-probe.mjs <out.json> [baseUrl]");
  process.exit(2);
}
const BASE = (baseArg || "http://127.0.0.1:8765/challenge-2-vad-asr/poc").replace(/\/$/, "");
const chromePath = process.env.CHROME_PATH || "C:/Program Files/Google/Chrome/Application/chrome.exe";
const port = 9333 + Math.floor(Math.random() * 200);
const userDir = mkdtempSync(join(tmpdir(), "mem-chrome-"));
const token = userDir.split(/[\\/]/).pop();
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const chrome = spawn(chromePath, [
  "--headless=new",
  `--remote-debugging-port=${port}`,
  "--remote-allow-origins=*",
  `--user-data-dir=${userDir}`,
  "--enable-precise-memory-info",
  "--use-fake-device-for-media-stream",
  "--use-fake-ui-for-media-stream",
  "--no-first-run",
  "--no-default-browser-check",
  "--disable-extensions",
  "--autoplay-policy=no-user-gesture-required",
  "about:blank",
], { stdio: "ignore" });

let ws = null, msgId = 0;
const pending = new Map();
const logs = [];
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const id = ++msgId;
  pending.set(id, { resolve, reject });
  ws.send(JSON.stringify({ id, method, params }));
});
async function evaluate(expr) {
  const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error("eval failed: " + (r.exceptionDetails.exception?.description || r.exceptionDetails.text));
  return r.result.value;
}
const evalJson = (e) => evaluate(e).then((v) => (typeof v === "string" ? JSON.parse(v) : v));
async function waitFor(fn, ms, label) {
  const t0 = Date.now();
  while (Date.now() - t0 < ms) {
    try { const v = await fn(); if (v) return v; } catch {}
    await sleep(250);
  }
  throw new Error("timeout waiting for " + label);
}

function probeProcesses() {
  const script = [
    `$tok = '${token}'`,
    `Get-CimInstance Win32_Process -Filter "Name='chrome.exe'" | Where-Object { $_.CommandLine -like "*$tok*" } | ForEach-Object {`,
    `  $t = 'browser'`,
    `  if ($_.CommandLine -match '--type=([a-zA-Z-]+)') { $t = $Matches[1] }`,
    `  "$($_.ProcessId) $t $($_.WorkingSetSize)"`,
    `}`,
  ].join("; ");
  const out = execFileSync("powershell", ["-NoProfile", "-Command", script], { encoding: "utf8" });
  const rows = out.trim().split(/\r?\n/).filter(Boolean).map((line) => {
    const [pid, type, wsBytes] = line.trim().split(/\s+/);
    return { pid: Number(pid), type, workingSetMB: +(Number(wsBytes) / 1048576).toFixed(1) };
  });
  const sum = (f) => +rows.filter(f).reduce((a, r) => a + r.workingSetMB, 0).toFixed(1);
  return {
    processes: rows,
    processCount: rows.length,
    totalRssMB: sum(() => true),
    rendererRssMB: sum((r) => r.type === "renderer"),
    browserAndGpuRssMB: sum((r) => r.type === "browser" || r.type === "gpu-process"),
    utilityRssMB: sum((r) => r.type === "utility"),
    otherRssMB: sum((r) => !["renderer", "browser", "gpu-process", "utility"].includes(r.type)),
  };
}

async function snapshot(label) {
  const p = probeProcesses();
  let page = null;
  try {
    page = await evalJson(`JSON.stringify({
      jsHeapUsedMB: +(performance.memory.usedJSHeapSize / 1048576).toFixed(2),
      jsHeapTotalMB: +(performance.memory.totalJSHeapSize / 1048576).toFixed(2),
      state: document.getElementById("state").textContent,
    })`);
  } catch {}
  console.log(`[mem] ${label}: total ${p.totalRssMB} MB · renderer ${p.rendererRssMB} MB · browser+gpu ${p.browserAndGpuRssMB} MB · utility ${p.utilityRssMB} MB · jsHeap ${page?.jsHeapUsedMB ?? "-"} MB`);
  return { label, at: new Date().toISOString(), ...p, page };
}

async function cleanup(code) {
  try { if (ws) ws.close(); } catch {}
  try { chrome.kill(); } catch {}
  await sleep(500);
  try { rmSync(userDir, { recursive: true, force: true }); } catch {}
  process.exit(code);
}

async function main() {
  let version = null;
  for (let i = 0; i < 60 && !version; i++) {
    try { const r = await fetch(`http://127.0.0.1:${port}/json/version`); if (r.ok) version = await r.json(); } catch {}
    if (!version) await sleep(250);
  }
  if (!version) throw new Error("DevTools endpoint did not come up");
  const targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
  const page = targets.find((t) => t.type === "page");
  ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((res, rej) => { ws.addEventListener("open", res, { once: true }); ws.addEventListener("error", rej, { once: true }); });
  ws.addEventListener("message", (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) {
      const { resolve, reject } = pending.get(m.id);
      pending.delete(m.id);
      m.error ? reject(new Error(m.error.message)) : resolve(m.result);
    } else if (m.method === "Runtime.consoleAPICalled") {
      logs.push({ t: Date.now(), type: m.params.type, text: m.params.args.map((a) => a.value ?? a.description ?? "").join(" ") });
    }
  });
  await send("Runtime.enable");
  await send("Page.enable");

  const out = {
    ranAt: new Date().toISOString(),
    environment: { browser: version.Browser, os: process.platform, node: process.version, headless: true,
      flags: ["--enable-precise-memory-info", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"],
      method: "OS working set (Win32_Process WorkingSetSize) for every chrome.exe carrying this run's --user-data-dir token; fresh browser, one tab" },
    snapshots: {},
  };

  await send("Page.navigate", { url: `${BASE}/index.html` });
  await waitFor(() => evaluate(`document.readyState === "complete" && !!document.getElementById("btnStart")`), 20000, "page ready");
  await sleep(1500);
  out.snapshots.pageLoadedIdle = await snapshot("page loaded, engines not started");

  const logStart = logs.length;
  await evaluate(`document.getElementById("btnStart").click()`);
  await waitFor(() => logs.slice(logStart).find((l) => /\[asr:stream\] ready/.test(l.text)), 120000, "streaming ASR ready");
  await sleep(2000);
  out.snapshots.streamingEngineLoaded = await snapshot("VAD + streaming zipformer loaded (fake mic running)");

  await evaluate(`document.getElementById("btnStop").click()`);
  await sleep(500);
  // Decode pass over the 13.45 s fixture (3 utterances) to touch the decoder paths.
  const t0 = Date.now();
  await evaluate(`(async () => {
    const b = await (await fetch("samples/f_three.wav")).blob();
    const f = new File([b], "f_three.wav", { type: "audio/wav" });
    const dt = new DataTransfer(); dt.items.add(f);
    const el = document.getElementById("file");
    el.files = dt.files;
    el.dispatchEvent(new Event("change"));
    return true;
  })()`);
  await waitFor(async () => (await evalJson(`JSON.stringify({ n: document.querySelectorAll("#turns .turn").length })`)).n >= 3, 120000, "3 turns decoded");
  out.snapshots.afterDecodeRun = await snapshot("after decoding f_three.wav (3 turns)");
  out.decodeWallMs = Date.now() - t0;

  out.deltasMB = {
    enginesOnTopOfIdle: +(out.snapshots.streamingEngineLoaded.totalRssMB - out.snapshots.pageLoadedIdle.totalRssMB).toFixed(1),
    rendererEnginesOnTopOfIdle: +(out.snapshots.streamingEngineLoaded.rendererRssMB - out.snapshots.pageLoadedIdle.rendererRssMB).toFixed(1),
    decodeRunOverEngineLoaded: +(out.snapshots.afterDecodeRun.totalRssMB - out.snapshots.streamingEngineLoaded.totalRssMB).toFixed(1),
  };
  out.notes = [
    "Chrome headless shares one renderer process for the page and its dedicated Web Workers, so the sherpa WASM heap shows up under rendererRssMB.",
    "The sherpa worker reports a 512 MB WASM heap reservation (Module.HEAPU8.buffer.byteLength); only touched pages are resident in RSS.",
    "Working-set numbers include V8/JIT warm-up and page cache; treat them as an upper bound on steady-state footprint for a 196 MB model bundle.",
  ];
  writeFileSync(outFile, JSON.stringify(out, null, 2));
  console.log("[mem] wrote", outFile);
  await cleanup(0);
}

main().catch(async (e) => { console.error("[mem] ERROR:", e.message); await cleanup(1); });
