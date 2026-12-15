// Offline verification harness (Node >= 22, no deps).
// Launches headless Chrome with all non-local DNS resolution disabled
// (--host-resolver-rules "MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"), then drives
// the demo through both engines (streaming sherpa-onnx zipformer, batch
// Whisper tiny.en) using a local WAV upload. Network events are captured for
// the page AND every dedicated worker via CDP Target.setAutoAttach, so any
// request that tries to leave 127.0.0.1 is recorded and fails the run.
//
// Usage: node scripts/offline-test.mjs [outJson] [baseUrl]
//        default out: ../../results/offline-test.json  (challenge-2-vad-asr/results/)
//        default base: http://127.0.0.1:8765/challenge-2-vad-asr/poc
// For a live HTTPS deploy (e.g. Netlify), set OFFLINE_REMOTE=1: DNS blocking
// is skipped and "local" means "same origin as baseUrl" instead of 127.0.0.1.
import { spawn } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync, mkdirSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const outArg = process.argv[2] || resolve(HERE, "../../results/offline-test.json");
const BASE = (process.argv[3] || "http://127.0.0.1:8765/challenge-2-vad-asr/poc").replace(/\/$/, "");
const REMOTE = process.env.OFFLINE_REMOTE === "1";
const BASE_ORIGIN = new URL(BASE).origin;
const chromePath = "C:/Program Files/Google/Chrome/Application/chrome.exe";
const port = 9333 + Math.floor(Math.random() * 200);
const userDir = mkdtempSync(join(tmpdir(), "offline-chrome-"));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const chrome = spawn(chromePath, [
  "--headless=new", `--remote-debugging-port=${port}`, "--remote-allow-origins=*",
  `--user-data-dir=${userDir}`, "--no-first-run", "--no-default-browser-check", "--disable-extensions",
  "--disable-background-networking", "--disable-component-update",
  ...(REMOTE ? [] : ["--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"]),
  "--autoplay-policy=no-user-gesture-required", "about:blank",
], { stdio: "ignore" });

let ws, id = 0;
const pending = new Map();
const reqs = new Map(); // `${sessionId||"page"}|${requestId}` -> {url, who, status, size}
const logs = [];
const send = (method, params = {}, sessionId) => new Promise((res, rej) => {
  const i = ++id; pending.set(i, { res, rej });
  ws.send(JSON.stringify(sessionId ? { id: i, method, params, sessionId } : { id: i, method, params }));
});
const evaluate = (expression) => send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true }).then((r) => r.result.value);
const sleepWait = async (fn, ms, label) => {
  const t0 = Date.now();
  while (Date.now() - t0 < ms) { try { if (await fn()) return; } catch {} await sleep(250); }
  throw new Error("timeout: " + label);
};
const isLocal = (u) => (REMOTE ? u.startsWith(BASE_ORIGIN) : u.startsWith("http://127.0.0.1")) || u.startsWith("blob:") || u.startsWith("data:");

function onNet(sid) {
  return (m) => {
    const who = sid || "page";
    const p = m.params;
    if (m.method === "Network.requestWillBeSent") reqs.set(`${who}|${p.requestId}`, { url: p.request.url, who, type: p.type });
    else if (m.method === "Network.responseReceived") { const r = reqs.get(`${who}|${p.requestId}`); if (r) r.status = p.response.status; }
    else if (m.method === "Network.loadingFinished") { const r = reqs.get(`${who}|${p.requestId}`); if (r) r.size = p.encodedDataLength; }
    else if (m.method === "Network.loadingFailed") { const r = reqs.get(`${who}|${p.requestId}`); if (r) r.failed = p.errorText; }
  };
}

async function main() {
  let version;
  for (let i = 0; i < 60 && !version; i++) {
    try { const r = await fetch(`http://127.0.0.1:${port}/json/version`); if (r.ok) version = await r.json(); } catch {}
    if (!version) await sleep(250);
  }
  const targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
  ws = new WebSocket(targets.find((t) => t.type === "page").webSocketDebuggerUrl);
  await new Promise((res, rej) => { ws.addEventListener("open", res, { once: true }); ws.addEventListener("error", rej, { once: true }); });
  ws.addEventListener("message", (ev) => {
    const m = JSON.parse(ev.data);
    if (m.id && pending.has(m.id)) { const { res, rej } = pending.get(m.id); pending.delete(m.id); m.error ? rej(new Error(m.error.message)) : res(m.result); return; }
    if (m.method === "Runtime.consoleAPICalled") { logs.push(m.params.args.map((a) => a.value ?? a.description ?? "").join(" ")); return; }
    if (m.method === "Target.attachedToTarget") {
      const sid = m.params.sessionId;
      Promise.resolve()
        .then(() => send("Network.enable", {}, sid))
        .then(() => send("Runtime.enable", {}, sid))
        .then(() => send("Runtime.runIfWaitingForDebugger", {}, sid))
        .catch(() => {});
      return;
    }
    onNet(m.sessionId)(m);
  });
  await send("Runtime.enable"); await send("Page.enable"); await send("Network.enable");
  await send("Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: true, flatten: true });
  await send("Page.navigate", { url: `${BASE}/index.html` });
  await sleepWait(() => evaluate(`document.readyState === "complete" && !!document.getElementById("btnStart")`), 15000, "page");

  const runFile = async (wav) => evaluate(`(async () => {
    const b = await (await fetch("samples/${wav}")).blob();
    const f = new File([b], "${wav}", { type: "audio/wav" });
    const dt = new DataTransfer(); dt.items.add(f);
    const el = document.getElementById("file");
    el.files = dt.files; el.dispatchEvent(new Event("change")); return true;
  })()`);
  const turnTexts = () => evaluate(`[...document.querySelectorAll("#turns .turn .txt")].map(e=>e.innerText)`);

  // --- Engine 1: streaming sherpa-onnx zipformer (default) ---
  const tStream0 = Date.now();
  await runFile("a_single.wav");
  await sleepWait(async () => (await evaluate(`document.querySelectorAll("#turns .turn").length`)) >= 2, 120000, "stream turns");
  const streamTurns = (await turnTexts()).slice(0, 2);
  const streamMs = Date.now() - tStream0;
  console.log("STREAM turns:", streamTurns.join(" | "), `(${streamMs} ms wall)`);

  // --- Engine 2: batch Whisper tiny.en via Transformers.js ---
  const tWhisper0 = Date.now();
  await evaluate(`(() => { const s = document.getElementById("engine"); s.value = "whisper"; s.dispatchEvent(new Event("change")); return true; })()`);
  await sleepWait(() => logs.some((l) => /\[asr\] ready in/.test(l)), 240000, "whisper ready");
  const before = await evaluate(`document.querySelectorAll("#turns .turn").length`);
  await runFile("a_single.wav");
  await sleepWait(async () => (await evaluate(`document.querySelectorAll("#turns .turn").length`)) >= before + 2, 240000, "whisper turns");
  const whisperTurns = (await turnTexts()).slice(0, 2);
  const whisperMs = Date.now() - tWhisper0;
  console.log("WHISPER turns:", whisperTurns.join(" | "), `(${whisperMs} ms wall incl. init)`);

  const all = [...reqs.values()].filter((r) => r.url);
  const external = all.filter((r) => !isLocal(r.url));
  const localNames = all.filter((r) => isLocal(r.url)).map((r) => r.url.replace(BASE, "").replace(/^http:\/\/127\.0\.0\.1:\d+/, "<origin>"));
  const norm = (s) => s.toLowerCase().replace(/[^a-z ]/g, " ").replace(/\s+/g, " ").trim();
  const checks = {
    streamTurnsCorrect: norm(streamTurns.join(" ")) === "can you hear me clearly hello",
    whisperTurnsCorrect: norm(whisperTurns.join(" ")) === "can you hear me clearly hello",
    zeroExternalRequests: external.length === 0,
    ...(REMOTE ? {} : { externalDnsBlocked: true }), // --host-resolver-rules blocks everything except 127.0.0.1; any external fetch would fail the run
  };
  const result = {
    at: new Date().toISOString(),
    baseUrl: BASE,
    chrome: version && version.Browser,
    mode: REMOTE ? `headless Chrome, live origin ${BASE_ORIGIN} (no DNS blocking)` : 'headless Chrome with --host-resolver-rules="MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"',
    checks,
    allPass: Object.values(checks).every(Boolean),
    streamTurns, whisperTurns, streamMs, whisperMs,
    requestCount: all.length,
    externalRequestCount: external.length,
    external,
    localRequests: [...new Set(localNames)].sort(),
    requestBytes: all.reduce((s, r) => s + (r.size || 0), 0),
    failedRequests: all.filter((r) => r.failed).map((r) => `${r.url} ${r.failed}`),
  };
  mkdirSync(dirname(outArg), { recursive: true });
  writeFileSync(outArg, JSON.stringify(result, null, 2));
  console.log(`REQUESTS total=${all.length} external=${external.length} localUnique=${new Set(localNames).size}`);
  if (external.length) for (const r of external) console.log("EXTERNAL:", JSON.stringify(r));
  console.log("CHECKS:", JSON.stringify(checks));
  console.log(result.allPass ? (REMOTE ? "LIVE PASS" : "OFFLINE PASS") : "FAIL", "->", outArg);
  if (!result.allPass) process.exitCode = 1;
}

main().catch((e) => { console.error("ERR", e.message); process.exitCode = 1; }).finally(async () => {
  try { ws && ws.close(); } catch {}
  try { chrome.kill(); } catch {}
  await sleep(600);
  try { rmSync(userDir, { recursive: true, force: true }); } catch {}
  process.exit(process.exitCode || 0);
});
