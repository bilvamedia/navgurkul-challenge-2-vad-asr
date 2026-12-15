#!/usr/bin/env node
/*
 * Headless reliability tests for the demo page (app.js), driven over CDP.
 * Node >= 22 (global fetch + WebSocket), no npm dependencies.
 *
 * Fault-injection scenarios (file mode, ?fault= hook in app.js):
 *   modelload  first two ASR init attempts fail -> retry ladder (0.5 s, 2 s) -> 3rd succeeds -> file transcribes
 *   oom        streaming finish throws RangeError -> worker reset, max-utterance halved -> next file transcribes
 *   timeout    streaming finish stalls -> withTimeout fires -> worker reset -> next file transcribes
 *   crash      ASR worker error event -> WORKER_CRASH reset -> next file transcribes
 *
 * Browser-limit scenarios (real handlers in app.js, Chrome fake audio device):
 *   visibility hidden -> [VISIBILITY] pause -> visible -> mic re-acquired
 *   devicechange -> [DEVICE_CHANGE] hard reset
 *   track ended -> [AUDIO_CAPTURE] reset
 *
 * Also samples Chrome process working set (RSS) via CDP SystemInfo.getProcessInfo + OS.
 *
 * Usage: node scripts/reliability-test.mjs <out.json> [baseUrl]
 *        baseUrl default http://127.0.0.1:8765/challenge-2-vad-asr/poc
 */
import { spawn, execFileSync } from "node:child_process";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [, , outFile, baseArg] = process.argv;
if (!outFile) {
  console.error("usage: node scripts/reliability-test.mjs <out.json> [baseUrl]");
  process.exit(2);
}
const BASE = (baseArg || "http://127.0.0.1:8765/challenge-2-vad-asr/poc").replace(/\/$/, "");
const chromePath = process.env.CHROME_PATH || "C:/Program Files/Google/Chrome/Application/chrome.exe";
const port = 9333 + Math.floor(Math.random() * 200);
const userDir = mkdtempSync(join(tmpdir(), "rel-chrome-"));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const BASELINE = [
  "HELLO CAN YOU HEAR ME",
  "I NEED TO RESCHEDULE MY APPOINTMENT TO THURSDAY AFTERNOON",
  "MY PHONE NUMBER IS NINE EIGHT SEVEN SIX FIVE EXTENSION TWO FOUR",
];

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

let ws = null;
let msgId = 0;
const pending = new Map();
const logs = []; // { t, type, text } across navigations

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

const evalJson = (expr) => evaluate(expr).then((v) => (typeof v === "string" ? JSON.parse(v) : v));

async function waitFor(fn, timeoutMs, label) {
  const t0 = Date.now();
  let lastErr = null;
  while (Date.now() - t0 < timeoutMs) {
    try {
      const v = await fn();
      if (v) return v;
      lastErr = null;
    } catch (e) { lastErr = e; }
    await sleep(250);
  }
  throw new Error(`timeout (${timeoutMs} ms) waiting for ${label}${lastErr ? " — " + lastErr.message : ""}`);
}

const logText = (l) => `${l.type || "log"}: ${l.text}`;
const findLog = (re, from = 0) => logs.slice(from).find((l) => re.test(l.text));

async function navigate(url, readyExpr, timeoutMs = 20000) {
  await send("Page.navigate", { url });
  await sleep(300);
  await waitFor(() => evaluate(`document.readyState === "complete" && (${readyExpr})`), timeoutMs, "page ready: " + url);
  await sleep(200);
}

const PAGE_SNAP = `(() => {
  const t = [...document.querySelectorAll("#turns .turn .txt")].map((e) => e.innerText.trim());
  return JSON.stringify({
    turns: t.length,
    texts: t,
    maxUtt: document.getElementById("maxUtt").value,
    errHidden: document.getElementById("err").hidden,
    errText: document.getElementById("err").textContent,
    state: document.getElementById("state").textContent,
    btnStartDisabled: document.getElementById("btnStart").disabled,
    btnStopDisabled: document.getElementById("btnStop").disabled,
    faultLog: window.__faultLog || [],
  });
})()`;
const snapshot = () => evalJson(PAGE_SNAP);

const triggerFile = `(async () => {
  const b = await (await fetch("samples/f_three.wav")).blob();
  const f = new File([b], "f_three.wav", { type: "audio/wav" });
  const dt = new DataTransfer();
  dt.items.add(f);
  const el = document.getElementById("file");
  el.files = dt.files;
  el.dispatchEvent(new Event("change"));
  return true;
})()`;

function pickLogs(from, re) {
  return logs.slice(from).filter((l) => re.test(l.text) || l.type === "exception").map(logText).slice(0, 40);
}

/* ---------------- fault-injection scenarios ---------------- */

async function runFaultScenario(fault) {
  const t0 = Date.now();
  await navigate(`${BASE}/index.html?fault=${fault}`, `!!window.__faultLog`);
  const logStart = logs.length;

  await evaluate(triggerFile);
  const result = { fault, checks: {}, pass: false };

  if (fault === "modelload") {
    await waitFor(async () => (await snapshot()).turns >= 3, 120000, "3 turns (modelload)");
    const s = await snapshot();
    const texts = s.texts.slice(0, 3).reverse();
    result.checks.injectedTwice = s.faultLog.length === 2 && s.faultLog.every((f) => f.fault === "modelload");
    result.checks.attempt1Logged = !!findLog(/init attempt 1\/3 failed/, logStart);
    result.checks.attempt2Logged = !!findLog(/init attempt 2\/3 failed/, logStart);
    result.checks.attempt3Succeeded = !!findLog(/init succeeded on attempt 3/, logStart);
    result.checks.textsExact = JSON.stringify(texts) === JSON.stringify(BASELINE);
    result.checks.errHidden = s.errHidden === true;
    result.texts = texts;
    result.maxUtt = s.maxUtt;
    result.logs = pickLogs(logStart, /\[asr\]|\[fault\]/);
    result.elapsedMs = Date.now() - t0;
  } else {
    const expectLog = {
      oom: { recovery: /\[asr\] recovery \(OOM\)/, detail: /streaming ASR finish failed: .*out of bounds/ },
      timeout: { recovery: /\[asr\] recovery \(TIMEOUT\)/, detail: /ASR finish \(fault\) timed out after 1500 ms/ },
      crash: { recovery: /\[asr\] recovery \(WORKER_CRASH\)/, detail: /streaming ASR finish failed: WORKER_CRASH/ },
    }[fault];
    const expectCode = { oom: "OOM", timeout: "TIMEOUT", crash: "WORKER_CRASH" }[fault];

    // Wait for injection, capture the banner from the DOM, then wait for recovery.
    const faultEntry = await waitFor(() => logs.slice(logStart).find((l) => l.text.includes("[fault] injected:")), 30000, `fault injection (${fault})`);
    let bannerText = "";
    try {
      bannerText = await waitFor(async () => {
        const s = await snapshot();
        return !s.errHidden && s.errText.startsWith(`[${expectCode}]`) ? s.errText : null;
      }, 30000, `banner [${expectCode}]`);
    } catch {}
    const recovered = await waitFor(() => logs.slice(logStart).find((l) => /\[asr\] recovered/.test(l.text)), 90000, `recovery (${fault})`);
    // Give the tail of run #1 time to finish (VAD-only turns with ASR down).
    await sleep(800);
    await waitFor(async () => (await snapshot()).turns >= 3, 60000, "first file run complete");
    const afterRecovery = await snapshot();
    result.recoveryMs = recovered.t - faultEntry.t;

    // Run #2 after recovery must transcribe normally.
    await evaluate(triggerFile);
    await waitFor(async () => (await snapshot()).turns >= 6, 120000, "second file run complete");
    await waitFor(async () => (await snapshot()).errHidden === true, 15000, "banner cleared");
    const s = await snapshot();
    const texts = s.texts.slice(0, 3).reverse();
    const firstRun = s.texts.slice(3);

    result.checks.faultInjected = s.faultLog.length === 1 && s.faultLog[0].fault === fault;
    result.checks.recoveryLogged = !!findLog(expectLog.recovery, logStart);
    result.checks.failureLogged = !!findLog(expectLog.detail, logStart);
    result.checks.bannerShown = bannerText.startsWith(`[${expectCode}]`);
    result.bannerText = bannerText;
    result.checks.firstRunTurnHasErrorMarker = firstRun.some((t) => /ASR finished with error|ASR error \[|no transcript/i.test(t));
    result.checks.textsAfterRecoveryExact = JSON.stringify(texts) === JSON.stringify(BASELINE);
    result.checks.errHiddenAfter = s.errHidden === true;
    result.checks.oomHalvedMaxUtt = fault !== "oom" || s.maxUtt === "15";
    result.textsAfterRecovery = texts;
    result.firstRunTexts = firstRun;
    result.maxUtt = afterRecovery.maxUtt;
    result.logs = pickLogs(logStart, /\[asr\]|\[fault\]|\[OOM\]|\[TIMEOUT\]|\[WORKER_CRASH\]/);
    result.elapsedMs = Date.now() - t0;
  }
  result.pass = Object.values(result.checks).every(Boolean);
  delete result.faultLog;
  return result;
}

/* ---------------- fake-mic browser-limit scenarios ---------------- */

async function runMicScenario() {
  const t0 = Date.now();
  // Capture the stream returned by getUserMedia so the test can fire "ended" on it.
  await send("Page.addScriptToEvaluateOnNewDocument", { source: `
    (() => {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return;
      const orig = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
      navigator.mediaDevices.getUserMedia = (c) => orig(c).then((s) => { window.__testStream = s; return s; });
    })();
  ` });
  await navigate(`${BASE}/index.html`, `!!document.getElementById("btnStart")`);
  const logStart = logs.length;
  const micStarts = () => logs.slice(logStart).filter((l) => l.text.includes("[mic] started")).length;
  const result = { checks: {} };

  // 1. start mic (fake audio device)
  await evaluate(`document.getElementById("btnStart").click()`);
  await waitFor(async () => micStarts() >= 1 && (await evaluate(`!document.getElementById("btnStop").disabled`)), 60000, "mic started");
  const started1 = await snapshot();
  result.checks.micStarted = started1.btnStopDisabled === false && !!findLog(/\[mic\] started/, logStart);

  // 2. visibility hidden -> pause
  await evaluate(`(() => {
    Object.defineProperty(document, "hidden", { value: true, configurable: true });
    Object.defineProperty(document, "visibilityState", { value: "hidden", configurable: true });
    document.dispatchEvent(new Event("visibilitychange"));
    return true;
  })()`);
  await sleep(400);
  const hiddenSnap = await snapshot();
  result.checks.visibilityPaused = hiddenSnap.state === "PAUSED" && hiddenSnap.errText.startsWith("[VISIBILITY]") && hiddenSnap.errHidden === false;

  // 3. visible -> resume (re-acquire mic)
  const beforeResume = micStarts();
  await evaluate(`(() => {
    Object.defineProperty(document, "hidden", { value: false, configurable: true });
    Object.defineProperty(document, "visibilityState", { value: "visible", configurable: true });
    document.dispatchEvent(new Event("visibilitychange"));
    return true;
  })()`);
  await waitFor(async () => micStarts() > beforeResume && (await evaluate(`!document.getElementById("btnStop").disabled`)), 30000, "mic resumed");
  await sleep(400);
  const resumedSnap = await snapshot();
  result.checks.visibilityResumed = resumedSnap.state !== "PAUSED" && resumedSnap.errHidden === true && resumedSnap.btnStopDisabled === false && micStarts() > beforeResume;

  // 4. devicechange -> hard reset + banner
  await evaluate(`navigator.mediaDevices.dispatchEvent(new Event("devicechange"))`);
  await sleep(400);
  const devSnap = await snapshot();
  result.checks.deviceChangeReset = devSnap.errText.startsWith("[DEVICE_CHANGE]") && devSnap.errHidden === false
    && devSnap.state === "IDLE" && devSnap.btnStartDisabled === false && devSnap.btnStopDisabled === true;

  // 5. restart mic, then fire "ended" on the track -> AUDIO_CAPTURE reset
  const beforeSecond = micStarts();
  await evaluate(`document.getElementById("btnStart").click()`);
  await waitFor(async () => micStarts() > beforeSecond && (await evaluate(`!document.getElementById("btnStop").disabled`)), 60000, "mic restarted");
  await sleep(300);
  const fired = await evaluate(`(() => {
    const s = window.__testStream;
    if (!s || !s.getAudioTracks().length) return false;
    s.getAudioTracks()[0].dispatchEvent(new Event("ended"));
    return true;
  })()`);
  await sleep(400);
  const endedSnap = await snapshot();
  result.checks.trackEndedReset = fired === true && endedSnap.errText.startsWith("[AUDIO_CAPTURE]") && endedSnap.errHidden === false
    && endedSnap.state === "IDLE" && endedSnap.btnStartDisabled === false && endedSnap.btnStopDisabled === true;

  result.snapshots = {
    started1: { state: started1.state, errHidden: started1.errHidden, btnStartDisabled: started1.btnStartDisabled, btnStopDisabled: started1.btnStopDisabled },
    hidden: { state: hiddenSnap.state, errText: hiddenSnap.errText, errHidden: hiddenSnap.errHidden },
    resumed: { state: resumedSnap.state, errHidden: resumedSnap.errHidden },
    deviceChange: { state: devSnap.state, errText: devSnap.errText },
    trackEnded: { state: endedSnap.state, errText: endedSnap.errText },
  };
  result.logs = pickLogs(logStart, /\[mic\]|\[session\]|\[vad\] speech-start/).slice(0, 15);
  result.elapsedMs = Date.now() - t0;
  result.pass = Object.values(result.checks).every(Boolean);
  return result;
}

/* ---------------- process memory (RSS) probe ---------------- */

// SystemInfo.getProcessInfo returns no processes on this headless build, so the
// process tree is read from the OS: every chrome.exe whose command line carries
// this run's unique --user-data-dir token is part of this browser instance.
async function probeProcessMemory() {
  const token = userDir.split(/[\\/]/).pop();
  let rows = [];
  try {
    const script = [
      `$tok = '${token}'`,
      `Get-CimInstance Win32_Process -Filter "Name='chrome.exe'" | Where-Object { $_.CommandLine -like "*$tok*" } | ForEach-Object {`,
      `  $t = 'browser'`,
      `  if ($_.CommandLine -match '--type=([a-zA-Z-]+)') { $t = $Matches[1] }`,
      `  "$($_.ProcessId) $t $($_.WorkingSetSize)"`,
      `}`,
    ].join("; ");
    const out = execFileSync("powershell", ["-NoProfile", "-Command", script], { encoding: "utf8" });
    rows = out.trim().split(/\r?\n/).filter(Boolean).map((line) => {
      const [pid, type, wsBytes] = line.trim().split(/\s+/);
      return { pid: Number(pid), type, workingSetMB: +(Number(wsBytes) / 1048576).toFixed(1) };
    });
  } catch (e) { console.log("[rel] powershell process probe failed:", e.message); }
  const totalRssMB = +rows.reduce((a, r) => a + r.workingSetMB, 0).toFixed(1);
  const rendererRssMB = +rows.filter((r) => r.type === "renderer").reduce((a, r) => a + r.workingSetMB, 0).toFixed(1);
  let pageMem = null, wasmMB = null;
  try {
    pageMem = await evalJson(`JSON.stringify({
      usedJSHeapMB: +(performance.memory.usedJSHeapSize / 1048576).toFixed(2),
      totalJSHeapMB: +(performance.memory.totalJSHeapSize / 1048576).toFixed(2),
    })`);
  } catch {}
  return {
    method: "PowerShell Win32_Process (WorkingSetSize) filtered by this run's --user-data-dir token",
    processCount: rows.length,
    totalRssMB,
    rendererRssMB,
    processes: rows,
    pageJSHeap: pageMem,
    note: "Browser instance has both PoC engines loaded (Silero VAD + streaming sherpa-onnx zipformer, 512 MB WASM heap reserved); capture stopped, ASR worker resident. Headless Chrome, no other tabs.",
  };
}

/* ---------------- main ---------------- */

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
  if (!version) throw new Error("Chrome DevTools endpoint did not come up on port " + port);
  console.log("[rel] browser:", version.Browser, "— base:", BASE);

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
    } else if (m.method === "Runtime.consoleAPICalled") {
      const text = m.params.args.map((a) => a.value ?? a.description ?? "").join(" ");
      logs.push({ t: Date.now(), type: m.params.type, text });
      if (m.params.type === "error" || m.params.type === "warning") console.log(`[page:${m.params.type}]`, text.slice(0, 160));
    } else if (m.method === "Runtime.exceptionThrown") {
      const d = m.params.exceptionDetails;
      const text = (d.exception?.description || d.text || "");
      logs.push({ t: Date.now(), type: "exception", text });
      console.log("[page:exception]", text.replace(/\s+/g, " ").slice(0, 700));
    }
  });
  await send("Runtime.enable");
  await send("Page.enable");

  const out = {
    ranAt: new Date().toISOString(),
    environment: {
      browser: version.Browser,
      userAgent: version["User-Agent"],
      platform: process.platform,
      node: process.version,
      baseUrl: BASE,
      chromeFlags: ["--headless=new", "--enable-precise-memory-info", "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--autoplay-policy=no-user-gesture-required"],
      fixture: "samples/f_three.wav",
      baselineTexts: BASELINE,
    },
    faultScenarios: {},
    browserLimits: null,
    processMemory: null,
  };

  for (const fault of (process.env.REL_ONLY || "modelload,oom,timeout,crash").split(",")) {
    try {
      console.log(`[rel] scenario: fault=${fault}`);
      const r = await runFaultScenario(fault);
      out.faultScenarios[fault] = r;
      console.log(`[rel] fault=${fault} -> ${r.pass ? "PASS" : "FAIL"}`, JSON.stringify(r.checks));
    } catch (e) {
      out.faultScenarios[fault] = { fault, pass: false, error: e.message };
      console.log(`[rel] fault=${fault} -> ERROR:`, e.message);
    }
  }

  try {
    console.log("[rel] scenario: fake-mic browser limits");
    out.browserLimits = await runMicScenario();
    console.log(`[rel] browserLimits -> ${out.browserLimits.pass ? "PASS" : "FAIL"}`, JSON.stringify(out.browserLimits.checks));
  } catch (e) {
    out.browserLimits = { pass: false, error: e.message };
    console.log("[rel] browserLimits -> ERROR:", e.message);
  }

  try {
    out.processMemory = await probeProcessMemory();
    console.log(`[rel] process RSS: ${out.processMemory.totalRssMB} MB across ${out.processMemory.processCount} Chrome processes; JS heap`, JSON.stringify(out.processMemory.pageJSHeap));
  } catch (e) {
    out.processMemory = { error: e.message };
    console.log("[rel] processMemory -> ERROR:", e.message);
  }

  out.allPass = Object.values(out.faultScenarios).every((r) => r.pass) && !!out.browserLimits && out.browserLimits.pass === true;
  writeFileSync(outFile, JSON.stringify(out, null, 2));
  console.log("[rel] wrote", outFile, "allPass=" + out.allPass);
  await cleanup(out.allPass ? 0 : 1);
}

main().catch(async (e) => {
  console.error("[rel] ERROR:", e.message);
  await cleanup(1);
});
