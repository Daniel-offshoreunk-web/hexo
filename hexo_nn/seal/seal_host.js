#!/usr/bin/env node
/**
 * JSON-lines host for the HeXO SealBot worker (botWorker-CkQj6wnM.js).
 *
 * Protocol (one JSON object per line on stdin, one response per line on stdout):
 *   {"cmd":"ping"} -> {"ok":true,"displayName":"SealBot"}
 *   {"cmd":"init"} -> {"ok":true,"displayName":"SealBot","capabilities":{...}}
 *   {"cmd":"suggestTurn","state":{...},"timeLimit":0.3} -> {"ok":true,"moves":[[q,r],...], ...}
 *   {"cmd":"shutdown"} -> exits
 */

const { Worker } = require("worker_threads");
const path = require("path");

const ROOT = path.resolve(__dirname, "../..");
const WORKER_PATH = path.join(__dirname, "botWorker_node.js");

let worker = null;
let initialized = false;
let nextId = 1;
const pending = new Map();

function sendWorker(msg) {
  return new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    worker.postMessage({ ...msg, id });
  });
}

function startWorker() {
  worker = new Worker(WORKER_PATH);
  worker.on("message", (msg) => {
    const p = pending.get(msg.id);
    if (!p) return;
    pending.delete(msg.id);
    if (msg.type === "error") {
      p.reject(new Error(msg.message || "Seal worker error"));
    } else {
      p.resolve(msg);
    }
  });
  worker.on("error", (err) => {
    for (const p of pending.values()) p.reject(err);
    pending.clear();
  });
}

async function ensureInit() {
  if (!worker) startWorker();
  if (initialized) return { displayName: "SealBot" };
  const ready = await sendWorker({ type: "init", engine: "seal" });
  initialized = true;
  return ready;
}

function movesFromResult(result) {
  if (!result || result.status !== "provide") {
    throw new Error(result?.message || "SealBot did not provide a move");
  }
  const moves = [];
  for (const s of result.suggestion || []) {
    if (s && Number.isFinite(s.x) && Number.isFinite(s.y)) {
      moves.push([s.x, s.y]);
    }
  }
  return moves;
}

async function handleLine(line) {
  const req = JSON.parse(line);
  if (req.cmd === "ping" || req.cmd === "init") {
    const ready = await ensureInit();
    return {
      ok: true,
      displayName: ready.displayName,
      capabilities: ready.capabilities,
    };
  }
  if (req.cmd === "suggestTurn") {
    await ensureInit();
    const resp = await sendWorker({
      type: "suggestTurn",
      parameters: [req.state, req.timeLimit ?? 0.3],
    });
    const result = resp.result;
    const moves = movesFromResult(result);
    return {
      ok: true,
      moves,
      metadata: result.metadata || {},
    };
  }
  if (req.cmd === "shutdown") {
    if (worker) {
      await worker.terminate();
      worker = null;
      initialized = false;
    }
    return { ok: true };
  }
  throw new Error(`Unknown cmd: ${req.cmd}`);
}

async function main() {
  const rl = require("readline").createInterface({
    input: process.stdin,
    crlfDelay: Infinity,
  });
  for await (const line of rl) {
    if (!line.trim()) continue;
    try {
      const out = await handleLine(line);
      process.stdout.write(JSON.stringify(out) + "\n");
      if (line.includes('"shutdown"')) process.exit(0);
    } catch (e) {
      process.stdout.write(
        JSON.stringify({ ok: false, error: String(e.message || e) }) + "\n"
      );
    }
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
