/**
 * Node worker_threads entry: polyfill Web Worker APIs, then load botWorker bundle.
 */
const { parentPort } = require("worker_threads");
const fs = require("fs");
const path = require("path");
const { pathToFileURL } = require("url");

const ROOT = path.resolve(__dirname, "../..");
const BUNDLE = path.join(ROOT, "botWorker-CkQj6wnM.js");

globalThis.addEventListener = (type, handler) => {
  if (type === "message") {
    parentPort.on("message", (data) => handler({ data }));
  }
};
globalThis.postMessage = (msg) => parentPort.postMessage(msg);
globalThis.self = globalThis;
globalThis.WorkerGlobalScope = true;
// createRequire + wasm locateFile resolve relative to this module URL
globalThis.location = { href: pathToFileURL(BUNDLE).href };
// SealBot logs moves to stdout via console.log — keep worker IPC clean.
globalThis.console = { ...console, log: () => {}, warn: console.warn, error: console.error };

let code = fs.readFileSync(BUNDLE, "utf8");
// Inject Node createRequire into the bundle's empty stub module (Rs).
code = code.replace(
  "var Rs=o(((e,t)=>{t.exports={}}));",
  "var Rs=o(((e,t)=>{t.exports={createRequire:require('node:module').createRequire};}));"
);
code = code.replace(
  "async function Vs(){return new Bs(await zs())}",
  `async function Vs(){return new Bs(await zs({locateFile:(f)=>require("path").join(${JSON.stringify(ROOT)},f)}))}`
);
eval(code);
