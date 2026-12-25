// Runs the model away from the page, so the page never freezes while it thinks.

import * as ort from "./runtime/ort.wasm.min.mjs";

ort.env.wasm.wasmPaths = new URL("./runtime/", import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const FILES = { model: ["model/breeds.onnx", 33.9e6], runtime: ["runtime/ort-wasm-simd-threaded.wasm", 14.9e6] };
let session;

/** Downloads both files and reports how far along they are together. */
async function download() {
  const got = { model: 0, runtime: 0 };
  const total = FILES.model[1] + FILES.runtime[1];
  const one = async (name) => {
    const reply = await fetch(new URL(FILES[name][0], import.meta.url));
    if (!reply.ok) throw new Error(`${reply.status} for ${FILES[name][0]}`);
    const reader = reply.body.getReader();
    const parts = [];
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      got[name] += value.length;
      postMessage({ type: "progress", share: Math.min(1, (got.model + got.runtime) / total) });
    }
    return new Uint8Array(await new Blob(parts).arrayBuffer());
  };
  return Promise.all([one("model"), one("runtime")]);
}

async function start() {
  const [model, runtime] = await download();
  ort.env.wasm.wasmBinary = runtime;
  return ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
}

onmessage = async ({ data }) => {
  try {
    session ??= start();
    const ready = await session;
    if (data.type === "warm") return postMessage({ type: "ready" });
    const { scores, maps } = await ready.run({ photo: new ort.Tensor("uint8", data.pixels, [1, 224, 224, 3]) });
    postMessage({ type: "answer", id: data.id, scores: scores.data, maps: maps.data });
  } catch (error) {
    session = undefined; // so that the next photo tries the download again
    postMessage({ type: "failed", id: data.id, message: String(error) });
  }
};
