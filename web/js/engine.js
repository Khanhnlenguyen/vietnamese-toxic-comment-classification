// Tải mô hình một lần, dùng cho cả luồng chính (chấm khi đang gõ) và Web Worker (việc nặng).
import { ToxicClassifier } from "./model.js";

let worker = null;
let next = 0;
const waiting = new Map();

export async function start(onProgress) {
  const model = await ToxicClassifier.load("model/", onProgress);
  // Chạy nháp vài lượt để trình duyệt biên dịch xong vòng lặp trước khi người dùng gõ.
  for (let i = 0; i < 4; i++) model.predict("App này ổn, học mỗi ngày mà không thấy chán, chỉ mong bớt quảng cáo.");
  worker = new Worker(new URL("worker.js", import.meta.url), { type: "module" });
  worker.postMessage({ init: { meta: model.meta, buffer: model.buffer } });
  worker.onmessage = ({ data }) => {
    const job = waiting.get(data.id);
    if (!job) return;
    if (data.progress !== undefined) return job.onProgress?.(data.progress);
    waiting.delete(data.id);
    if (data.error) job.fail(new Error(data.error));
    else job.done(data.result);
  };
  worker.onerror = (e) => {
    for (const job of waiting.values()) job.fail(new Error(e.message));
    waiting.clear();
  };
  return model;
}

/** Giao việc cho worker: ask("many", [...], (đã_xong) => ...) */
export function ask(job, input, onProgress) {
  return new Promise((done, fail) => {
    const id = next++;
    waiting.set(id, { done, fail, onProgress });
    worker.postMessage({ id, job, input });
  });
}
