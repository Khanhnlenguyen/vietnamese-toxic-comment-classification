// Chạy mô hình ở luồng riêng để trang không khựng khi chấm hàng nghìn câu hay thử nhiều phương án.
import { evasions, influence, polish } from "./lab.js";
import { ToxicClassifier } from "./model.js";

let model = null;
const slim = (r) => ({ text: r.text, label: r.label, toxicity: r.toxicity, masked: r.masked, probabilities: r.probabilities,
  words: r.tokens.filter((t) => t.flagged && /[\p{L}\p{N}]/u.test(t.text)).map((t) => t.text) });

const JOBS = {
  influence: (text) => influence(model, text),
  evasions: (text) => {
    const { base, rows } = evasions(model, text);
    return { base: slim(base), rows };
  },
  polish: (text) => {
    const r = polish(model, text);
    return { ...r, before: slim(r.before), after: slim(r.after) };
  },
  many: (texts, tell) => {
    let last = performance.now();
    return texts.map((t, i) => {
      if (performance.now() - last > 60) {
        last = performance.now();
        tell(i);
      }
      return slim(model.predict(t));
    });
  },
};

onmessage = ({ data }) => {
  if (data.init) {
    model = new ToxicClassifier(data.init.meta, data.init.buffer);
    return;
  }
  const { id, job, input } = data;
  try {
    postMessage({ id, result: JOBS[job](input, (progress) => postMessage({ id, progress })) });
  } catch (error) {
    postMessage({ id, error: String(error) });
  }
};
