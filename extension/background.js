// Giữ mô hình ở service worker; các trang chỉ gửi chữ vào và nhận lại vị trí cần làm mờ.
import { ToxicClassifier } from "./lib/model.js";

let loading = null;
async function classifier() {
  loading ??= (async () => {
    const [meta, buffer] = await Promise.all([
      fetch(chrome.runtime.getURL("model/model.json")).then((r) => r.json()),
      fetch(chrome.runtime.getURL("model/model.bin")).then((r) => r.arrayBuffer()),
    ]);
    return new ToxicClassifier(meta, buffer);
  })();
  return loading;
}

/** Gộp các token bị gạch liền nhau thành đoạn [đầu, cuối) trên văn bản đã chuẩn NFC. */
function spans(r) {
  const out = [];
  for (const t of r.tokens) {
    if (!t.flagged || !/[\p{L}\p{N}]/u.test(t.text)) continue;
    const last = out.at(-1);
    if (last && t.start <= last[1] + 1) last[1] = Math.max(last[1], t.end);
    else out.push([t.start, t.end]);
  }
  return out;
}

chrome.runtime.onMessage.addListener((message, sender, reply) => {
  if (message.type === "check") {
    classifier().then((model) => reply(message.texts.map((text) => {
      const r = model.predict(text);
      return { toxicity: r.toxicity, spans: spans(r) };
    })), (error) => reply({ error: String(error) }));
    return true; // trả lời bất đồng bộ
  }
  if (message.type === "count" && sender.tab) {
    chrome.action.setBadgeBackgroundColor({ color: "#c8232c", tabId: sender.tab.id });
    chrome.action.setBadgeText({ text: message.count ? String(message.count) : "", tabId: sender.tab.id });
  }
  return false;
});
