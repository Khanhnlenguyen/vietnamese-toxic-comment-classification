// Tìm các đoạn chữ trên trang, nhờ mô hình chấm rồi làm mờ phần độc hại. Bấm vào chỗ mờ để xem.
(() => {
  if (window.__chamBinhLuan) return window.__chamBinhLuan.rescan();

  const SKIP = "script, style, noscript, textarea, input, select, code, pre, svg, [contenteditable=''], [contenteditable='true'], .cbl-blur";
  // Có dấu tiếng Việt, hoặc đủ ngắn gọn để có thể là câu không dấu; bỏ qua nút bấm, con số, đường dẫn.
  const READABLE = /\p{L}{2,}/u;
  const BATCH = 60;
  let settings = { enabled: true, strict: 50 };
  let queue = new Set();
  let timer = 0;
  let count = 0;

  /** Khối chữ là phần tử có nút văn bản trực tiếp; các thẻ in đậm, emoji bên trong được gộp chung. */
  function blocks(root) {
    const found = new Set();
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      if (!READABLE.test(node.data)) continue;
      const parent = node.parentElement;
      if (!parent || parent.closest(SKIP)) continue;
      const block = parent.closest("p, li, yt-attributed-string, yt-formatted-string, [dir='auto'], div, td, h1, h2, h3") ?? parent;
      found.add(block);
    }
    // Chỉ giữ khối trong cùng, để một câu không bị chấm hai lần.
    return [...found].filter((b) => ![...found].some((o) => o !== b && b.contains(o)) || [...b.childNodes].some((n) => n.nodeType === 3 && READABLE.test(n.data)));
  }

  /** Các nút văn bản thuộc riêng khối này (không tính khối con), cùng vị trí trong chuỗi ghép. */
  function read(block) {
    const parts = [];
    let text = "";
    const walker = document.createTreeWalker(block, NodeFilter.SHOW_TEXT);
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      if (node.parentElement.closest(SKIP)) continue;
      const own = node.parentElement.closest("p, li, yt-attributed-string, yt-formatted-string, [dir='auto'], div, td, h1, h2, h3");
      if (own && own !== block && block.contains(own)) continue;
      parts.push({ node, start: text.length });
      text += node.data;
    }
    return { parts, text };
  }

  function blur(parts, [from, to]) {
    let made = 0;
    for (const { node, start } of parts) {
      const end = start + node.data.length;
      if (end <= from || start >= to || !node.isConnected) continue;
      const range = document.createRange();
      range.setStart(node, Math.max(0, from - start));
      range.setEnd(node, Math.min(node.data.length, to - start));
      const cover = document.createElement("span");
      cover.className = "cbl-blur";
      cover.title = "Lời độc hại đã được làm mờ. Bấm để xem.";
      range.surroundContents(cover);
      made++;
    }
    return made;
  }

  async function flush() {
    timer = 0;
    const list = [...queue].filter((b) => b.isConnected).slice(0, BATCH);
    for (const b of list) queue.delete(b);
    if (!queue.size) queue = new Set();
    const jobs = list.map((block) => ({ block, ...read(block) }))
      .filter((j) => j.text.length <= 3000 && j.text.trim().length > 1 && j.block.__cbl !== j.text && j.text === j.text.normalize("NFC"));
    if (jobs.length) {
      let answers;
      try {
        answers = await chrome.runtime.sendMessage({ type: "check", texts: jobs.map((j) => j.text) });
      } catch {
        return stop(); // tiện ích vừa được cập nhật hoặc tắt
      }
      if (Array.isArray(answers)) jobs.forEach((job, i) => {
        const { toxicity, spans } = answers[i];
        job.block.__cbl = job.text;
        const limit = 1 - settings.strict / 100;
        if (toxicity < limit && !spans.length) return;
        // Vượt ngưỡng nghiêm thì làm mờ cả câu, còn lại chỉ làm mờ từng cụm.
        const targets = settings.whole && toxicity >= limit ? [[0, job.text.length]] : spans;
        for (const span of [...targets].reverse()) if (blur(job.parts, span)) count++;
      });
      chrome.runtime.sendMessage({ type: "count", count }).catch(() => {});
    }
    if (queue.size) schedule(0);
  }
  const schedule = (wait = 250) => (timer ||= setTimeout(flush, wait));

  const visible = new IntersectionObserver((entries) => {
    for (const e of entries) if (e.isIntersecting) (visible.unobserve(e.target), queue.add(e.target), schedule());
  }, { rootMargin: "400px" });
  const scan = (root) => blocks(root).forEach((b) => visible.observe(b));

  const watcher = new MutationObserver((changes) => {
    for (const c of changes) {
      if (c.type === "characterData") {
        const b = c.target.parentElement;
        if (b && !b.closest(SKIP)) scan(b);
        continue;
      }
      for (const n of c.addedNodes) if (n.nodeType === 1 && !n.classList.contains("cbl-blur")) scan(n);
    }
  });

  addEventListener("click", (e) => {
    const cover = e.target.closest?.(".cbl-blur:not(.cbl-open)");
    if (!cover) return;
    e.preventDefault();
    e.stopPropagation();
    cover.classList.add("cbl-open");
    cover.removeAttribute("title");
  }, true);

  function clear() {
    for (const cover of document.querySelectorAll(".cbl-blur")) {
      const parent = cover.parentNode;
      cover.replaceWith(...cover.childNodes);
      parent.normalize();
    }
    for (const b of document.querySelectorAll("*")) if (b.__cbl) delete b.__cbl;
    count = 0;
    chrome.runtime.sendMessage({ type: "count", count }).catch(() => {});
  }

  function begin() {
    scan(document.body);
    watcher.observe(document.body, { childList: true, subtree: true, characterData: true });
  }
  function stop() {
    watcher.disconnect();
    visible.disconnect();
    queue.clear();
  }

  async function load() {
    settings = { enabled: true, strict: 50, whole: false, ...(await chrome.storage.local.get(["enabled", "strict", "whole"])) };
  }
  window.__chamBinhLuan = { rescan: () => (stop(), clear(), settings.enabled && begin()) };
  chrome.storage.onChanged.addListener(async () => {
    await load();
    window.__chamBinhLuan.rescan();
  });
  load().then(() => settings.enabled && begin());
})();
