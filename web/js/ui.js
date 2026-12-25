// Tên nhãn, định dạng số và chú thích khi rê chuột, dùng chung cho cả trang.
export const ORDER = ["clean", "spam", "offensive", "hate_speech"];
export const NAME = { clean: "Sạch", spam: "Spam", offensive: "Xúc phạm", hate_speech: "Thù ghét" };

const nf = (d) => new Intl.NumberFormat("vi-VN", { minimumFractionDigits: d, maximumFractionDigits: d });
const cached = [0, 1, 2, 3].map(nf);
export const num = (v, d = 0) => cached[d].format(v);
export const pct = (v, d = 0) => `${cached[d].format(v * 100)}%`;

/** Tạo phần tử: h("p.note", {title: "..."}, "chữ", nút_con) */
export function h(spec, props = {}, ...children) {
  const [tag, ...classes] = spec.split(".");
  const node = document.createElement(tag || "div");
  if (classes.length) node.className = classes.join(" ");
  for (const [k, v] of Object.entries(props)) {
    if (k === "style") node.style.cssText = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined) node.setAttribute(k, v);
  }
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

const SVG = "http://www.w3.org/2000/svg";
export function s(tag, attrs = {}, ...children) {
  const node = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...children);
  return node;
}

const tip = document.getElementById("tip");
/** Gắn chú thích cho một dấu trên biểu đồ; dùng được cả chuột lẫn bàn phím. */
export function hint(node, text) {
  node.setAttribute("tabindex", "0");
  node.setAttribute("role", "img");
  node.setAttribute("aria-label", text.replaceAll("\n", ", "));
  const show = () => {
    tip.textContent = text;
    tip.hidden = false;
    const r = node.getBoundingClientRect();
    const t = tip.getBoundingClientRect();
    const x = Math.min(Math.max(8, r.left + r.width / 2 - t.width / 2), innerWidth - t.width - 8);
    tip.style.left = `${x}px`;
    tip.style.top = `${r.top - t.height - 8 < 8 ? r.bottom + 8 : r.top - t.height - 8}px`;
  };
  const hide = () => (tip.hidden = true);
  node.addEventListener("pointerenter", show);
  node.addEventListener("pointerleave", hide);
  node.addEventListener("focus", show);
  node.addEventListener("blur", hide);
  return node;
}
addEventListener("scroll", () => (tip.hidden = true), { passive: true });

export const dot = (label) => h("span.dot", { style: `background:var(--${label})` });
export const legend = (items) =>
  h("div.legend", {}, ...items.map(([color, text, round]) =>
    h("span", {}, h(round ? "i.round" : "i", { style: `background:var(--${color})` }), text)));

export function table(headers, rows, caption = "Xem dạng bảng") {
  const cell = (tag, v, i) => h(i ? `${tag}.num` : tag, {}, v);
  return h("details", {}, h("summary", {}, caption),
    h("div.scroll", {}, h("table", {},
      h("thead", {}, h("tr", {}, ...headers.map((v, i) => cell("th", v, i)))),
      h("tbody", {}, ...rows.map((r) => h("tr", {}, ...r.map((v, i) => cell("td", v, i))))))));
}

/** Xáo trộn Fisher–Yates, trả về mảng mới. */
export function shuffle(list) {
  const a = [...list];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}
