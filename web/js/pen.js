// Nét bút đỏ vẽ tay: gạch lượn sóng, khoanh tròn, gạch chân, con dấu. Tất cả là SVG vẽ dần theo nét.
import { s } from "./ui.js";

export const calm = matchMedia("(prefers-reduced-motion: reduce)");

/** Số ngẫu nhiên cố định theo chuỗi, để cùng một từ luôn có cùng nét. */
export function seeded(text) {
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
  return () => {
    h = Math.imul(h ^ (h >>> 15), 2246822507);
    h = Math.imul(h ^ (h >>> 13), 3266489909);
    return ((h ^= h >>> 16) >>> 0) / 4294967296;
  };
}

const f = (v) => v.toFixed(1);

export function stroke(d, { fresh = true, delay = 0, time = 380, width = 2.2 } = {}) {
  const path = s("path", { d, class: "stroke", pathLength: 100, "stroke-width": width });
  if (fresh && !calm.matches) path.style.animation = `draw ${time}ms ${delay}ms ease-out backwards`;
  return path;
}

export function wave(x1, x2, y, rnd) {
  const step = 7;
  let d = `M${f(x1)} ${f(y)}`;
  let up = true;
  for (let x = x1; x < x2 - 2; x += step, up = !up) {
    const w = Math.min(step, x2 - x);
    d += `q${f(w / 2)} ${f((up ? -1 : 1) * (4 + rnd() * 2))} ${f(w)} ${f((rnd() - 0.5) * 1.2)}`;
  }
  return d;
}

/** Vòng khoanh hơi lệch, đi quá điểm đầu một chút như khoanh tay. */
export function loop({ x, y, w, h }, rnd) {
  const [cx, cy, rx, ry] = [x + w / 2, y + h / 2, w / 2 + 9, h / 2 + 3];
  const from = -2.3 + rnd() * 0.4;
  let d = "";
  const n = 30;
  const wobble = 0.03 + rnd() * 0.03;
  for (let i = 0; i <= n; i++) {
    const a = from + (i / n) * (2 * Math.PI + 0.75);
    const k = 1 + Math.sin(a * 2 + from) * wobble + (i / n) * 0.07;
    d += `${i ? "L" : "M"}${f(cx + Math.cos(a) * rx * k)} ${f(cy + Math.sin(a) * ry * k)}`;
  }
  return d;
}

export function line(x1, x2, y, rnd) {
  const m = (x1 + x2) / 2;
  return `M${f(x1)} ${f(y + rnd() * 2)}Q${f(m)} ${f(y - 3 - rnd() * 3)} ${f(x2)} ${f(y + rnd() * 3 - 2)}`;
}

/**
 * Gạch chân các <mark> trong bài và khoanh từ nặng nhất. Chỉ nét mới xuất hiện mới được vẽ dần,
 * nên gõ thêm chữ không làm cả bài nhấp nháy.
 */
export function correct(layer, sheet, marks, worst, seen) {
  const origin = sheet.getBoundingClientRect();
  layer.setAttribute("viewBox", `0 0 ${origin.width} ${origin.height}`);
  const now = new Set();
  const strokes = [];
  let order = 0;
  let lead = null;
  marks.forEach((mark, i) => {
    const key = `${mark.textContent}#${marks.slice(0, i).filter((m) => m.textContent === mark.textContent).length}${i === worst ? "o" : ""}`;
    now.add(key);
    const fresh = !seen.has(key);
    const rnd = seeded(key);
    const delay = fresh ? order++ * 140 : 0;
    const rects = [...mark.getClientRects()].filter((r) => r.width > 2);
    if (i === worst && rects.length === 1) {
      const r = rects[0];
      const mid = r.top - origin.top + r.height / 2;
      const d = loop({ x: r.left - origin.left, y: mid - 19, w: r.width, h: 40 }, rnd);
      strokes.push(stroke(d, { fresh, delay, time: 520 }));
      if (fresh) lead = { d, delay, time: 520 };
    } else {
      for (const r of rects) {
        const y = r.top - origin.top + r.height / 2 + 18;
        const d = wave(r.left - origin.left, r.right - origin.left, y, rnd);
        strokes.push(stroke(d, { fresh, delay }));
        if (fresh) lead ??= { d, delay, time: 380 };
      }
    }
  });
  layer.replaceChildren(...strokes);
  if (lead) follow(lead);
  return now;
}

let writing = null;
/** Cây bút đỏ chạy theo nét đang vẽ rồi nhấc lên. */
function follow({ d, delay, time }) {
  const pen = document.getElementById("pen-tip");
  if (calm.matches || !CSS.supports("offset-path", 'path("M0 0")')) return;
  writing?.cancel();
  pen.style.offsetPath = `path("${d}")`;
  writing = pen.animate([
    { offsetDistance: "0%", opacity: 0, translate: "26px -30px", offset: 0 },
    { offsetDistance: "0%", opacity: 1, translate: "0 0", offset: 0.16 },
    { offsetDistance: "100%", opacity: 1, translate: "0 0", offset: 0.74 },
    { offsetDistance: "100%", opacity: 0, translate: "34px -38px", offset: 1 },
  ], { duration: time / 0.58, delay: Math.max(0, delay - (time / 0.58) * 0.16), easing: "linear" });
}

/** Nét gạch dưới tiêu đề, vẽ khi tiêu đề vào khung nhìn. */
export function underline(heading) {
  const rnd = seeded(heading.textContent);
  const svg = s("svg", { class: "swash", viewBox: "0 0 190 14", "aria-hidden": "true" },
    stroke(`${line(2, 184, 6, rnd)}Q${f(120)} ${f(9 + rnd() * 2)} ${f(60 + rnd() * 30)} ${f(11 + rnd() * 2)}`, { time: 700, width: 2.6 }));
  heading.append(svg);
}

const PETAL = "M0 0C-13 -9 -12 -27 0 -30C12 -27 13 -9 0 0Z";

/** Hai con dấu của lớp học: phiếu bé ngoan cho bài sạch, mời phụ huynh cho bài quá tệ. */
export function stamp(kind) {
  if (kind === "good")
    return s("svg", { viewBox: "0 0 150 112", class: "stamp good", role: "img", "aria-label": "Phiếu bé ngoan" },
      s("g", { transform: "translate(75 42)" },
        ...[0, 72, 144, 216, 288].map((a) => s("path", { d: PETAL, transform: `rotate(${a})`, class: "petal" })),
        s("circle", { r: 8.5, class: "heart" })),
      s("text", { x: 75, y: 98, "text-anchor": "middle" }, "Bé ngoan"));
  return s("svg", { viewBox: "0 0 204 84", class: "stamp bad", role: "img", "aria-label": "Mời phụ huynh" },
    s("rect", { x: 4, y: 4, width: 196, height: 76, rx: 5, "stroke-width": 4 }),
    s("rect", { x: 11, y: 11, width: 182, height: 62, rx: 2, "stroke-width": 1.5 }),
    s("text", { x: 102, y: 51, "text-anchor": "middle" }, "Mời phụ huynh"));
}
