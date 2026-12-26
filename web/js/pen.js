// Con dấu của lớp học và cờ tắt hiệu ứng cho người không thích chuyển động.
import { s } from "./ui.js";

export const calm = matchMedia("(prefers-reduced-motion: reduce)");

const PETAL = "M0 0C-13 -9 -12 -27 0 -30C12 -27 13 -9 0 0Z";

/** Phiếu bé ngoan cho bài sạch, mời phụ huynh cho bài quá tệ. */
export function stamp(kind) {
  if (kind === "good")
    return s("svg", { viewBox: "0 0 150 112", class: "stamp good", role: "img", "aria-label": "Phiếu bé ngoan" },
      s("g", { transform: "translate(75 42)" },
        ...[0, 72, 144, 216, 288].map((a) => s("path", { d: PETAL, transform: `rotate(${a})`, class: "petal" })),
        s("circle", { r: 8.5, class: "heart" })),
      s("text", { x: 75, y: 100, "text-anchor": "middle" }, "Bé ngoan"));
  return s("svg", { viewBox: "0 0 204 76", class: "stamp bad", role: "img", "aria-label": "Mời phụ huynh" },
    s("rect", { x: 4, y: 4, width: 196, height: 68, rx: 8, "stroke-width": 5 }),
    s("text", { x: 102, y: 48, "text-anchor": "middle" }, "Mời phụ huynh"));
}
