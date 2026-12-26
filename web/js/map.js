// Bản đồ bình luận: mỗi chấm là một câu, nằm gần các câu mà mô hình thấy giống nhau.
import { calm } from "./pen.js";
import { NAME, ORDER, h, legend, num } from "./ui.js";

const by = (id) => document.getElementById(id);
const LABELS = ["clean", "offensive", "hate_speech", "spam"];
const bytes = (b64) => new Int8Array(Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)).buffer);

export function chart(map, model, input) {
  const box = by("map");
  const canvas = h("canvas", { role: "img", "aria-label": `Bản đồ ${num(map.points.length)} bình luận, tô màu theo nhãn mô hình đoán` });
  const tip = h("div.map-tip", { hidden: "" });
  box.append(canvas, tip);
  const g = canvas.getContext("2d");
  const points = map.points.map(([x, y, label, text]) => ({ x, y, label, text }));
  const [basis, feats, dim] = [bytes(map.basis), bytes(map.features), map.dim];
  const size = map.mean.length;
  let start = null;
  let pin = null;
  let hover = null;
  let raf = 0;
  let W, H, colors;

  function layout() {
    const r = box.getBoundingClientRect();
    [W, H] = [r.width, r.height];
    const k = Math.min(devicePixelRatio || 1, 2);
    canvas.width = W * k;
    canvas.height = H * k;
    g.setTransform(k, 0, 0, k, 0, 0);
    const css = getComputedStyle(document.documentElement);
    colors = Object.fromEntries(["text", "page", ...LABELS].map((c) => [c, css.getPropertyValue(`--${c}`).trim()]));
  }
  const side = () => Math.max(20, W * 0.05);
  const px = (p) => side() + p.x * (W - 2 * side());
  const py = (p) => 34 + p.y * (H - 68);
  const ease = (t) => 1 - (1 - t) ** 3;

  function paint(now = performance.now()) {
    raf = 0;
    g.clearRect(0, 0, W, H);
    // Các chấm rơi từ một chồng bài ở giữa ra đúng chỗ của mình.
    const t = start === null ? 0 : calm.matches ? 1 : Math.max(0, Math.min(1, (now - start) / 1400));
    const radius = W < 600 ? 3.2 : 5;
    points.forEach((p, i) => {
      const local = ease(Math.max(0, Math.min(1, t * 1.5 - (i % 97) / 194)));
      const x = W / 2 + (px(p) - W / 2) * local;
      const y = H / 2 + (py(p) - H / 2) * local;
      g.globalAlpha = (pin ? (pin.near.has(i) ? 1 : 0.3) : 0.85) * Math.min(1, local * 2);
      g.fillStyle = colors[LABELS[p.label]];
      g.beginPath();
      g.arc(x, y, pin?.near.has(i) ? radius + 2 : radius, 0, 7);
      g.fill();
    });
    g.globalAlpha = 1;
    let moving = t < 1;
    if (hover !== null) {
      g.strokeStyle = colors.text;
      g.lineWidth = 2.5;
      g.beginPath();
      g.arc(px(points[hover]), py(points[hover]), radius + 4, 0, 7);
      g.stroke();
    }
    if (pin && t === 1) {
      const [x, y] = [px(pin), py(pin)];
      g.strokeStyle = colors.text;
      g.lineWidth = 1.5;
      for (const i of pin.near) g.beginPath(), g.moveTo(x, y), g.lineTo(px(points[i]), py(points[i])), g.stroke();
      const age = calm.matches ? 1 : Math.max(0, Math.min(1, (now - pin.at) / 900));
      if (age < 1) {
        moving = true;
        g.globalAlpha = 1 - age;
        g.lineWidth = 2.5;
        g.beginPath();
        g.arc(x, y, 8 + age * 46, 0, 7);
        g.stroke();
        g.globalAlpha = 1;
      }
      g.fillStyle = colors.text;
      g.strokeStyle = colors.page;
      g.lineWidth = 3;
      g.beginPath();
      g.arc(x, y, 11, 0, 7);
      g.fill();
      g.stroke();
    }
    if (moving) raf = requestAnimationFrame(paint);
  }
  const redraw = () => (raf ||= requestAnimationFrame(paint));

  /** Đặt một câu mới vào giữa các câu gần nó nhất trong không gian đặc trưng. */
  function place(text) {
    const r = text.trim() ? model.predict(text) : null;
    if (!r?.features) {
      pin = null;
      by("near").replaceChildren();
      return redraw();
    }
    const z = new Float32Array(dim);
    for (let d = 0; d < dim; d++) {
      let v = 0;
      for (let i = 0; i < size; i++) v += (r.features[i] - map.mean[i]) * basis[i * dim + d];
      z[d] = v * map.basis_scale[d];
    }
    const zn = Math.hypot(...z) || 1;
    const near = points.map((_, i) => {
      let v = 0;
      for (let d = 0; d < dim; d++) v += z[d] * feats[i * dim + d] * map.feature_scale[d];
      return [v / (zn * map.norms[i]), i];
    }).sort((a, b) => b[0] - a[0]).slice(0, 5);
    const w = near.map(([v]) => Math.exp((v - near[0][0]) * 12));
    const sum = w.reduce((a, b) => a + b);
    const at = (k) => near.reduce((a, [, i], j) => a + points[i][k] * w[j], 0) / sum;
    pin = { x: at("x"), y: at("y"), near: new Set(near.map(([, i]) => i)), at: performance.now() };
    by("near").replaceChildren(h("p.cap", {}, `Mô hình thấy câu này ${NAME[r.label].toLowerCase()}, gần nhất với:`),
      h("ol", {}, ...near.map(([, i]) => h("li", {}, h("span.dot", { style: `background:var(--${LABELS[points[i].label]})` }), model.predict(points[i].text).masked))));
    redraw();
  }

  canvas.addEventListener("pointermove", (e) => {
    const r = canvas.getBoundingClientRect();
    const [mx, my] = [e.clientX - r.left, e.clientY - r.top];
    let best = null;
    let gap = 16 ** 2;
    points.forEach((p, i) => {
      const d = (px(p) - mx) ** 2 + (py(p) - my) ** 2;
      if (d < gap) [gap, best] = [d, i];
    });
    if (best === hover) return;
    hover = best;
    tip.hidden = best === null;
    if (best !== null) {
      const p = points[best];
      tip.replaceChildren(h("b", {}, NAME[LABELS[p.label]]), h("br"), model.predict(p.text).masked);
      tip.style.left = `${Math.min(Math.max(8, px(p) - 130), W - 268)}px`;
      tip.style.top = py(p) > H / 2 ? "auto" : `${py(p) + 16}px`;
      tip.style.bottom = py(p) > H / 2 ? `${H - py(p) + 16}px` : "auto";
    }
    redraw();
  });
  canvas.addEventListener("pointerleave", () => ((hover = null), (tip.hidden = true), redraw()));

  const field = by("map-input");
  let wait = 0;
  field.addEventListener("input", () => (clearTimeout(wait), (wait = setTimeout(() => place(field.value), 250))));
  by("map-legend").append(legend(ORDER.map((l) => [l, NAME[l]])));
  layout();
  new ResizeObserver(() => (layout(), redraw())).observe(box);
  new MutationObserver(() => (layout(), redraw())).observe(document.documentElement, { attributeFilter: ["data-theme"] });
  new IntersectionObserver(([e], o) => {
    if (!e.isIntersecting) return;
    o.disconnect();
    start = performance.now();
    redraw();
    setTimeout(() => {
      if (!field.value) field.value = input.value.slice(0, 200);
      place(field.value);
    }, calm.matches ? 0 : 1500);
  }, { threshold: 0.35 }).observe(box);
}
