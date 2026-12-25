// Sao đỏ trực lớp: bình luận chạy như phòng livestream, mô hình duyệt theo độ nghiêm người xem chọn.
import { calm } from "./pen.js";
import { h, num, pct, s, shuffle, table } from "./ui.js";

const by = (id) => document.getElementById(id);
const WORDS = [[25, "Dễ tính"], [45, "Hơi dễ"], [60, "Vừa phải"], [80, "Nghiêm"], [101, "Rất nghiêm"]];

export function duty(lines, curve, model) {
  const slider = by("strict");
  const feed = by("feed");
  const button = by("feed-toggle");
  const tally = { seen: 0, pass: 0, mask: 0, hide: 0 };
  // Một nửa là câu có vấn đề, để người xem kịp thấy mô hình ra tay.
  const [rough, fine] = [[], []];
  for (const t of lines) (model.predict(t).toxicity > 0.35 ? rough : fine).push(t);
  const mix = [...rough, ...shuffle(fine).slice(0, rough.length)];
  let order = [];
  let timer = 0;
  let visible = false;
  let paused = calm.matches;

  const threshold = () => 1 - slider.value / 100;

  function post() {
    if (!order.length) order = shuffle(mix);
    const r = model.predict(order.pop());
    const action = r.toxicity >= threshold() ? "hide" : r.tokens.some((t) => t.flagged) && r.masked !== r.text ? "mask" : "pass";
    tally.seen++;
    tally[action]++;
    const item = h(`li.${action}`, {},
      h("span.said", {}, action === "pass" ? r.text : r.masked),
      h("span.ruling", {}, { pass: "Cho qua", mask: "Che từ", hide: "Ẩn" }[action]));
    feed.append(item);
    while (feed.children.length > 9) feed.firstChild.remove();
    by("tally").replaceChildren(...[["Đã duyệt", tally.seen], ["Cho qua", tally.pass], ["Che từ", tally.mask], ["Ẩn", tally.hide]].map(([k, v]) =>
      h("div", {}, h("dt", {}, k), h("dd", {}, num(v)))));
  }

  function run() {
    clearInterval(timer);
    if (visible && !paused) timer = setInterval(post, 1100);
    button.textContent = paused ? "Trực tiếp" : "Tạm nghỉ";
  }
  button.addEventListener("click", () => ((paused = !paused), run()));
  new IntersectionObserver(([e]) => ((visible = e.isIntersecting), run()), { threshold: 0.2 }).observe(feed);
  document.addEventListener("visibilitychange", () => (document.hidden ? clearInterval(timer) : run()));

  // Đường cong bắt được / chặn nhầm đo trên ViHSD test, nhãn do người gán, tỷ lệ độc hại tự nhiên.
  const [W, H, L, R, T, B] = innerWidth < 760 ? [330, 230, 46, 8, 12, 36] : [560, 270, 46, 16, 14, 40];
  const x = (v) => L + v * (W - L - R);
  const y = (v) => T + (1 - v) * (H - T - B);
  const path = (key) => curve.points.map((p, i) => `${i ? "L" : "M"}${x(1 - p.t).toFixed(1)} ${y(p[key]).toFixed(1)}`).join("");
  const cursor = s("line", { y1: T, y2: H - B, stroke: "var(--muted)", "stroke-dasharray": "4 4" });
  const dots = ["caught", "wrong"].map((k) => s("circle", { r: 7, fill: `var(--${k === "caught" ? "clean" : "pen"})`, stroke: "var(--paper)", "stroke-width": 2 }));
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Tỷ lệ bắt được và tỷ lệ chặn nhầm theo độ nghiêm" },
    ...[0, 0.25, 0.5, 0.75, 1].flatMap((v) => [
      s("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: "var(--line)" }),
      s("text", { x: L - 8, y: y(v) + 5, "text-anchor": "end", class: "m" }, pct(v))]),
    s("text", { x: L, y: H - 12, class: "m" }, "Dễ tính"), s("text", { x: W - R, y: H - 12, class: "m", "text-anchor": "end" }, "Rất nghiêm"),
    s("path", { d: path("caught"), fill: "none", stroke: "var(--clean)", "stroke-width": 2.5 }),
    s("path", { d: path("wrong"), fill: "none", stroke: "var(--pen)", "stroke-width": 2.5 }),
    cursor, ...dots,
  );
  by("strict-chart").append(svg);
  by("strict-table").append(table(["Độ nghiêm", "Bắt được", "Chặn nhầm"], curve.points.filter((_, i) => i % 2 === 0).map((p) => [num(100 * (1 - p.t)), pct(p.caught), pct(p.wrong, 1)])));

  function update() {
    const t = threshold();
    const p = curve.points.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a));
    by("strict-word").textContent = WORDS.find(([limit]) => slider.value < limit)[1];
    slider.setAttribute("aria-valuetext", by("strict-word").textContent);
    for (const a of ["x1", "x2"]) cursor.setAttribute(a, x(1 - t));
    dots.forEach((c, i) => (c.setAttribute("cx", x(1 - p.t)), c.setAttribute("cy", y(p[i ? "wrong" : "caught"]))));
    const toxic = Math.round(curve.rate * 1000);
    by("strict-text").replaceChildren(
      `Cứ 1.000 bình luận mạng xã hội thì khoảng ${num(toxic)} câu độc hại. Ở mức này máy bắt được `,
      h("b.good", {}, `${num(p.caught * toxic)} câu`), " trong số đó và chặn nhầm ", h("b.bad", {}, `${num(p.wrong * (1000 - toxic))} câu`), " bình thường.");
  }
  slider.addEventListener("input", update);
  update();
  run();
  if (paused) for (let i = 0; i < 6; i++) post();
}
