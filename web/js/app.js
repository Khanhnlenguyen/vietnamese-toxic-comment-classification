// Khởi động trang và nối các phần lại với nhau.
import { batch } from "./batch.js";
import { auditChart, confusionChart, humanChart, modelChart, robustChart, sourceChart, termsList } from "./charts.js";
import { flash, open } from "./desk.js";
import { duty } from "./duty.js";
import { start } from "./engine.js";
import { chart } from "./map.js";
import { calm, underline } from "./pen.js";
import { quiz } from "./quiz.js";
import { num, pct } from "./ui.js";

const by = (id) => document.getElementById(id);
const json = async (path) => {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
};

// ------------------------------------------------------------------ giao diện sáng, tối

const root = document.documentElement;
const themeButton = by("theme");
const syncTheme = () => (themeButton.textContent = root.dataset.theme === "dark" ? "Giấy trắng" : "Bảng đen");
themeButton.addEventListener("click", async () => {
  const next = root.dataset.theme === "dark" ? "light" : "dark";
  const apply = () => {
    root.dataset.theme = next;
    syncTheme();
  };
  try {
    localStorage.setItem("theme", next);
  } catch {}
  if (!document.startViewTransition || calm.matches) return apply();
  // Mặt bảng mới loang ra từ nút bấm.
  const b = themeButton.getBoundingClientRect();
  const [x, y] = [b.left + b.width / 2, b.top + b.height / 2];
  const far = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
  const change = document.startViewTransition(apply);
  await change.ready.catch(() => {});
  root.animate({ clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${far}px at ${x}px ${y}px)`] },
    { duration: 620, easing: "cubic-bezier(.3,.7,.3,1)", pseudoElement: "::view-transition-new(root)" });
});
syncTheme();

// ------------------------------------------------------------------ hiệu ứng khi cuộn tới

const arrive = new IntersectionObserver((entries) => {
  for (const e of entries) {
    if (!e.isIntersecting) continue;
    arrive.unobserve(e.target);
    if (e.target.tagName === "H2") underline(e.target);
    else e.target.classList.add("seen");
  }
}, { rootMargin: "0px 0px -18% 0px" });
for (const node of document.querySelectorAll("main h2, figure")) arrive.observe(node);

const links = [...document.querySelectorAll(".bar nav a")];
const current = new IntersectionObserver((entries) => {
  for (const e of entries) if (e.isIntersecting) for (const a of links) a.toggleAttribute("aria-current", a.hash === `#${e.target.id}`);
}, { rootMargin: "-30% 0px -65% 0px" });
for (const section of document.querySelectorAll("main > section")) current.observe(section);

for (const cover of document.querySelectorAll(".blurred"))
  cover.addEventListener("click", () => {
    const open = cover.getAttribute("aria-expanded") !== "true";
    cover.setAttribute("aria-expanded", open);
    cover.setAttribute("aria-label", open ? cover.textContent : "Lời độc hại đã được làm mờ, bấm để xem");
  });

for (const button of document.querySelectorAll("[data-copy]"))
  button.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(by(button.dataset.copy).textContent);
      flash(button, "Đã chép");
    } catch {
      flash(button, "Không chép được");
    }
  });

// ------------------------------------------------------------------ số liệu

const dash = (v) => num(v, 2);
async function report(site) {
  const { audit, results: res } = site;
  const best = audit.impact.SVM;
  by("audit-text").textContent =
    `Bài nộp ở môn học tăng cường dữ liệu trước khi chia tập, nên biến thể của cùng một câu nằm ở cả phần học lẫn phần thi: ${pct(audit.leakage.course.hate_speech.rate)} câu thù ghét trong đề thi gần trùng với câu đã học. ` +
    `Khi chia đúng cách, F1 nhãn thù ghét của SVM giảm từ ${dash(best.course.f1.hate_speech)} xuống ${dash(best.correct.f1.hate_speech)}. Phiên bản 3 sửa lỗi này và đánh giá lại từ đầu.`;
  const [a1, a2] = [res.annotation.llm_vs_person1, res.annotation.llm_vs_person2].map((t) => t[2][2]);
  by("human-text").textContent =
    `Nhãn huấn luyện do một mô hình ngôn ngữ lớn gán. Khi hai thành viên gán lại 500 câu, trong 125 câu máy cho là thù ghét, họ chỉ đồng ý lần lượt ${a1} và ${a2} câu. Chính hai người cũng chỉ đồng thuận ở mức Kappa ${dash(res.annotation.kappa.person1_person2)}. Nhãn nhiễu như vậy đặt ra giới hạn cho mọi mô hình học từ nó.`;
  auditChart(audit);
  const redraw = modelChart(res);
  confusionChart(res);
  robustChart(res);
  humanChart(res);
  sourceChart(site.data);
  termsList(site.data);
  let wide = innerWidth >= 760;
  addEventListener("resize", () => {
    if (wide === innerWidth >= 760) return;
    wide = !wide;
    auditChart(audit);
    redraw();
    robustChart(res);
  });
}

/** Chạy việc nặng khi phần tử sắp vào khung nhìn. */
const near = (node) => new Promise((ok) => {
  const o = new IntersectionObserver(([e]) => e.isIntersecting && (o.disconnect(), ok()), { rootMargin: "600px" });
  o.observe(node);
});
const failed = (id, text) => () => (by(id).textContent = text);

const site = json("data/site.json");
site.then(report).catch(failed("audit-text", "Không tải được số liệu. Tải lại trang để thử lại."));

start((p) => (by("remark").textContent = `Đang tải mô hình, ${pct(p)}`))
  .then((model) => {
    open(model);
    batch();
    near(by("thi")).then(() => json("data/quiz.json")).then((items) => quiz(by("quiz"), items, model))
      .catch(failed("quiz", "Không tải được đề. Tải lại trang để thử lại."));
    const map = near(by("truc-lop")).then(() => json("data/map.json"));
    Promise.all([map, site]).then(([m, s]) => duty(m.points.map((p) => p[3]).filter((t) => t.length < 90), s.results.strictness, model))
      .catch(failed("strict-text", "Không tải được bình luận. Tải lại trang để thử lại."));
    map.then((m) => (by("map-count").textContent = num(m.points.length), chart(m, model, by("input"))))
      .catch(failed("near", "Không tải được bản đồ. Tải lại trang để thử lại."));
  })
  .catch(() => (by("remark").textContent = "Không tải được mô hình. Kiểm tra mạng rồi tải lại trang."));

if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});
