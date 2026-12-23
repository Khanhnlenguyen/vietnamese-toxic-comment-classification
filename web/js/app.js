import { auditChart, confusionChart, humanChart, modelChart, sourceChart, termsList } from "./charts.js";
import { commentsFrom, toCSV } from "./csv.js";
import { ToxicClassifier } from "./model.js";
import { NAME, ORDER, dot, h, hint, legend, num, pct } from "./ui.js";

const by = (id) => document.getElementById(id);
const input = by("input");
let model = null;

const SAMPLES = [
  "App này ngu vl, bug hoài mà không chịu sửa",
  "Giao diện đẹp nhưng hay bị lag, mong sớm được cải thiện",
  "Ai cần vay tiền nhanh lãi thấp thì nhắn zalo 0900 000 000 nha",
  "Lúc chụp màn hình thì app tự thoát, nhờ đội phát triển xem giúp",
  "Đ.m làm ăn kiểu gì v.c.l, trả tiền đây",
  "app nhu cc, xoa cho nhe may",
];
const BATCH = [
  "Học được nhiều từ mới, cảm ơn đội phát triển",
  "Đồ ngu, không biết làm thì nghỉ đi",
  "Sub kênh mình nha mọi người",
  "Cập nhật xong đăng nhập không được nữa",
  "Video hay quá, hóng phần tiếp theo",
  "Thứ rác rưởi, tốn tiền vl",
  "Giá rẻ nhất thị trường, inbox mình gửi link https://vidu.vn",
  "Mình dùng ba tháng rồi, khá ổn",
  "Bọn vùng đó toàn lũ lừa đảo, cút hết đi",
  "Quảng cáo nhiều quá, đang học bị ngắt giữa chừng",
  "vcl thật sự luôn á, đéo hiểu nổi",
  "Giao hàng nhanh, đóng gói cẩn thận",
];

// ------------------------------------------------------------------ chấm một câu

const bars = Object.fromEntries(ORDER.map((label) => {
  const fill = h("div.fill", { style: `background:var(--${label});width:0` });
  const value = h("b", {}, "0%");
  const row = h("li", {}, h("span", {}, NAME[label]), h("div.track", {}, fill), value);
  by("bars").append(row);
  return [label, { row, fill, value }];
}));

function remark(r, words) {
  const ranked = [...ORDER].sort((a, b) => r.probabilities[b] - r.probabilities[a]);
  const quote = [...new Set(words.map((w) => w.toLowerCase()))].slice(0, 4).map((w) => `“${w}”`).join(", ");
  if (r.probabilities[ranked[0]] < 0.45)
    return `Khó chấm. Còn phân vân giữa ${NAME[ranked[0]].toLowerCase()} và ${NAME[ranked[1]].toLowerCase()}.`;
  if (r.label === "clean") return words.length ? `Tạm được, nhưng nên bỏ ${quote}.` : "Lời lẽ sạch sẽ.";
  if (r.label === "spam") return "Giống quảng cáo hoặc nội dung lặp vô nghĩa.";
  if (r.label === "offensive") return words.length ? `Có lời xúc phạm: ${quote}.` : "Giọng xúc phạm, dù không có từ tục rõ ràng.";
  return "Có dấu hiệu thù ghét. Nên để người đọc lại.";
}

/** Vẽ lại bài viết, gạch chân các đoạn độc hại; đoạn liền nhau được nối làm một. */
function mark(r) {
  const spans = [];
  for (const t of r.tokens) {
    if (!t.flagged || !/[\p{L}\p{N}]/u.test(t.text)) continue;
    const last = spans.at(-1);
    if (last && t.start <= last.end + 1 && !/\S/.test(r.text.slice(last.end, t.start))) last.end = Math.max(last.end, t.end);
    else spans.push({ start: t.start, end: t.end });
  }
  const parts = [];
  let at = 0;
  for (const { start, end } of spans) {
    parts.push(r.text.slice(at, start), h("mark", {}, r.text.slice(start, end)));
    at = end;
  }
  // Ký tự trắng cuối giữ cho dòng mới (vừa bấm Enter) có chiều cao.
  by("mirror").replaceChildren(...parts, r.text.slice(at) + "\u200b");
  return spans.map((x) => r.text.slice(x.start, x.end));
}

function grade() {
  const text = input.value;
  if (!model || !text.trim()) {
    by("mirror").textContent = `${text}\u200b`;
    if (model) {
      by("grade").textContent = "…";
      by("remark").textContent = "Chờ bài viết.";
      by("masked").textContent = "";
      for (const b of Object.values(bars)) (b.fill.style.width = "0"), (b.value.textContent = "0%"), (b.row.className = "");
    }
    return;
  }
  const t0 = performance.now();
  const r = model.predict(text);
  const ms = performance.now() - t0;
  // Chuẩn NFC có thể đổi độ dài; giữ ô nhập và bản vẽ khớp nhau từng ký tự.
  if (r.text !== text) {
    const back = input.selectionStart - text.length + r.text.length;
    input.value = r.text;
    input.setSelectionRange(back, back);
  }
  const words = mark(r);
  by("grade").textContent = num(10 * (1 - r.toxicity), 1);
  by("remark").textContent = remark(r, words);
  by("masked").textContent = r.masked;
  by("speed").textContent = `Chấm trong ${ms < 1 ? "chưa tới 1" : num(ms)} ms`;
  for (const [label, b] of Object.entries(bars)) {
    b.fill.style.width = `${r.probabilities[label] * 100}%`;
    b.value.textContent = pct(r.probabilities[label]);
    b.row.className = label === r.label ? "top" : "";
  }
}

let frame = 0;
input.addEventListener("input", () => {
  by("mirror").textContent = `${input.value}\u200b`;
  cancelAnimationFrame(frame);
  frame = requestAnimationFrame(grade);
});
by("samples").append(...SAMPLES.map((text) =>
  h("button", { type: "button", onclick: () => ((input.value = text), grade()) }, text)));
by("copy").addEventListener("click", async (e) => {
  const button = e.currentTarget;
  try {
    await navigator.clipboard.writeText(by("masked").textContent);
    button.textContent = "Đã chép";
  } catch {
    button.textContent = "Trình duyệt không cho chép";
  }
  setTimeout(() => (button.textContent = "Chép bản đã che"), 1600);
});

// ------------------------------------------------------------------ chấm hàng loạt

let results = [];
const SHOWN = 300;

function showBatch() {
  const counts = Object.fromEntries(ORDER.map((l) => [l, results.filter((r) => r.label === l).length]));
  const stack = h("div.stack", {}, ...ORDER.filter((l) => counts[l]).map((l) => {
    const share = counts[l] / results.length;
    return hint(h(`span${l === "hate_speech" || l === "spam" ? "" : ".on-light"}`, { style: `flex:${share} 1 0;background:var(--${l})` }, share > (innerWidth < 760 ? 0.14 : 0.07) ? pct(share) : ""),
      `${NAME[l]}\n${num(counts[l])} câu`);
  }));
  by("batch-summary").replaceChildren(h("div", { style: "margin-top:24px" }, legend(ORDER.map((l) => [l, `${NAME[l]}: ${num(counts[l])}`])), stack));
  const pick = by("batch-filter").value;
  const rows = results.filter((r) => pick === "all" || r.label === pick);
  by("batch-table").tBodies[0].replaceChildren(...rows.slice(0, SHOWN).map((r) =>
    h("tr", {}, h("td", {}, dot(r.label), NAME[r.label]), h("td.num", {}, pct(r.toxicity)), h("td", {}, r.masked))));
  by("batch-status").textContent = rows.length > SHOWN
    ? `Đang hiện ${num(SHOWN)} trong ${num(rows.length)} câu. Tệp CSV có đủ.` : `${num(rows.length)} câu`;
  by("batch-output").hidden = false;
}

async function runBatch(list) {
  if (!list.length) return void (by("batch-status").textContent = "Chưa có câu nào. Dán vào ô trên hoặc mở tệp.");
  const button = by("batch-run");
  button.disabled = true;
  results = [];
  let pause = performance.now();
  for (const text of list) {
    results.push(model.predict(text));
    if (performance.now() - pause > 40) {
      by("batch-status").textContent = `Đang chấm ${num(results.length)}/${num(list.length)}`;
      await new Promise((ok) => setTimeout(ok));
      pause = performance.now();
    }
  }
  button.disabled = false;
  by("batch-filter").value = "all";
  showBatch();
}

by("batch-filter").append(h("option", { value: "all" }, "Tất cả"), ...ORDER.map((l) => h("option", { value: l }, NAME[l])));
by("batch-filter").addEventListener("change", showBatch);
by("batch-run").addEventListener("click", () => runBatch(commentsFrom(by("batch-input").value, false)));
by("batch-sample").addEventListener("click", () => {
  by("batch-input").value = BATCH.join("\n");
  runBatch(BATCH);
});
by("batch-file").addEventListener("change", async (e) => {
  const [file] = e.target.files;
  e.target.value = "";
  if (!file) return;
  const list = commentsFrom(await file.text(), /\.csv$/i.test(file.name));
  by("batch-input").value = list.slice(0, 200).join("\n");
  runBatch(list);
});
by("batch-download").addEventListener("click", () => {
  const rows = results.map((r) => [r.text, r.label, ...ORDER.map((l) => r.probabilities[l].toFixed(4)), r.masked]);
  const blob = new Blob([toCSV([["text", "label", ...ORDER.map((l) => `p_${l}`), "masked"], ...rows])], { type: "text/csv" });
  const a = h("a", { href: URL.createObjectURL(blob), download: "ket_qua_cham.csv" });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
});

// ------------------------------------------------------------------ giao diện sáng, tối

const themeButton = by("theme");
const syncTheme = () => (themeButton.textContent = document.documentElement.dataset.theme === "dark" ? "Giấy trắng" : "Bảng đen");
themeButton.addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try {
    localStorage.setItem("theme", next);
  } catch {}
  syncTheme();
});
syncTheme();

// ------------------------------------------------------------------ khởi động

const dash = (v) => num(v, 2);
async function report() {
  const site = await (await fetch("data/site.json")).json();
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
  humanChart(res);
  sourceChart(site.data);
  termsList(site.data);
  let wide = innerWidth >= 760;
  addEventListener("resize", () => {
    if (wide === innerWidth >= 760) return;
    wide = !wide;
    auditChart(audit);
    redraw();
  });
}

input.value = SAMPLES[0];
by("mirror").textContent = input.value;
for (const id of ["batch-run", "batch-sample"]) by(id).disabled = true;
ToxicClassifier.load("model/", (p) => (by("remark").textContent = `Đang tải mô hình, ${pct(p)}`))
  .then((m) => {
    model = m;
    for (const id of ["batch-run", "batch-sample"]) by(id).disabled = false;
    grade();
  })
  .catch(() => (by("remark").textContent = "Không tải được mô hình. Kiểm tra mạng rồi tải lại trang."));
report().catch(() => (by("audit-text").textContent = "Không tải được số liệu. Tải lại trang để thử lại."));
