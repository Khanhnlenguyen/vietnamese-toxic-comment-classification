// Chấm hàng loạt trong Web Worker, tóm tắt và xuất CSV.
import { commentsFrom, toCSV } from "./csv.js";
import { ask } from "./engine.js";
import { NAME, ORDER, dot, h, hint, legend, num, pct } from "./ui.js";

const by = (id) => document.getElementById(id);
const SHOWN = 300;
const SAMPLE = [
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
let results = [];

function show() {
  const counts = Object.fromEntries(ORDER.map((l) => [l, results.filter((r) => r.label === l).length]));
  const stack = h("div.stack.seen", {}, ...ORDER.filter((l) => counts[l]).map((l) => {
    const share = counts[l] / results.length;
    return hint(h(`span${l === "hate_speech" || l === "spam" ? "" : ".on-light"}`, { style: `flex:${share} 1 0;background:var(--${l})` }, share > (innerWidth < 760 ? 0.14 : 0.07) ? pct(share) : ""),
      `${NAME[l]}\n${num(counts[l])} câu`);
  }));
  const words = new Map();
  for (const r of results) for (const w of new Set(r.words)) words.set(w, (words.get(w) ?? 0) + 1);
  const common = [...words].sort((a, b) => b[1] - a[1]).slice(0, 8);
  const summary = h("div", { style: "margin-top:24px" }, legend(ORDER.map((l) => [l, `${NAME[l]}: ${num(counts[l])}`])), stack);
  if (common.length) {
    const list = common.map(([w, n]) => `${w[0]}${"*".repeat(Math.max(1, [...w].length - 1))} (${num(n)})`);
    summary.append(h("p.note", { style: "margin-top:14px" }, `Từ bị che nhiều nhất: ${list.join(", ")}`));
  }
  by("batch-summary").replaceChildren(summary);
  const pick = by("batch-filter").value;
  const rows = results.filter((r) => pick === "all" || r.label === pick);
  if (by("batch-sort").checked) rows.sort((a, b) => b.toxicity - a.toxicity);
  by("batch-table").tBodies[0].replaceChildren(...rows.slice(0, SHOWN).map((r) =>
    h("tr", {}, h("td", {}, dot(r.label), NAME[r.label]), h("td.num", {}, pct(r.toxicity)), h("td", {}, r.masked))));
  by("batch-status").textContent = rows.length > SHOWN
    ? `Đang hiện ${num(SHOWN)} trong ${num(rows.length)} câu. Tệp CSV có đủ.` : `${num(rows.length)} câu`;
  by("batch-output").hidden = false;
}

async function run(list) {
  const status = by("batch-status");
  if (!list.length) return void (status.textContent = "Chưa có câu nào. Dán vào ô trên hoặc mở tệp.");
  const button = by("batch-run");
  button.disabled = true;
  try {
    results = await ask("many", list, (n) => (status.textContent = `Đang chấm ${num(n)}/${num(list.length)}`));
    by("batch-filter").value = "all";
    show();
  } catch {
    status.textContent = "Không chấm được. Tải lại trang để thử lại.";
  }
  button.disabled = false;
}

export function batch() {
  by("batch-filter").append(h("option", { value: "all" }, "Tất cả"), ...ORDER.map((l) => h("option", { value: l }, NAME[l])));
  by("batch-filter").addEventListener("change", show);
  by("batch-sort").addEventListener("change", show);
  by("batch-run").addEventListener("click", () => run(commentsFrom(by("batch-input").value, false)));
  by("batch-sample").addEventListener("click", () => {
    by("batch-input").value = SAMPLE.join("\n");
    run(SAMPLE);
  });
  const read = async (file) => {
    if (!file) return;
    const list = commentsFrom(await file.text(), /\.csv$/i.test(file.name));
    by("batch-input").value = list.slice(0, 200).join("\n");
    run(list);
  };
  by("batch-file").addEventListener("change", (e) => {
    const [file] = e.target.files;
    e.target.value = "";
    read(file);
  });
  const area = by("batch-input");
  const over = (on) => (e) => {
    if (!e.dataTransfer.types.includes("Files")) return;
    e.preventDefault();
    area.classList.toggle("over", on);
  };
  for (const name of ["dragenter", "dragover"]) area.addEventListener(name, over(true));
  area.addEventListener("dragleave", over(false));
  area.addEventListener("drop", (e) => (over(false)(e), read(e.dataTransfer.files[0])));
  by("batch-download").addEventListener("click", () => {
    const rows = results.map((r) => [r.text, r.label, ...ORDER.map((l) => r.probabilities[l].toFixed(4)), r.masked]);
    const blob = new Blob([toCSV([["text", "label", ...ORDER.map((l) => `p_${l}`), "masked"], ...rows])], { type: "text/csv" });
    const a = h("a", { href: URL.createObjectURL(blob), download: "ket-qua-cham.csv" });
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  for (const id of ["batch-run", "batch-sample"]) by(id).disabled = false;
}
