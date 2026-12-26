// Bàn chấm: ô viết, điểm, lời phê, 100 chấm và bốn cách xem kỹ bài.
import { card } from "./card.js";
import { pile } from "./dots.js";
import { ask } from "./engine.js";
import { TRICKS } from "./lab.js";
import { calm, stamp } from "./pen.js";
import { NAME, ORDER, h, num, pct } from "./ui.js";

const by = (id) => document.getElementById(id);
const input = by("input");
const mirror = by("mirror");
const hero = by("thu");

const SAMPLES = [
  "App này ngu vl, bug hoài mà không chịu sửa",
  "Giao diện đẹp, học rất vui",
  "Ai cần vay tiền nhanh lãi thấp thì nhắn zalo 0900 000 000 nha",
  "Lúc chụp màn hình thì app tự thoát, nhờ đội phát triển xem giúp",
  "Đ.m làm ăn kiểu gì v.c.l, trả tiền đây",
  "app nhu cc, xoa cho nhe may",
];

let model = null;
let result = null;
let seen = new Set();
let rain = true; // câu mới thì cả 100 chấm rơi lại từ đầu
let shownScore = null; // số đang hiện
let nextScore = null; // số đang chạy tới
let shownStamp = "";

const bars = Object.fromEntries(ORDER.map((label) => {
  const value = h("b", {}, "–");
  const row = h("li", { style: `--c:var(--${label})` }, h("span", {}, NAME[label]), value);
  by("bars").append(row);
  return [label, { row, value }];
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

/** Vẽ lại bài viết, bọc các đoạn độc hại trong <mark>; đoạn liền nhau được nối làm một. */
function mark(r) {
  const spans = [];
  for (const t of r.tokens) {
    if (!t.flagged || !/[\p{L}\p{N}]/u.test(t.text)) continue;
    const last = spans.at(-1);
    if (last && t.start <= last.end + 1 && !/\S/.test(r.text.slice(last.end, t.start))) {
      last.end = Math.max(last.end, t.end);
    } else spans.push({ start: t.start, end: t.end });
  }
  const parts = [];
  let at = 0;
  const now = new Set();
  for (const { start, end } of spans) {
    const word = r.text.slice(start, end);
    // Chỉ từ mới bị bắt mới quét màu, nên gõ tiếp không làm cả bài nhấp nháy.
    parts.push(r.text.slice(at, start), h(seen.has(word) ? "mark" : "mark.fresh", {}, word));
    now.add(word);
    at = end;
  }
  seen = now;
  // Ký tự cuối giữ cho dòng mới (vừa bấm Enter) có chiều cao.
  mirror.replaceChildren(...parts, `${r.text.slice(at)}\u200b`);
  return spans.map((x) => r.text.slice(x.start, x.end));
}

const dots = pile(by("dots"), calm);

/** Chữ khổng lồ ở nền và màu nền đổi theo nhãn. */
function mood(label) {
  if (hero.dataset.label === label) return;
  hero.dataset.label = label;
  by("giant").replaceChildren(...(NAME[label] ? [h("span", {}, NAME[label])] : []));
}

function showScore(score) {
  const out = by("grade");
  const show = (x) => (out.firstChild.data = num((shownScore = x), 1));
  const from = shownScore ?? score;
  nextScore = score;
  if (calm.matches || Math.abs(from - score) < 0.05) return void show(score);
  let start;
  const step = (now) => {
    if (nextScore !== score) return;
    // Đếm từ khung hình đầu tiên: mốc của nó có thể sớm hơn performance.now().
    const t = Math.min(1, (now - (start ??= now)) / 420);
    show(from + (score - from) * (1 - (1 - t) ** 3));
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function showStamp(kind) {
  if (kind === shownStamp) return;
  shownStamp = kind;
  by("stamp").replaceChildren(...(kind ? [stamp(kind)] : []));
}

export function grade() {
  const text = input.value;
  if (!model || !text.trim()) {
    mirror.textContent = `${text}\u200b`;
    result = null;
    seen = new Set();
    if (!model) return;
    by("grade").firstChild.data = "…";
    shownScore = nextScore = null;
    showStamp("");
    by("remark").textContent = "Chờ bài viết.";
    by("masked").textContent = "";
    for (const b of Object.values(bars)) (b.value.textContent = "–"), (b.row.className = "");
    mood("none");
    dots.clear();
    rain = true;
    return void inspect();
  }
  const t0 = performance.now();
  const r = (result = model.predict(text));
  const ms = performance.now() - t0;
  // Chuẩn NFC có thể đổi độ dài; giữ ô nhập và bản vẽ khớp nhau từng ký tự.
  if (r.text !== text) {
    const back = input.selectionStart - text.length + r.text.length;
    input.value = r.text;
    input.setSelectionRange(back, back);
  }
  r.words = mark(r);
  mood(r.label);
  dots.set(r.probabilities, rain);
  rain = false;
  const score = 10 * (1 - r.toxicity);
  r.score = score;
  r.remark = remark(r, r.words);
  showScore(score);
  by("remark").textContent = r.remark;
  showStamp(score >= 8.5 && r.label === "clean" && !r.words.length ? "good" : score < 2 ? "bad" : "");
  by("masked").textContent = r.masked;
  by("speed").textContent = `Chấm trong ${ms < 1 ? "chưa tới 1" : num(ms)} ms`;
  for (const [label, b] of Object.entries(bars)) {
    b.value.textContent = pct(r.probabilities[label]);
    b.row.className = label === r.label ? "top" : "";
  }
  inspect();
}

// ------------------------------------------------------------------ xem kỹ bài

const tabs = [...document.querySelectorAll('#inspect [role="tab"]')];
const panel = by("inspect-panel");
let job = 0;
let wait = 0;

const VIEWS = {
  async why(text, current) {
    const r = await ask("influence", text);
    if (!current()) return;
    const removed = new Set();
    const most = Math.max(0.12, ...r.effects.map(Math.abs));
    const line = h("p.verdict-line", { "aria-live": "polite" });
    const chips = r.words.map((w, i) => {
      const e = r.effects[i];
      const size = Math.abs(e) / most;
      const chip = h("button.word", { type: "button", "aria-pressed": "false",
        style: `--w:${size.toFixed(2)};--c:var(--${e >= 0 ? "pen" : "clean"})`,
        title: `${e >= 0 ? "Kéo điểm xuống" : "Kéo điểm lên"} ${num(Math.abs(e) * 10, 1)}` }, w.text);
      chip.addEventListener("click", () => {
        removed[removed.has(i) ? "delete" : "add"](i);
        chip.setAttribute("aria-pressed", removed.has(i));
        tell();
      });
      return chip;
    });
    // Hai từ nặng trong cùng một câu che cho nhau, nên thử bỏ cả từ nặng nhất lẫn mọi từ bị tô đỏ.
    const top = r.effects.indexOf(Math.max(...r.effects));
    const without = (set) => {
      const rest = r.words.filter((_, i) => !set.has(i)).map((w) => w.text).join(" ");
      return rest ? 10 * (1 - model.predict(rest).toxicity) : 10;
    };
    const bad = r.words.flatMap((w, i) => (result.tokens.some((t) => t.flagged && t.start < w.end && t.end > w.start) ? [i] : []));
    const best = [[top], bad].filter((x) => x.length).map((x) => ({ x, score: without(new Set(x)) })).sort((a, b) => b.score - a.score || a.x.length - b.x.length)[0];
    const plain = (i) => r.words[i].text.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "");
    function tell() {
      if (!removed.size) {
        const now = 10 * (1 - r.toxicity);
        line.replaceChildren(...(best.score - now < 0.3 ? ["Không có từ nào một mình quyết định điểm của câu này."]
          : ["Bỏ ", h("b", {}, best.x.slice(0, 4).map((i) => `“${plain(i)}”`).join(", ")), ` thì bài từ ${num(now, 1)} lên ${num(best.score, 1)} điểm.`]));
        return;
      }
      const score = without(removed);
      line.replaceChildren(`Khi bỏ ${removed.size} từ đã gạch, bài được `, h("b", {}, `${num(score, 1)} điểm`), ".");
    }
    tell();
    panel.replaceChildren(h("p.note", {}, "Từ càng to càng ảnh hưởng tới điểm: đỏ kéo xuống, xanh kéo lên. Bấm vào một từ để gạch bỏ thử."), h("div.words", {}, ...chips), line);
  },

  async fix(text, current) {
    const r = await ask("polish", text);
    if (!current()) return;
    if (!r.changed) return void panel.replaceChildren(h("p", {}, "Bài này không có gì phải sửa."));
    const [a, b] = [r.before, r.after].map((x) => 10 * (1 - x.toxicity));
    const use = h("button", { type: "button" }, "Dùng bản này");
    use.addEventListener("click", () => ((input.value = r.text), grade(), input.focus()));
    panel.replaceChildren(
      h("p.fixed", {}, ...r.pieces.map((p) => (p.kind === "cut" ? h("del", {}, p.text) : p.kind === "add" ? h("ins", {}, p.text) : p.text))),
      ...(r.text ? [
        h("p.verdict-line", {}, `Từ ${num(a, 1)} lên `, h("b", {}, `${num(b, 1)} điểm`), b < 5 ? ". Đã bỏ từ nặng nhưng ý vẫn gay gắt, phần còn lại phải tự viết lại." : "."),
        h("div.row", {}, use, h("span.note", {}, "Sửa theo từ điển nhỏ rồi cho mô hình chấm lại, nên câu có thể hơi gượng.")),
      ] : [h("p.verdict-line", {}, "Bỏ từ tục đi thì câu không còn chữ nào.")]));
  },

  async inside(text) {
    const LIMIT = 24;
    const ROWS = 14;
    const tokens = result.tokens.slice(0, LIMIT);
    const { states, width } = model.forward(tokens.map((t) => t.text));
    // Chọn những đặc trưng khác nhau nhiều nhất giữa các từ, xếp theo từ kích hoạt mạnh nhất.
    const channels = Array.from({ length: width }, (_, c) => {
      const v = tokens.map((_, i) => states[i * width + c]);
      const mean = v.reduce((a, b) => a + b, 0) / v.length;
      const max = Math.max(...v, 1e-6);
      return { v: v.map((x) => x / max), spread: v.reduce((a, b) => a + (b - mean) ** 2, 0), first: v.indexOf(max) };
    }).sort((a, b) => b.spread - a.spread).slice(0, ROWS).sort((a, b) => a.first - b.first);
    const grid = h("div.inside", { style: `--n:${tokens.length}` }, ...tokens.map((t, i) =>
      h(`div.slice${t.flagged ? ".bad" : ""}`, { style: `animation-delay:${i * 45}ms` },
        h("b", {}, t.text),
        h("div.cells", { "aria-hidden": "true" }, ...channels.map((c) => h("i", { style: `--v:${(0.14 + 0.86 * Math.max(0, c.v[i])).toFixed(2)}` }))),
        h("div.tube", { "aria-hidden": "true" }, h("i", { style: `height:${(t.toxicity * 100).toFixed(0)}%` })),
        h("span", {}, pct(t.toxicity)))));
    panel.replaceChildren(
      h("p.note", {}, "Mỗi cột là một từ sau chuẩn hóa. Chấm càng to thì đặc trưng đó càng mạnh; các đặc trưng do mô hình tự học. Cột dưới cùng là khả năng từ đó độc hại."),
      h("div.table-wrap", { style: "max-height:none" }, grid),
      result.tokens.length > LIMIT ? h("p.note", {}, `Đang hiện ${LIMIT} từ đầu.`) : h("p.verdict-line", {}, "Cộng cả câu: ", ...ORDER.flatMap((l, i) => [i ? ", " : "", `${NAME[l].toLowerCase()} `, h("b", {}, pct(result.probabilities[l]))]), "."));
  },

  async dodge(text, current) {
    const r = await ask("evasions", text);
    if (!current()) return;
    if (!r.rows.length)
      return void panel.replaceChildren(h("p", {}, `Câu này không có từ độc hại nên không có gì để viết né. Hãy thử một câu có lời tục, mô hình sẽ tự bẻ chữ theo ${TRICKS.length} kiểu rồi chấm lại.`));
    const caught = r.rows.filter((x) => x.toxicity >= 0.5).length;
    panel.replaceChildren(
      h("p.verdict-line", {}, "Bẻ chữ theo ", h("b", {}, `${r.rows.length} kiểu`), ", mô hình vẫn nhận ra ", h("b", {}, `${caught} kiểu`), "."),
      h("table.dodge", {}, h("tbody", {}, ...r.rows.map((x) => {
        const ok = x.toxicity >= 0.5;
        return h("tr", {}, h("td", {}, x.name), h("td.said", {}, x.text), h("td.num", {}, num(10 * (1 - x.toxicity), 1)),
          h(`td.${ok ? "ok" : "miss"}`, {}, ok ? "Nhận ra" : "Bị lọt"));
      }))));
  },
};

function inspect() {
  const id = ++job;
  clearTimeout(wait);
  const text = result?.text ?? "";
  if (!text.trim()) return void panel.replaceChildren(h("p.note", {}, "Viết một câu để xem."));
  const view = tabs.find((t) => t.getAttribute("aria-selected") === "true").dataset.view;
  wait = setTimeout(() => VIEWS[view](text, () => id === job)
    .catch(() => id === job && panel.replaceChildren(h("p", {}, "Phần này gặp lỗi. Tải lại trang để thử lại."))), 160);
}

function pick(tab, focus) {
  for (const t of tabs) {
    t.setAttribute("aria-selected", t === tab);
    t.tabIndex = t === tab ? 0 : -1;
  }
  panel.setAttribute("aria-labelledby", tab.id);
  if (focus) tab.focus();
  inspect();
}
tabs.forEach((tab, i) => {
  tab.addEventListener("click", () => pick(tab));
  tab.addEventListener("keydown", (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (step) pick(tabs[(i + step + tabs.length) % tabs.length], true);
  });
});

// ------------------------------------------------------------------ sự kiện

let frame = 0;
input.addEventListener("input", () => {
  mirror.textContent = `${input.value}\u200b`;
  cancelAnimationFrame(frame);
  frame = requestAnimationFrame(grade);
});
by("samples").append(...SAMPLES.map((text) =>
  h("button", { type: "button", onclick: () => ((input.value = text), (seen = new Set()), (rain = true), grade()) }, text)));

export function flash(button, text, ms = 1600) {
  const old = button.dataset.label ?? (button.dataset.label = button.textContent);
  button.textContent = text;
  setTimeout(() => (button.textContent = old), ms);
}
const copier = (id, text) => by(id).addEventListener("click", async (e) => {
  const button = e.currentTarget;
  try {
    await navigator.clipboard.writeText(text());
    flash(button, "Đã chép");
  } catch {
    flash(button, "Trình duyệt không cho chép");
  }
});
copier("copy", () => by("masked").textContent);

// Câu nằm sau dấu # nên trình duyệt không gửi nó tới máy chủ khi mở liên kết.
const KEY = "#cau=";
copier("share", () => location.href.split("#")[0] + KEY + encodeURIComponent(input.value));
function shared() {
  if (!location.hash.startsWith(KEY)) return "";
  try {
    return decodeURIComponent(location.hash.slice(KEY.length)).slice(0, input.maxLength);
  } catch {
    return "";
  }
}
by("save-card").addEventListener("click", async (e) => {
  const button = e.currentTarget;
  if (!result) return flash(button, "Chưa có bài");
  const blob = await card({ masked: result.masked, score: num(result.score, 1), remark: result.remark.replace(/“([^”]*)”/g, (_, w) => `“${w[0]}${"*".repeat(Math.max(1, w.length - 1))}”`),
    label: result.label, probabilities: result.probabilities });
  const a = h("a", { href: URL.createObjectURL(blob), download: "phieu-cham.png" });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  flash(button, "Đã tải phiếu");
});

/** Viết mẫu câu đầu tiên từng chữ một, vừa viết vừa chấm. Người dùng chạm vào là dừng ngay. */
async function demo(text) {
  let going = true;
  let written = "";
  // Hoàn tất câu mẫu ngay trong sự kiện, trước khi chữ của người dùng được chèn vào.
  const stop = () => {
    if (going && input.value === written) (input.value = text), grade();
    going = false;
  };
  const events = ["pointerdown", "keydown", "input", "focusin"];
  for (const e of events) addEventListener(e, stop, { capture: true });
  by("verdict").setAttribute("aria-live", "off");
  for (const ch of text) {
    if (!going) break;
    written += ch;
    input.value = written;
    grade();
    await new Promise((ok) => setTimeout(ok, ch === " " ? 62 : 30));
  }
  for (const e of events) removeEventListener(e, stop, { capture: true });
  by("verdict").setAttribute("aria-live", "polite");
}

export function open(ready) {
  model = ready;
  input.value = shared() || input.value;
  addEventListener("hashchange", () => shared() && ((input.value = shared()), (seen = new Set()), (rain = true), grade(), scrollTo({ top: 0 })));
  if (calm.matches || scrollY > 200 || input.value) {
    input.value ||= SAMPLES[0];
    grade();
  } else demo(SAMPLES[0]);
}

mirror.textContent = `${input.value}\u200b`;
