// Ba phép thử quanh một câu: từ nào làm câu mất điểm, sửa thế nào cho lịch sự, viết né có lọt không.
// Chỉ gồm hàm thuần nên chạy được cả trong Web Worker lẫn Node (tests/test_lab.py).

const WORD = /[\p{L}\p{N}]/u;

/** Tách theo khoảng trắng, giữ vị trí. */
export function splitWords(text) {
  return [...text.matchAll(/\S+/gu)].map((m) => ({ text: m[0], start: m.index, end: m.index + m[0].length }));
}

export function dropWords(text, words, removed) {
  return words.filter((_, i) => !removed.has(i)).map((w) => w.text).join(" ");
}

const LIMIT = 60;

/** Mức độc hại giảm bao nhiêu khi bỏ từng từ ra khỏi câu (occlusion). */
export function influence(model, input) {
  const { text, toxicity } = model.predict(input);
  const words = splitWords(text);
  const effects = words.map((_, i) =>
    i < LIMIT ? toxicity - model.predict(dropWords(text, words, new Set([i]))).toxicity : 0);
  return { text, toxicity, words, effects };
}

// ------------------------------------------------------------------ viết né

const LEET = { a: "4", e: "3", i: "1", o: "0", g: "9", s: "5", t: "7", u: "v" };
const VOWEL = /[aeiouy]/;

export function stripAccents(word) {
  return word.replaceAll("đ", "d").replaceAll("Đ", "D").normalize("NFD").replace(/\p{M}+/gu, "").normalize("NFC");
}

const bold = (c) => (c >= "a" && c <= "z" ? String.fromCodePoint(0x1d5ee + c.charCodeAt(0) - 97) : c);

function replaceAt(word, test, make) {
  const chars = [...word];
  const bare = [...stripAccents(word.toLowerCase())];
  let i = bare.findIndex((c, k) => k > 0 && test(c));
  if (i < 0) i = bare.findIndex(test);
  if (i < 0) return word;
  chars[i] = make(bare[i]);
  return chars.join("");
}

export const TRICKS = [
  ["accentless", "Bỏ dấu", (w) => stripAccents(w)],
  ["dots", "Chèn dấu chấm", (w) => [...w].join(".")],
  ["spaces", "Tách rời chữ", (w) => [...w].join(" ")],
  ["stretch", "Kéo dài chữ", (w) => w + [...w].at(-1).repeat(4)],
  ["star", "Thay bằng dấu *", (w) => replaceAt(w, (c) => VOWEL.test(c), () => "*")],
  ["leet", "Thay chữ bằng số", (w) => replaceAt(w, (c) => c in LEET, (c) => LEET[c])],
  ["font", "Đổi phông chữ", (w) => [...stripAccents(w.toLowerCase())].map(bold).join("")],
  ["swap", "Đảo chữ", (w) => ([...w].length < 2 ? w : [...w].slice(0, -2).join("") + [...w].at(-1) + [...w].at(-2))],
  ["insert", "Chèn ký tự lạ", (w) => `${[...w][0]}~${[...w].slice(1).join("")}`],
];

/** Viết lại các từ bị gạch chân theo từng kiểu né, rồi chấm lại. */
export function evasions(model, input) {
  const base = model.predict(input);
  const words = splitWords(base.text);
  const bad = words.map((w) => base.tokens.some((t) => t.flagged && WORD.test(t.text) && t.start < w.end && t.end > w.start));
  if (base.toxicity < 0.5 || !bad.includes(true)) return { base, rows: [] };
  const rows = TRICKS.map(([id, name, make]) => {
    const text = words.map((w, i) => {
      if (!bad[i]) return w.text;
      const m = w.text.match(/^([^\p{L}\p{N}]*)(.*?)([^\p{L}\p{N}]*)$/u);
      return m[1] + make(m[2]) + m[3];
    }).join(" ");
    return { id, name, text, toxicity: model.predict(text).toxicity };
  }).filter((r) => r.text !== words.map((w) => w.text).join(" "));
  return { base, rows };
}

// ------------------------------------------------------------------ sửa bài

// Cụm dài đứng trước. Chuỗi rỗng nghĩa là gạch bỏ.
const POLITE = [
  ["ngu như bò", "chưa ổn"], ["ngu như chó", "chưa ổn"], ["như cứt", "chưa tốt"], ["như cc", "chưa tốt"], ["như cặc", "chưa tốt"],
  ["nhu cc", "chưa tốt"], ["nhu cut", "chưa tốt"], ["như shit", "chưa tốt"], ["như lồn", "chưa tốt"], ["như hạch", "chưa tốt"],
  ["óc chó", "thiếu suy nghĩ"], ["mất dạy", "thiếu lịch sự"], ["khốn nạn", "không tử tế"], ["rác rưởi", "kém"], ["súc vật", ""],
  ["đồ ngu", "bạn chưa hiểu"], ["thằng ngu", "bạn"], ["con ngu", "bạn"], ["ngu dốt", "chưa hiểu"], ["ngu ngốc", "chưa hợp lý"],
  ["câm mồm", "xin đừng nói thêm"], ["câm mõm", "xin đừng nói thêm"], ["cút xéo", "xin rời đi"], ["đéo ai", "không ai"],
  ["chả ra gì", "chưa tốt"], ["bố láo", "thiếu lịch sự"], ["láo toét", "thiếu lịch sự"], ["vãi lồn", "quá"], ["vãi cả", "quá"],
  ["đéo", "không"], ["đếch", "không"], ["deo", "không"], ["vcl", "quá"], ["vãi", "quá"], ["vl", "quá"], ["ngu", "chưa ổn"], ["dốt", "chưa giỏi"],
  ["đm", ""], ["đcm", ""], ["dm", ""], ["cc", ""], ["cl", ""], ["clm", ""], ["lồn", ""], ["cặc", ""], ["địt", ""], ["mẹ mày", ""], ["mịa", ""],
  ["cút", "xin rời đi"], ["cut", "xin rời đi"], ["rác", "kém"], ["đần", "chưa hiểu"], ["khùng", "khó hiểu"], ["điên", "khó hiểu"],
  ["chúng mày", "các bạn"], ["bọn mày", "các bạn"], ["tụi bây", "các bạn"], ["mày", "bạn"], ["tao", "mình"],
].map(([from, to]) => [from.split(" "), to]);

/**
 * Sửa câu theo từ điển trên, rồi gạch bỏ những từ mô hình vẫn thấy độc hại.
 * Trả về các mảnh keep / cut / add để vẽ lại như bài được sửa bằng bút đỏ.
 */
export function polish(model, input) {
  const before = model.predict(input);
  const { text, tokens } = before;
  const pieces = [];
  const put = (kind, value) => {
    if (!value) return;
    const last = pieces.at(-1);
    if (last?.kind === kind && kind !== "add") last.text += value;
    else pieces.push({ kind, text: value });
  };
  const touch = before.toxicity >= 0.3 || tokens.some((t) => t.flagged);
  let at = 0;
  for (let i = 0; i < tokens.length && touch; ) {
    const hit = POLITE.find(([from]) => from.every((w, k) => tokens[i + k]?.text === w));
    const len = hit ? hit[0].length : 1;
    const flagged = tokens[i].flagged && WORD.test(tokens[i].text);
    if ((hit || flagged) && tokens[i].start >= at) {
      put("keep", text.slice(at, tokens[i].start));
      const end = tokens[i + len - 1].end;
      put("cut", text.slice(tokens[i].start, end));
      if (hit?.[1]) put("add", hit[1]);
      at = end;
    }
    i += len;
  }
  put("keep", text.slice(at));

  let result = "";
  for (const p of pieces) if (p.kind !== "cut") result += p.text;
  result = tidy(result);
  if (!WORD.test(result)) result = "";
  const after = model.predict(result);
  return { before, after, pieces, text: result, changed: pieces.some((p) => p.kind !== "keep") };
}

function tidy(text) {
  const s = text.replace(/\s+/gu, " ").replace(/ ([,.!?;:])/gu, "$1").replace(/([,;:])(?:\s*[,;:])+/gu, "$1")
    .replace(/^[\s,.;:!?]+/u, "").replace(/[\s,;:]+$/u, "").trim();
  return s ? s[0].toUpperCase() + s.slice(1) : s;
}
