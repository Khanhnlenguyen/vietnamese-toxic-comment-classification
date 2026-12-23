// Đọc và ghi CSV tối giản: có dấu ngoặc kép, xuống dòng trong ô, BOM.
export function parseCSV(text) {
  const rows = [[]];
  let cell = "";
  let quoted = false;
  const src = text.replace(/^\ufeff/, "");
  const sep = (src.split("\n", 1)[0].match(/;/g)?.length ?? 0) > (src.split("\n", 1)[0].match(/,/g)?.length ?? 0) ? ";" : ",";
  for (let i = 0; i < src.length; i++) {
    const c = src[i];
    if (quoted) {
      if (c !== '"') cell += c;
      else if (src[i + 1] === '"') (cell += '"'), i++;
      else quoted = false;
    } else if (c === '"' && cell === "") quoted = true;
    else if (c === sep) rows.at(-1).push(cell), (cell = "");
    else if (c === "\n") rows.at(-1).push(cell.replace(/\r$/, "")), (cell = ""), rows.push([]);
    else cell += c;
  }
  rows.at(-1).push(cell);
  return rows.filter((r) => r.some((c) => c.trim() !== ""));
}

/** Lấy danh sách bình luận từ nội dung tệp. */
export function commentsFrom(text, isCSV) {
  if (!isCSV) return text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const [head = [], ...body] = parseCSV(text);
  const names = head.map((c) => c.trim().toLowerCase());
  const at = names.findIndex((n) => ["text", "comment", "content", "binh_luan", "bình luận"].includes(n));
  const rows = at < 0 ? [head, ...body] : body;
  return rows.map((r) => (r[Math.max(at, 0)] ?? "").trim()).filter(Boolean);
}

export function toCSV(rows) {
  // Ô bắt đầu bằng = + - @ có thể bị Excel hiểu thành công thức, nên thêm dấu nháy đơn.
  const safe = (v) => (typeof v === "string" && /^[=+\-@\t]/.test(v) ? `'${v}` : String(v));
  return "\ufeff" + rows.map((r) => r.map((v) => `"${safe(v).replaceAll('"', '""')}"`).join(",")).join("\r\n");
}
