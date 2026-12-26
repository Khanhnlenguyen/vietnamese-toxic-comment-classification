import { NAME, ORDER, h, hint, legend, num, pct, s, table } from "./ui.js";

const by = (id) => document.getElementById(id);

/** Khung vẽ chấm theo hàng: mỗi hàng có tên ở trên và một trục ngang dùng chung. */
function dotRows({ rows, min, max, ticks, fmt, draw, label }) {
  const narrow = innerWidth < 760;
  const [W, left, right] = narrow ? [340, 8, 42] : [800, 290, 52];
  const rowH = narrow ? 58 : 48;
  const H = rows.length * rowH + 34;
  const x = (v) => left + ((v - min) / (max - min)) * (W - left - right);
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "group", "aria-label": label });
  for (const t of ticks) {
    svg.append(s("line", { x1: x(t), x2: x(t), y1: 0, y2: H - 28, stroke: "var(--line)" }));
    svg.append(s("text", { x: x(t), y: H - 8, "text-anchor": "middle", class: "m" }, fmt(t)));
  }
  rows.forEach((row, i) => {
    const y = i * rowH + (narrow ? 38 : rowH / 2);
    svg.append(narrow
      ? s("text", { x: left, y: y - 17, class: row.strong ? "b" : "" }, row.name)
      : s("text", { x: left - 24, y: y + 5, "text-anchor": "end", class: row.strong ? "b" : "" }, row.name));
    draw(svg, row, y, x);
  });
  return svg;
}

const circle = (x, y, color, text) =>
  hint(s("circle", { cx: x, cy: y, r: 9, class: "mark", fill: `var(--${color})`, stroke: "var(--paper)", "stroke-width": 2 }), text);

// ------------------------------------------------------------------ rò rỉ dữ liệu

export function auditChart(audit) {
  const rows = [];
  for (const [model, p] of Object.entries(audit.impact)) {
    rows.push({ name: `${model}, trung bình bốn nhãn`, a: p.course.f1_macro, b: p.correct.f1_macro });
    rows.push({ name: `${model}, riêng nhãn thù ghét`, a: p.course.f1.hate_speech, b: p.correct.f1.hate_speech });
  }
  const svg = dotRows({
    rows, min: 0.2, max: 0.9, ticks: [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], fmt: (v) => num(v, 1),
    label: "F1 trước và sau khi chia tập đúng cách",
    draw(g, r, y, x) {
      g.append(s("line", { x1: x(r.b), x2: x(r.a), y1: y, y2: y, stroke: "var(--before)", "stroke-width": 2 }));
      g.append(circle(x(r.a), y, "before", `${r.name}\nChia sau khi tăng cường: ${num(r.a, 3)}`));
      g.append(circle(x(r.b), y, "ink", `${r.name}\nChia trước khi tăng cường: ${num(r.b, 3)}`));
      g.append(s("text", { x: x(r.b) - 16, y: y + 5, "text-anchor": "end", class: "b" }, num(r.b, 2)));
      g.append(s("text", { x: x(r.a) + 16, y: y + 5, class: "m" }, num(r.a, 2)));
    },
  });
  by("audit-chart").replaceChildren(
    legend([["before", "Cách chia đã nộp (tăng cường rồi mới chia)"], ["ink", "Cách chia đúng (chia rồi mới tăng cường)"]]),
    svg,
    h("figcaption", {}, "Điểm F1, cao hơn là tốt hơn. Cùng mô hình, cùng cách tiền xử lý, chỉ đổi thứ tự chia tập và tăng cường dữ liệu."),
    table(["Mô hình", "Chia sai", "Chia đúng"], rows.map((r) => [r.name, num(r.a, 3), num(r.b, 3)])),
  );
}

// ------------------------------------------------------------------ so sánh mô hình

const METRICS = {
  test: {
    name: "Test của nhóm (nhãn do LLM gán)",
    text: "F1-macro trên 4.101 bình luận chưa từng thấy, mỗi nhãn có trọng số như nhau; vạch ngang là khoảng tin cậy 95%. Mô hình tuyến tính nhỉnh nhất ở đây; các mạng còn học thêm nhãn người của ViHOS và ViHSD, vốn không phải lúc nào cũng khớp với LLM.",
    get: (m) => [m.test.balanced.f1_macro, m.test.f1_macro_ci95.balanced], min: 0.1, max: 0.7,
  },
  human: {
    name: "500 mẫu do hai thành viên gán",
    text: "Mức đồng thuận với người (Cohen's Kappa trung bình với hai thành viên). Đường đứt là mức hai thành viên đồng thuận với nhau. Các mô hình học máy gần như ngang nhau.",
    get: (m) => [(m.human.kappa_person1 + m.human.kappa_person2) / 2, m.human.kappa_mean_ci95], min: 0, max: 0.6,
    reference: (r) => [r.annotation.kappa.person1_person2, "Giữa hai người"],
  },
  vihos: {
    name: "ViHOS (người gán, mạng xã hội)",
    text: "Khả năng tách câu độc hại khỏi câu thường (AUROC) trên 1.076 câu test, mức đoán mò là 0,5. Các mạng học thêm từ nhãn người bỏ xa mô hình tuyến tính.",
    get: (m) => [m.vihos.auroc, m.vihos.auroc_ci95], min: 0.5, max: 1,
  },
  vihsd: {
    name: "ViHSD (người gán, tỷ lệ tự nhiên)",
    text: "AUROC trên 6.680 bình luận mạng xã hội, trong đó 17% là độc hại, gần với thực tế hơn các bộ khác; mức đoán mò là 0,5. Hàng của hai thầy ở đây chỉ dùng một thầy, vì thầy kia đã học nhiều câu gần trùng với đề này.",
    get: (m) => [m.vihsd.auroc, m.vihsd.auroc_ci95], min: 0.5, max: 1,
  },
  victsd: {
    name: "ViCTSD (người gán, báo điện tử)",
    text: "AUROC trên 10.000 bình luận báo mạng, nguồn không hề xuất hiện khi huấn luyện; mức đoán mò là 0,5. Đây là bài khó nhất: chỉ 3% câu độc hại ở đây có chứa từ trong danh sách cấm.",
    get: (m) => [m.victsd.auroc, m.victsd.auroc_ci95], min: 0.5, max: 1,
  },
};

export function modelChart(results) {
  const select = by("metric");
  select.replaceChildren(...Object.entries(METRICS).map(([k, m]) => h("option", { value: k }, m.name)));
  const draw = () => {
    const metric = METRICS[select.value];
    by("metric-text").textContent = metric.text;
    const rows = Object.entries(results.models).map(([id, m]) => {
      const [v, ci] = metric.get(m);
      return { name: m.name, v, ci, strong: id === "student" };
    });
    const ticks = [];
    for (let t = metric.min; t <= metric.max + 1e-9; t += 0.1) ticks.push(t);
    const ref = metric.reference?.(results);
    const svg = dotRows({
      rows, min: metric.min, max: metric.max, ticks, fmt: (v) => num(v, 1), label: metric.name,
      draw(g, r, y, x) {
        const lo = Math.max(metric.min, r.ci[0]);
        g.append(s("line", { x1: x(lo), x2: x(r.ci[1]), y1: y, y2: y, stroke: "var(--before)", "stroke-width": 2, "stroke-linecap": "round" }));
        g.append(circle(x(r.v), y, r.strong ? "offensive" : "ink", `${r.name}\n${num(r.v, 3)} (95%: ${num(r.ci[0], 3)} đến ${num(r.ci[1], 3)})`));
        g.append(s("text", { x: x(r.ci[1]) + 10, y: y + 5, class: r.strong ? "b" : "" }, num(r.v, 2)));
        if (ref && r === rows[0]) {
          const bottom = y + (rows.length - 0.5) * (innerWidth < 760 ? 58 : 48);
          g.append(s("line", { x1: x(ref[0]), x2: x(ref[0]), y1: 0, y2: bottom, stroke: "var(--muted)", "stroke-width": 1.5, "stroke-dasharray": "6 4" }));
          g.append(s("text", { x: x(ref[0]) + 8, y: 12, class: "m" }, `${ref[1]}: ${num(ref[0], 2)}`));
        }
      },
    });
    by("model-chart").replaceChildren(svg,
      h("figcaption", {}, "Chấm cam là mô hình đang chạy trên trang này."),
      table(["Mô hình", "Điểm", "Cận dưới", "Cận trên"], rows.map((r) => [r.name, num(r.v, 3), num(r.ci[0], 3), num(r.ci[1], 3)])));
  };
  select.addEventListener("change", draw);
  draw();
  return draw;
}

export function confusionChart(results) {
  const select = by("confusion-model");
  select.replaceChildren(...Object.entries(results.models).map(([k, m]) => h("option", { value: k }, m.name)));
  select.value = "student";
  const draw = () => {
    const m = results.models[select.value].test.confusion;
    const ix = ORDER.map((l) => results.annotation.labels.indexOf(l));
    const cells = [h("div.r.h", {}, "Nhãn thật"), ...ORDER.map((l) => h("div.h", {}, NAME[l]))];
    ORDER.forEach((label, a) => {
      const total = m[ix[a]].reduce((x, y) => x + y, 0);
      cells.push(h("div.r", {}, NAME[label]));
      ORDER.forEach((guess, b) => {
        const n = m[ix[a]][ix[b]];
        const share = n / total;
        const strong = share > 0.62 ? "color:var(--paper);font-weight:600" : "";
        cells.push(hint(h("div", { style: `background:rgb(var(--heat) / ${(0.04 + share * 0.96).toFixed(3)});${strong}` }, pct(share)),
          `${NAME[label]} được đoán là ${NAME[guess]}\n${num(n)} trong ${num(total)} câu`));
      });
    });
    by("confusion-chart").replaceChildren(h("div.heat", {}, ...cells));
  };
  select.addEventListener("change", draw);
  draw();
}

// ------------------------------------------------------------------ viết né

export function robustChart(results) {
  const { kinds, models, seen } = results.robustness;
  const rows = kinds.map(([id, name]) => ({ name: seen.includes(id) || id === "none" ? name : `${name} (chưa từng học)`, a: models.keyword[id], b: models.student[id], strong: id === "none" }));
  const svg = dotRows({
    rows, min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], fmt: (v) => pct(v), label: "Tỷ lệ câu độc hại vẫn bị phát hiện khi viết né",
    draw(g, r, y, x) {
      g.append(s("line", { x1: x(r.a), x2: x(r.b), y1: y, y2: y, stroke: "var(--before)", "stroke-width": 2 }));
      g.append(circle(x(r.a), y, "before", `${r.name}\nDanh sách từ cấm: ${pct(r.a)}`));
      g.append(circle(x(r.b), y, "offensive", `${r.name}\nMô hình web: ${pct(r.b)}`));
      g.append(s("text", { x: x(r.b) + (r.b >= r.a ? 16 : -16), y: y + 5, "text-anchor": r.b >= r.a ? "start" : "end", class: "b" }, pct(r.b)));
    },
  });
  by("robust-chart").replaceChildren(
    legend([["before", "Danh sách từ cấm"], ["offensive", "Mô hình đang chạy trên trang này"]]), svg,
    h("figcaption", {}, `Tỷ lệ phát hiện trên ${num(results.robustness.n)} câu độc hại của ViHOS test, sau khi bẻ mọi từ bị đánh dấu theo từng kiểu.`),
    table(["Kiểu viết", "Danh sách từ cấm", "Mô hình web"], rows.map((r) => [r.name, pct(r.a), pct(r.b)])));
}

// ------------------------------------------------------------------ dữ liệu

function stack(counts, total, thin) {
  return h(`div.stack${thin ? ".thin" : ""}`, {}, ...ORDER.filter((l) => counts[l]).map((l) => {
    const share = counts[l] / total;
    const text = !thin && share > (innerWidth < 760 ? 0.32 : 0.09) ? pct(share) : "";
    return hint(h(`span${l === "hate_speech" || l === "spam" ? "" : ".on-light"}`, { style: `flex:${share} 1 0;background:var(--${l})` }, text),
      `${NAME[l]}\n${num(counts[l])} câu, ${pct(share, 1)}`);
  }));
}

export function humanChart(results) {
  const { labels } = results.annotation;
  const lines = h("div.lines");
  for (const [key, who] of [["llm_vs_person1", "Người thứ nhất gán lại"], ["llm_vs_person2", "Người thứ hai gán lại"]]) {
    lines.append(h("div.group", {}, who));
    for (const label of ORDER) {
      const row = results.annotation[key][labels.indexOf(label)];
      const counts = Object.fromEntries(labels.map((l, i) => [l, row[i]]));
      lines.append(h("span", {}, `LLM: ${NAME[label]}`), stack(counts, row.reduce((a, b) => a + b, 0)),
        h("span.num", {}, `${row[labels.indexOf(label)]}/125 khớp`));
    }
  }
  const head = ["LLM gán", ...ORDER.map((l) => NAME[l])];
  const rows = (key) => ORDER.map((l) => [NAME[l], ...ORDER.map((g) => num(results.annotation[key][labels.indexOf(l)][labels.indexOf(g)]))]);
  by("human-chart").replaceChildren(legend(ORDER.map((l) => [l, NAME[l]])), lines,
    h("figcaption", {}, "Mỗi hàng là 125 câu được LLM gán cùng một nhãn, chia theo nhãn mà người gán lại."),
    table(head, [...rows("llm_vs_person1"), ...rows("llm_vs_person2")], "Xem dạng bảng (bốn hàng đầu: người thứ nhất, bốn hàng sau: người thứ hai)"));
}

export function sourceChart(data) {
  const lines = h("div.lines");
  for (const r of data.sources) lines.append(h("span", {}, r.name), stack(r.counts, r.total, true), h("span.num", {}, num(r.total)));
  by("source-text").textContent = `${num(data.total)} bình luận có nhãn, từ 11 ứng dụng trên Google Play và 10 video YouTube. Ứng dụng học tiếng nhận nhiều lời khen, còn Grab, Zalo và Shopee nhận nhiều lời nặng. Số bên phải là số bình luận.`;
  by("source-chart").replaceChildren(legend(ORDER.map((l) => [l, NAME[l]])), lines,
    table(["Nguồn", ...ORDER.map((l) => NAME[l]), "Tổng"], data.sources.map((r) => [r.name, ...ORDER.map((l) => num(r.counts[l])), num(r.total)])));
}

export function termsList(data) {
  const box = by("terms");
  const button = by("reveal");
  const draw = (open) => box.replaceChildren(...ORDER.map((l) =>
    h("div", {}, h("h4", {}, h("span.dot", { style: `background:var(--${l})` }), NAME[l]),
      h("ol", {}, ...data.terms[l].map((t) => h("li", { style: `--c:var(--${l});--z:${(t.z / Math.max(...data.terms[l].map((x) => x.z))) ** 1.6}` }, open || !t.rude ? t.term : t.masked))))));
  button.addEventListener("click", () => {
    const open = button.getAttribute("aria-pressed") !== "true";
    button.setAttribute("aria-pressed", open);
    button.textContent = open ? "Che lại từ tục" : "Hiện từ bị che";
    draw(open);
  });
  draw(false);
}
