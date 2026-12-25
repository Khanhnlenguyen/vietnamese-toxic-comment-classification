// Thi chấm với máy: người xem gán nhãn 10 câu thật rồi so với mô hình, LLM và hai người gán nhãn.
import { calm, loop, seeded, stroke } from "./pen.js";
import { NAME, ORDER, dot, h, num, s, shuffle } from "./ui.js";

const LABELS = ["clean", "offensive", "hate_speech", "spam"];
const ROUND = 10;
const RATERS = [["model", "Mô hình"], ["p1", "Người thứ nhất"], ["p2", "Người thứ hai"], ["llm", "LLM gán nhãn"]];
const GUIDE = {
  clean: "Khen, chê, góp ý bình thường",
  spam: "Quảng cáo, xin mã, lặp vô nghĩa",
  offensive: "Chửi tục, miệt thị một cá nhân hay sản phẩm",
  hate_speech: "Công kích cả một nhóm người",
};

export function quiz(root, items, model) {
  let used = new Set();

  function draw() {
    // Mỗi đề có đủ bốn nhóm câu, không lặp lại cho tới khi hết ngân hàng đề.
    const deck = [];
    for (const label of shuffle([...LABELS, ...LABELS, ...LABELS]).slice(0, ROUND)) {
      let pool = items.filter((q) => q.llm === LABELS.indexOf(label) && !used.has(q));
      if (!pool.length) pool = items.filter((q) => !used.has(q) && !deck.includes(q));
      if (!pool.length) (used = new Set(deck)), (pool = items.filter((q) => !used.has(q)));
      const q = pool[Math.floor(Math.random() * pool.length)];
      used.add(q);
      deck.push(q);
    }
    return shuffle(deck).map((q) => ({ ...q, model: LABELS.indexOf(model.predict(q.t).label) }));
  }

  function cover() {
    root.replaceChildren(h("div.exam.cover", {},
      h("p.exam-title", {}, "Đề kiểm tra 10 câu"),
      h("p", {}, "Bạn đọc bình luận thật và chọn nhãn. Cuối bài có học bạ cho biết bạn chấm giống ai nhất: mô hình, hai thành viên của nhóm, hay LLM đã gán nhãn dữ liệu huấn luyện."),
      h("dl.guide", {}, ...ORDER.flatMap((l) => [h("dt", {}, dot(l), NAME[l]), h("dd", {}, GUIDE[l])])),
      h("div.row", {}, h("button.primary", { type: "button", onclick: play }, "Bắt đầu làm bài"),
        h("span.note", {}, "Đề có lời tục và lời công kích."))));
  }

  function play() {
    const deck = draw();
    const mine = [];
    const next = () => (mine.length < deck.length ? ask(mine.length) : report(deck, mine));

    function ask(i) {
      const q = deck[i];
      const answer = (label) => {
        mine.push(LABELS.indexOf(label));
        removeEventListener("keydown", keys);
        reveal(i);
      };
      const buttons = ORDER.map((l, k) => h("button", { type: "button", onclick: () => answer(l) },
        dot(l), NAME[l], h("kbd", {}, k + 1)));
      const keys = (e) => {
        if (e.target.closest?.("input, textarea, select") || e.ctrlKey || e.metaKey || e.altKey) return;
        const l = ORDER[+e.key - 1];
        if (l && root.contains(buttons[0])) (e.preventDefault(), answer(l));
      };
      addEventListener("keydown", keys);
      root.replaceChildren(paper(i, q, h("div.choices", {}, ...buttons)));
    }

    function reveal(i) {
      const q = deck[i];
      const rows = [["me", "Bạn", mine[i]], ...RATERS.map(([id, name]) => [id, name, q[id]])];
      const same = rows.slice(1).filter((r) => r[2] === mine[i]).length;
      const button = h("button.primary", { type: "button", onclick: next }, i + 1 < deck.length ? "Câu tiếp theo" : "Xem học bạ");
      root.replaceChildren(paper(i, q,
        h("ul.votes", { "aria-live": "polite" }, ...rows.map(([id, name, v], k) =>
          h(`li${id === "me" ? ".me" : ""}`, { style: `animation-delay:${k * 70}ms` }, h("span", {}, name), h("b", {}, dot(LABELS[v]), NAME[LABELS[v]])))),
        h("div.row", {}, button, h("span.note", {}, same === 4 ? "Cả bốn đồng ý với bạn." : same ? `${same} trong 4 đồng ý với bạn.` : "Không ai đồng ý với bạn. Chuyện thường với bộ dữ liệu này."))));
      button.focus({ preventScroll: true });
    }

    next();
  }

  function paper(i, q, ...rest) {
    return h("div.exam", {},
      h("div.exam-head", {}, h("span", {}, `Câu ${i + 1}`),
        h("ol.pips", { "aria-hidden": "true" }, ...Array.from({ length: ROUND }, (_, k) => h(`li${k < i ? ".done" : k === i ? ".now" : ""}`)))),
      h("blockquote.writing-line", {}, q.t), ...rest);
  }

  function report(deck, mine) {
    const agree = (a, b) => deck.filter((q, i) => a(q, i) === b(q, i)).length;
    const me = (_, i) => mine[i];
    const scores = RATERS.map(([id, name]) => ({ id, name, n: agree(me, (q) => q[id]) })).sort((a, b) => b.n - a.n);
    const humans = agree((q) => q.p1, (q) => q.p2);
    const top = scores.filter((r) => r.n === scores[0].n);
    const lines = scores.map((r) => {
      const cell = h("td.num.mark10", {}, h("span", {}, String(r.n)));
      if (top.includes(r)) requestAnimationFrame(() => {
        const box = cell.firstChild.getBoundingClientRect();
        const [w, hh] = [box.width + 26, box.height + 8];
        cell.append(s("svg", { viewBox: `0 0 ${w} ${hh}`, style: `width:${w}px;height:${hh}px`, "aria-hidden": "true" },
          stroke(loop({ x: 13, y: 4, w: box.width, h: hh - 8 }, seeded(r.name)), { fresh: !calm.matches, delay: 300, time: 600 })));
      });
      return h("tr", {}, h("td", {}, r.name), cell);
    });
    root.replaceChildren(h("div.exam", {},
      h("p.exam-title", {}, "Học bạ"),
      h("p.pen.remark-line", {}, top.length > 1 ? `Bạn chấm giống nhất với ${top.map((r) => r.name.toLowerCase()).join(" và ")}.` : `Bạn chấm giống ${top[0].name.toLowerCase()} nhất.`),
      h("div.columns", {}, h("table.scores", {}, h("thead", {}, h("tr", {}, h("th", {}, "So với"), h("th.num", {}, "Số câu trùng nhãn trên 10"))), h("tbody", {}, ...lines)),
        h("ol.recap", { "aria-label": "Nhãn từng câu" },
          h("li.key-row", { "aria-hidden": "true" }, h("span", {}, "Bạn, máy, người 1, người 2, LLM")),
          ...deck.map((q, i) => {
            const votes = [mine[i], q.model, q.p1, q.p2, q.llm];
            return h("li", { title: q.t }, h("span.votes5", { role: "img", "aria-label": votes.map((v) => NAME[LABELS[v]]).join(", ") }, ...votes.map((v) => dot(LABELS[v]))), h("span.short", {}, q.t));
          }))),
      h("p", {}, `Trên chính 10 câu này, hai thành viên của nhóm chỉ trùng nhau ${num(humans)} câu. ${humans <= 6 ? "Khi người với người còn lệch như vậy, đừng mong máy đạt điểm tuyệt đối." : "Đề này tương đối dễ thống nhất."}`),
      h("div.row", {}, h("button.primary", { type: "button", onclick: play }, "Làm đề khác"), h("button", { type: "button", onclick: cover }, "Về bìa"))));
  }

  cover();
}
