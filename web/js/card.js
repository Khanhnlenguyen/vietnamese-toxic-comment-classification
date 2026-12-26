// Vẽ phiếu chấm thành ảnh PNG 1200 x 630 để tải về hoặc chia sẻ.
import { grid, share } from "./dots.js";
import { NAME, ORDER, pct } from "./ui.js";

const wrap = (g, text, width, max) => {
  const lines = [];
  let line = "";
  for (const word of text.split(/\s+/)) {
    const next = line ? `${line} ${word}` : word;
    if (g.measureText(next).width <= width) line = next;
    else {
      if (line) lines.push(line);
      line = word;
      while (g.measureText(line).width > width) line = line.slice(0, -1);
    }
  }
  if (line) lines.push(line);
  if (lines.length > max) {
    lines.length = max;
    lines[max - 1] = `${lines[max - 1].slice(0, -2)}…`;
  }
  return lines;
};

export async function card({ masked, score, remark, label, probabilities }) {
  const [W, H] = [1200, 630];
  const canvas = Object.assign(document.createElement("canvas"), { width: W, height: H });
  const g = canvas.getContext("2d");
  const css = getComputedStyle(document.documentElement);
  const c = (name) => css.getPropertyValue(`--${name}`).trim();
  const font = (weight, size) => (g.font = `${weight} ${size}px Signika`);
  await Promise.all([400, 600, 700].map((w) => document.fonts.load(`${w} 24px Signika`, "Chấm bình luận ăâđêôơư")));

  const wash = (color, alpha) => ((g.globalAlpha = alpha), (g.fillStyle = color), g.fillRect(0, 0, W, H), (g.globalAlpha = 1));
  wash(c("page"), 1);
  wash(c(label), 0.15);
  g.textAlign = "center";
  g.globalAlpha = 0.24;
  g.fillStyle = c(label);
  font(700, 290);
  g.letterSpacing = "-12px";
  g.fillText(NAME[label], W / 2, 462);
  g.letterSpacing = "0px";
  g.globalAlpha = 1;
  g.textAlign = "left";

  g.fillStyle = c("text");
  font(600, 40);
  wrap(g, masked, 830, 3).forEach((line, i) => g.fillText(line, 56, 86 + i * 52));
  g.textAlign = "right";
  font(700, 118);
  g.fillText(score, W - 56, 134);
  font(400, 23);
  g.fillText("điểm văn minh trên 10", W - 56, 190);
  g.textAlign = "left";
  g.fillStyle = c("text");

  // Một trăm chấm, xếp như trên trang.
  const [X, wide, base] = [56, W - 112, 520];
  const { pitch, at } = grid(wide, base);
  share(probabilities).forEach((n, bin) => {
    const name = ORDER[bin];
    g.fillStyle = c(name);
    for (let k = 0; k < n; k++) {
      const [x, y] = at(bin, k);
      g.beginPath();
      g.arc(X + x, y, pitch * 0.44, 0, 7);
      g.fill();
    }
    const left = X + at(bin, 0)[0] - pitch / 2;
    g.fillRect(left, base + 4, pitch * 10, 4);
    g.fillStyle = c("text");
    font(name === label ? 700 : 400, 24);
    g.fillText(NAME[name], left, base + 38);
    g.textAlign = "right";
    g.fillText(pct(probabilities[name]), left + pitch * 10, base + 38);
    g.textAlign = "left";
  });
  font(400, 21);
  g.fillText(wrap(g, remark, 560, 1)[0], 56, H - 24);
  g.textAlign = "right";
  g.fillText("khanhnlenguyen.github.io/vietnamese-toxic-comment-classification", W - 56, H - 24);
  return new Promise((ok) => canvas.toBlob(ok, "image/png"));
}
