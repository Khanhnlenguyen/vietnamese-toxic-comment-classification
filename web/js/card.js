// Vẽ phiếu chấm thành ảnh PNG 1200 x 630 để tải về hoặc chia sẻ.
import { NAME } from "./ui.js";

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

export async function card({ masked, score, remark, label, stamp }) {
  const [W, H] = [1200, 630];
  const canvas = Object.assign(document.createElement("canvas"), { width: W, height: H });
  const g = canvas.getContext("2d");
  const css = getComputedStyle(document.documentElement);
  const c = (name) => css.getPropertyValue(`--${name}`).trim();
  await Promise.all(["300 40px 'Playwrite VN'", "400 24px 'Be Vietnam Pro'", "600 24px 'Be Vietnam Pro'"].map((f) => document.fonts.load(f, "Chấm bình luận ăâđêôơư")));

  g.fillStyle = c("paper");
  g.fillRect(0, 0, W, H);
  for (const [step, color] of [[12, "ly"], [48, "ly-major"]]) {
    g.fillStyle = c(color);
    for (let x = 0; x < W; x += step) g.fillRect(x, 190, 1, H - 270);
    for (let y = 190; y <= H - 80; y += step) g.fillRect(0, y, W, 1);
  }
  g.fillStyle = c("ly-major");
  g.fillRect(270, 0, 1, 190);
  g.fillStyle = c("margin-line");
  g.fillRect(90, 190, 2, H - 270);

  g.fillStyle = c("muted");
  g.font = "400 22px 'Be Vietnam Pro'";
  g.fillText("Điểm văn minh", 44, 44);
  g.fillText("Lời phê", 304, 44);
  g.fillStyle = c("pen");
  g.font = "300 70px 'Playwrite VN'";
  g.fillText(score, 44, 150);
  g.font = "300 32px 'Playwrite VN'";
  wrap(g, remark, stamp ? 610 : 840, 2).forEach((line, i) => g.fillText(line, 304, 98 + i * 58));
  g.fillStyle = c("ink");
  g.font = "300 38px 'Playwrite VN'";
  wrap(g, masked, W - 170, 5).forEach((line, i) => g.fillText(line, 116, 272 + i * 62));

  if (stamp) {
    const svg = stamp.cloneNode(true);
    const [, , w, hh] = svg.getAttribute("viewBox").split(" ").map(Number);
    svg.setAttribute("xmlns", "http://www.w3.org/2000/svg");
    svg.setAttribute("width", w * 2);
    svg.setAttribute("height", hh * 2);
    const pen = c("pen");
    for (const e of svg.querySelectorAll("rect")) e.setAttribute("style", `fill:none;stroke:${pen}`);
    for (const e of svg.querySelectorAll(".petal")) e.setAttribute("style", `fill:${pen};stroke:${c("paper")};stroke-width:2`);
    for (const e of svg.querySelectorAll(".heart")) e.setAttribute("style", "fill:#ffc93c");
    svg.querySelector("text").remove();
    const image = new Image();
    image.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(new XMLSerializer().serializeToString(svg))}`;
    await image.decode();
    const bad = stamp.classList.contains("bad");
    g.save();
    g.translate(1050, 96);
    g.rotate(bad ? -0.1 : 0.07);
    const k = bad ? 1.15 : 1.25;
    g.drawImage(image, (-w * k) / 2, (-hh * k) / 2, w * k, hh * k);
    g.fillStyle = pen;
    g.textAlign = "center";
    g.font = `400 ${bad ? 21 : 20}px 'Playwrite VN'`;
    g.fillText(bad ? "Mời phụ huynh" : "Bé ngoan", 0, bad ? 9 : 64);
    g.restore();
  }

  g.fillStyle = c("paper");
  g.fillRect(0, H - 80, W, 80);
  g.fillStyle = c("ly-major");
  g.fillRect(0, H - 80, W, 1);
  g.fillStyle = c("text");
  g.font = "600 24px 'Be Vietnam Pro'";
  g.fillText(`Nhãn: ${NAME[label]}`, 44, H - 32);
  g.fillStyle = c("muted");
  g.font = "400 22px 'Be Vietnam Pro'";
  g.textAlign = "right";
  g.fillText("khanhnlenguyen.github.io/vietnamese-toxic-comment-classification", W - 44, H - 32);
  return new Promise((ok) => canvas.toBlob(ok, "image/png"));
}
