// Một trăm chấm, mỗi chấm là 1% xác suất. Đổi câu thì chấm nhảy sang cột của nhãn mới.
import { ORDER } from "./ui.js";

const TOTAL = 100;
const GRAVITY = 2600; // px/s²

/** Chia đúng 100 chấm theo xác suất, phần lẻ lớn nhất được làm tròn lên trước. */
export function share(probabilities) {
  const exact = ORDER.map((l) => probabilities[l] * TOTAL);
  const counts = exact.map(Math.floor);
  const left = TOTAL - counts.reduce((a, b) => a + b, 0);
  exact.map((v, i) => [v - counts[i], i]).sort((a, b) => b[0] - a[0]).slice(0, left).forEach(([, i]) => counts[i]++);
  return counts;
}

/** Vị trí ô thứ ``k`` trong cột ``bin`` của một khung rộng ``width``, cao ``height``. */
export function grid(width, height) {
  const narrow = width < 700;
  const cols = narrow ? 5 : 10;
  const gap = narrow ? 16 : 48;
  const lane = (width - gap * 3) / 4;
  const pitch = lane / cols;
  return { pitch, at: (bin, k) => [bin * (lane + gap) + ((k % cols) + 0.5) * pitch, height - (Math.floor(k / cols) + 0.5) * pitch - 2] };
}

export function pile(canvas, calm) {
  const g = canvas.getContext("2d");
  const bodies = Array.from({ length: TOTAL }, () => ({ bin: -1, slot: 0, x: 0, y: 0, vx: 0, vy: 0, dx: 0, dy: 0, ux: 0, uy: 0, wait: 0, fly: 0, hue: 0, bounce: 0 }));
  let [W, H, spots, colors] = [0, 0, null, []];
  let pointer = null;
  let last = 0;
  let raf = 0;

  function layout() {
    const r = canvas.getBoundingClientRect();
    if (!r.width) return;
    [W, H] = [r.width, r.height];
    const k = Math.min(devicePixelRatio || 1, 2);
    [canvas.width, canvas.height] = [W * k, H * k];
    g.setTransform(k, 0, 0, k, 0, 0);
    spots = grid(W, H);
    const css = getComputedStyle(document.documentElement);
    colors = ORDER.map((l) => css.getPropertyValue(`--${l}`).trim());
    for (const b of bodies) if (b.bin >= 0) ([b.x, b.y] = spots.at(b.bin, b.slot)), (b.fly = b.wait = b.vx = b.vy = 0);
    wake();
  }

  /** Ném một chấm theo đường parabol để rơi đúng vào ô của nó sau ``time`` giây. */
  function launch(b, time, wait) {
    const [tx, ty] = spots.at(b.bin, b.slot);
    Object.assign(b, { tx, ty, fly: time, wait, bounce: 1, vx: (tx - b.x) / time, vy: (ty - b.y - (GRAVITY * time * time) / 2) / time });
  }

  function set(probabilities, rain) {
    if (!spots) return;
    const counts = share(probabilities);
    if (rain || bodies[0].bin < 0) {
      const slots = counts.flatMap((n, bin) => Array.from({ length: n }, (_, slot) => ({ bin, slot })));
      // Hàng dưới rơi trước để chồng chấm đầy dần từ đáy.
      slots.sort((a, b) => spots.at(b.bin, b.slot)[1] - spots.at(a.bin, a.slot)[1] || Math.random() - 0.5);
      slots.forEach((slot, i) => {
        const b = Object.assign(bodies[i], slot, { hue: slot.bin, dx: 0, dy: 0 });
        [b.x, b.y] = [W * (0.04 + Math.random() * 0.62), -20];
        launch(b, 0.62 + Math.random() * 0.12, i * 0.008);
      });
    } else {
      const spare = counts.flatMap((n, bin) => bodies.filter((b) => b.bin === bin && b.slot >= n)).sort((a, b) => b.slot - a.slot);
      let order = 0;
      counts.forEach((n, bin) => {
        for (let slot = bodies.filter((b) => b.bin === bin && b.slot < n).length; slot < n; slot++) {
          const b = Object.assign(spare.pop(), { bin, slot });
          launch(b, 0.62 + Math.random() * 0.2, Math.min(0.5, order++ * 0.014));
        }
      });
    }
    if (calm.matches) for (const b of bodies) ([b.x, b.y] = spots.at(b.bin, b.slot)), (b.fly = b.wait = 0), (b.hue = b.bin);
    wake();
  }

  function step(dt) {
    let moving = false;
    for (const b of bodies) {
      if (b.bin < 0) continue;
      if (b.wait > 0) {
        b.wait -= dt;
        moving = true;
      } else if (b.fly > 0) {
        moving = true;
        b.fly -= dt;
        b.x += b.vx * dt;
        b.y += b.vy * dt + (GRAVITY * dt * dt) / 2;
        b.vy += GRAVITY * dt;
        if (b.vy > 0) b.hue = b.bin;
        if (b.fly <= 0) {
          [b.x, b.y, b.hue] = [b.tx, b.ty, b.bin];
          const up = b.bounce-- > 0 ? Math.min(230, b.vy * 0.2) : 0;
          if (up > 40) Object.assign(b, { vx: 0, vy: -up, fly: (2 * up) / GRAVITY });
        }
      }
      // Con trỏ đẩy chấm ra, lò xo kéo về.
      let [fx, fy] = [-190 * b.dx - 17 * b.ux, -190 * b.dy - 17 * b.uy];
      if (pointer) {
        const [ax, ay] = [b.x + b.dx - pointer[0], b.y + b.dy - pointer[1]];
        const d = Math.hypot(ax, ay) || 1;
        if (d < 74) (fx += (ax / d) * (74 - d) * 130), (fy += (ay / d) * (74 - d) * 130);
      }
      b.ux += fx * dt;
      b.uy += fy * dt;
      b.dx += b.ux * dt;
      b.dy += b.uy * dt;
      if (Math.abs(b.dx) + Math.abs(b.dy) + Math.abs(b.ux) + Math.abs(b.uy) > 0.2) moving = true;
      else b.dx = b.dy = b.ux = b.uy = 0;
    }
    return moving;
  }

  function frame(now) {
    raf = 0;
    const moving = step(Math.min(0.032, (now - last) / 1000));
    last = now;
    g.clearRect(0, 0, W, H);
    for (const b of bodies) {
      if (b.bin < 0 || b.wait > 0 && b.y < 0) continue;
      g.fillStyle = colors[b.hue];
      g.beginPath();
      g.arc(b.x + b.dx, b.y + b.dy, spots.pitch * 0.44, 0, 7);
      g.fill();
    }
    if (moving || pointer) raf = requestAnimationFrame(frame);
  }
  function wake() {
    if (raf) return;
    last = performance.now();
    raf = requestAnimationFrame(frame);
  }

  canvas.addEventListener("pointermove", (e) => {
    if (calm.matches || e.pointerType === "touch") return;
    const r = canvas.getBoundingClientRect();
    pointer = [e.clientX - r.left, e.clientY - r.top];
    wake();
  });
  canvas.addEventListener("pointerleave", () => (pointer = null));
  layout();
  new ResizeObserver(layout).observe(canvas);
  new MutationObserver(layout).observe(document.documentElement, { attributeFilter: ["data-theme"] });
  return { set, clear: () => (bodies.forEach((b) => (b.bin = -1)), wake()) };
}
