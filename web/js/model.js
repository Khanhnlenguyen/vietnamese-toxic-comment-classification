// ViToxicCNN chạy hoàn toàn trong trình duyệt (hoặc Node), không cần thư viện.
// Đọc cùng tệp model.json + model.bin với vitoxic/inference.py; luật tiền xử lý
// cũng nằm trong model.json nên hai bên không thể lệch nhau.

export const LABELS = ["clean", "offensive", "hate_speech", "spam"];
const MAX_TOKENS = 400;
const encoder = new TextEncoder();

export function fnv1a(text) {
  let h = 0x811c9dc5;
  for (const b of encoder.encode(text)) h = Math.imul(h ^ b, 0x01000193) >>> 0;
  return h;
}

/** Chữ thường của một ký tự; phông chữ kiểu (𝗻𝗴𝘂, ⓝⓖⓤ, ｎｇｕ) được đưa về chữ gốc. */
function fold(ch) {
  if (ch > "\u2000") {
    const plain = ch.normalize("NFKC");
    if (/^[\p{L}\p{N}]+$/u.test(plain)) ch = plain;
  }
  return ch.toLowerCase();
}

export class ToxicClassifier {
  constructor(meta, buffer) {
    this.meta = meta;
    this.buffer = buffer;
    this.vocab = new Map(meta.vocab.map((w, i) => [w, i]));
    this.rules = meta.rules.map(([p, r]) => [new RegExp(p, "gu"), r]);
    this.tokenPattern = new RegExp(meta.token, "gu");
    this.dim = meta.config.dim;
    this.rule = meta.span_rule;
    this.cache = new Map();
    this.t = {};
    for (const s of meta.tensors) {
      const size = s.shape.reduce((a, b) => a * b, 1);
      this.t[s.name] =
        s.dtype === "float32"
          ? { shape: s.shape, data: new Float32Array(buffer, s.offset, size) }
          : {
              shape: s.shape,
              q: new Int8Array(buffer, s.offset, size),
              scale: new Float32Array(buffer, s.scale_offset, s.shape[0]),
            };
    }
    // Trọng số tích chập được đổi sang thứ tự (k, vào, ra) để vòng lặp trong cùng chạy liền mạch.
    this.layers = ["convs.0", "convs.1", "convs.2", "mix"].map((n) => this.#conv(n));
    this.wide = (meta.config.wide ?? []).map((step, i) => ({ ...this.#conv(`wide.${i}`), step }));
    this.tokenOut = this.#dense("token_out");
    this.classOut = this.#dense("class_out");
  }

  static async load(base = "model/", onProgress) {
    const metaPromise = fetch(new URL("model.json", new URL(base, document.baseURI))).then((r) => check(r).json());
    const response = check(await fetch(new URL("model.bin", new URL(base, document.baseURI))));
    const meta = await metaPromise;
    const total = meta.bytes;
    const reader = response.body.getReader();
    const out = new Uint8Array(total);
    let done = 0;
    for (;;) {
      const { value, done: end } = await reader.read();
      if (end) break;
      out.set(value, done);
      done += value.length;
      onProgress?.(done / total);
    }
    return new ToxicClassifier(meta, out.buffer);
  }

  #conv(name) {
    const { shape, q, scale } = this.t[`${name}.weight`];
    const [out, inp, k] = shape;
    const w = new Float32Array(out * inp * k);
    for (let o = 0; o < out; o++)
      for (let i = 0; i < inp; i++)
        for (let j = 0; j < k; j++)
          w[(j * inp + i) * out + o] = q[(o * inp + i) * k + j] * scale[o];
    return { w, bias: this.t[`${name}.bias`].data, out, inp, k };
  }

  #dense(name) {
    const { shape, q, scale } = this.t[`${name}.weight`];
    const [out, inp] = shape;
    const w = new Float32Array(out * inp);
    for (let o = 0; o < out; o++)
      for (let i = 0; i < inp; i++) w[o * inp + i] = q[o * inp + i] * scale[o];
    return { w, bias: this.t[`${name}.bias`].data, out, inp };
  }

  // ---------------------------------------------------------------- tiền xử lý

  /** Tách token đã chuẩn hóa, kèm vị trí [start, end) trong văn bản gốc dạng NFC. */
  tokenize(input) {
    const text = String(input ?? "").normalize("NFC");
    let s = "";
    let from = [];
    let to = [];
    let pos = 0;
    for (const ch of text) {
      const low = fold(ch);
      for (let i = 0; i < low.length; i++) {
        from.push(pos);
        to.push(pos + ch.length);
      }
      s += low;
      pos += ch.length;
    }
    for (const [pattern, replacement] of this.rules) {
      let out = "";
      let nf = [];
      let nt = [];
      let last = 0;
      for (const m of s.matchAll(pattern)) {
        const end = m.index + m[0].length;
        out += s.slice(last, m.index);
        for (let i = last; i < m.index; i++) nf.push(from[i]), nt.push(to[i]);
        const rep = replacement.replaceAll("\\1", () => m[1]);
        out += rep;
        for (let i = 0; i < rep.length; i++) nf.push(from[m.index]), nt.push(to[end - 1]);
        last = end;
      }
      if (last) {
        out += s.slice(last);
        for (let i = last; i < s.length; i++) nf.push(from[i]), nt.push(to[i]);
        [s, from, to] = [out, nf, nt];
      }
    }
    const tokens = [];
    for (const m of s.matchAll(this.tokenPattern))
      tokens.push({ text: m[0], start: from[m.index], end: to[m.index + m[0].length - 1] });
    return { text, tokens };
  }

  subwordIds(token) {
    const buckets = this.meta.config.buckets;
    if (token.length > 1 && token[0] === "<") return [fnv1a(token) % buckets];
    const s = ["^", ...[...token].slice(0, 24), "$"];
    const ids = new Set();
    for (const n of this.meta.ngrams)
      for (let i = 0; i + n <= s.length; i++) ids.add(fnv1a(s.slice(i, i + n).join("")) % buckets);
    return [...ids];
  }

  // ---------------------------------------------------------------- mạng nơ-ron

  #embed(token) {
    let v = this.cache.get(token);
    if (v) return v;
    const d = this.dim;
    v = new Float32Array(d);
    const add = (tensor, row, factor) => {
      const f = tensor.scale[row] * factor;
      for (let i = 0, p = row * d; i < d; i++, p++) v[i] += tensor.q[p] * f;
    };
    add(this.t.word, this.vocab.get(token) ?? 1, 1);
    const ids = this.subwordIds(token);
    for (const id of ids) add(this.t.sub, id, 1 / ids.length);
    if (this.cache.size < 20000) this.cache.set(token, v);
    return v;
  }

  #applyConv({ w, bias, out, inp, k, step = 1 }, x, n) {
    const y = new Float32Array(n * out);
    const half = k >> 1;
    for (let p = 0; p < n; p++) {
      const row = p * out;
      for (let o = 0; o < out; o++) y[row + o] = bias[o];
      for (let j = 0; j < k; j++) {
        const src = p + (j - half) * step;
        if (src < 0 || src >= n) continue;
        for (let i = 0; i < inp; i++) {
          const v = x[src * inp + i];
          if (v === 0) continue;
          const base = (j * inp + i) * out;
          for (let o = 0; o < out; o++) y[row + o] += v * w[base + o];
        }
      }
      for (let o = 0; o < out; o++) if (y[row + o] < 0) y[row + o] = 0;
    }
    return y;
  }

  forward(tokens) {
    const n = Math.min(tokens.length, MAX_TOKENS);
    const x = new Float32Array(n * this.dim);
    for (let p = 0; p < n; p++) x.set(this.#embed(tokens[p]), p * this.dim);
    const parts = this.layers.slice(0, 3).map((l) => this.#applyConv(l, x, n));
    const h = this.layers[0].out;
    const cat = new Float32Array(n * 3 * h);
    for (let p = 0; p < n; p++)
      parts.forEach((y, i) => cat.set(y.subarray(p * h, (p + 1) * h), (p * 3 + i) * h));
    const top = this.layers[3].out;
    const z = this.#applyConv(this.layers[3], cat, n);
    for (const layer of this.wide) {
      const y = this.#applyConv(layer, z, n);
      for (let i = 0; i < z.length; i++) z[i] += y[i];
    }

    const spans = new Float32Array(n);
    const pooled = new Float32Array(2 * top + 1).fill(-Infinity, 0, top);
    let peak = -Infinity;
    for (let p = 0; p < n; p++) {
      let s = this.tokenOut.bias[0];
      for (let o = 0; o < top; o++) {
        const v = z[p * top + o];
        s += v * this.tokenOut.w[o];
        if (v > pooled[o]) pooled[o] = v;
        pooled[top + o] += v / n;
      }
      spans[p] = s;
      if (s > peak) peak = s;
    }
    pooled[2 * top] = sigmoid(peak);
    const { w, bias, out, inp } = this.classOut;
    const logits = new Float32Array(out);
    for (let o = 0; o < out; o++) {
      let s = bias[o];
      for (let i = 0; i < inp; i++) s += w[o * inp + i] * pooled[i];
      logits[o] = s;
    }
    return { logits, spans, pooled, states: z, width: top };
  }

  // ---------------------------------------------------------------- giao diện

  predict(input) {
    const { text, tokens } = this.tokenize(input);
    let probs = [1, 0, 0, 0];
    let features = null;
    if (tokens.length) {
      const { logits, spans, pooled } = this.forward(tokens.map((t) => t.text));
      features = pooled;
      const m = Math.max(...logits);
      const e = Array.from(logits, (v) => Math.exp(v - m));
      const sum = e.reduce((a, b) => a + b, 0);
      probs = e.map((v) => v / sum);
      tokens.forEach((t, i) => (t.toxicity = i < spans.length ? sigmoid(spans[i]) : 0));
    }
    const best = probs.indexOf(Math.max(...probs));
    // Che từ rất độc hại, hoặc từ đáng ngờ khi cả câu cũng độc hại.
    const { low, high, gate } = this.rule;
    const limit = probs[1] + probs[2] >= gate ? Math.min(low, high) : high;
    for (const t of tokens) t.flagged = t.toxicity >= limit;
    return {
      text,
      label: LABELS[best],
      probabilities: Object.fromEntries(LABELS.map((l, i) => [l, probs[i]])),
      toxicity: probs[1] + probs[2],
      features,
      tokens,
      masked: maskSpans(text, tokens.filter((t) => t.flagged)),
    };
  }
}

export function maskSpans(text, spans) {
  let out = "";
  let last = 0;
  for (const { start, end } of spans) {
    if (start < last) continue; // nhiều token cùng trỏ về một đoạn gốc
    const chars = [...text.slice(start, end)];
    const letters = chars.flatMap((c, i) => (/[\p{L}\p{N}]/u.test(c) ? [i] : []));
    for (const i of letters.length > 1 ? letters.slice(1) : letters) chars[i] = "*";
    out += text.slice(last, start) + chars.join("");
    last = end;
  }
  return out + text.slice(last);
}

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

function check(response) {
  if (!response.ok) throw new Error(`Không tải được mô hình (${response.status})`);
  return response;
}
