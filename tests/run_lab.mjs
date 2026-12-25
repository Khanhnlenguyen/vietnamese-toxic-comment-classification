// node tests/run_lab.mjs <thư mục mô hình> < danh_sách.json  ->  kết quả ba phép thử của trang web
import { readFileSync } from "node:fs";
import { evasions, influence, polish } from "../web/js/lab.js";
import { ToxicClassifier } from "../web/js/model.js";

const [dir] = process.argv.slice(2);
const bin = readFileSync(`${dir}/model.bin`);
const meta = JSON.parse(readFileSync(`${dir}/model.json`, "utf8"));
const model = new ToxicClassifier(meta, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
const texts = JSON.parse(readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(texts.map((t) => {
  const { words, effects } = influence(model, t);
  const { rows } = evasions(model, t);
  const { pieces, text, before, after, changed } = polish(model, t);
  return { words: words.map((w) => w.text), effects, rows, pieces, text, changed, before: before.toxicity, after: after.toxicity };
})));
