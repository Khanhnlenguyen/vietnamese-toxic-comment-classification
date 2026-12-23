// node tests/run_model.mjs <thư mục mô hình> < danh_sách.json  ->  kết quả dạng JSON
import { readFileSync } from "node:fs";
import { ToxicClassifier } from "../web/js/model.js";

const [dir] = process.argv.slice(2);
const bin = readFileSync(`${dir}/model.bin`);
const meta = JSON.parse(readFileSync(`${dir}/model.json`, "utf8"));
const buffer = bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength);
const model = new ToxicClassifier(meta, buffer);
const texts = JSON.parse(readFileSync(0, "utf8"));
process.stdout.write(JSON.stringify(texts.map((t) => model.predict(t))));
