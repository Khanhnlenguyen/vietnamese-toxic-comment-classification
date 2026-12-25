"""Gói tiện ích phải đủ tệp và dùng đúng mô hình của trang web."""

from __future__ import annotations

import importlib.util
import json
import re

from vitoxic.config import ROOT

spec = importlib.util.spec_from_file_location("ext", ROOT / "scripts" / "build_extension.py")
ext = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ext)


def test_every_referenced_file_is_packed():
    files = ext.files()
    manifest = json.loads(files["manifest.json"].read_text(encoding="utf-8"))
    needed = {manifest["background"]["service_worker"], manifest["action"]["default_popup"]}
    needed |= set(manifest["icons"].values())
    for script in manifest["content_scripts"]:
        needed |= {*script["js"], *script["css"]}
    background = files["background.js"].read_text(encoding="utf-8")
    needed |= set(re.findall(r'getURL\("([^"]+)"\)', background))
    needed |= {m.removeprefix("./") for m in re.findall(r'from "([^"]+)"', background)}
    popup = files["popup.html"].read_text(encoding="utf-8")
    needed |= set(re.findall(r'(?:src|href)="([^"]+)"', popup))
    assert needed <= set(files)


def test_model_is_shared_with_the_site():
    assert ext.files()["model/model.bin"] == ROOT / "web" / "model" / "model.bin"


def test_service_worker_caches_existing_files():
    sw = (ROOT / "web" / "sw.js").read_text(encoding="utf-8")
    names = re.search(r"\.\.\.\[([^\]]+)\]\.map\(\(f\)", sw).group(1)
    scripts = {f"{n}.js" for n in re.findall(r'"([^"]+)"', names)}
    assert scripts == {p.name for p in (ROOT / "web" / "js").glob("*.js")}
