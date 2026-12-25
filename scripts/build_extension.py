"""Đóng gói tiện ích trình duyệt cùng mô hình thành ``web/cham-binh-luan-extension.zip``.

Chỉ dùng thư viện chuẩn, để Netlify chạy được ngay ở bước build. ``--dir`` xuất ra thư mục thay vì
tệp zip, dùng khi phát triển với "Tải tiện ích đã giải nén".
"""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web" / "cham-binh-luan-extension.zip"
FOLDER = "cham-binh-luan"


def files() -> dict[str, Path]:
    """Đường dẫn trong gói -> tệp nguồn. Mô hình và model.js lấy thẳng từ trang web."""
    source = ROOT / "extension"
    out = {p.relative_to(source).as_posix(): p for p in source.rglob("*") if p.is_file()}
    out["lib/model.js"] = ROOT / "web" / "js" / "model.js"
    for name in ("model.json", "model.bin"):
        out[f"model/{name}"] = ROOT / "web" / "model" / name
    return dict(sorted(out.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path)
    args = ap.parse_args()
    if args.dir:
        for name, path in files().items():
            (args.dir / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, args.dir / name)
        print(f"Đã xuất ra {args.dir}")
        return
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for name, path in files().items():
            info = zipfile.ZipInfo(f"{FOLDER}/{name}", (2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, path.read_bytes())
    print(f"{OUT.relative_to(ROOT)}: {OUT.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
