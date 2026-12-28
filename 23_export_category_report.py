"""HTML から共有用の PDF と、ページごとの画像を作る。

使い方: uv run --with pymupdf 23_export_category_report.py <Edge か Chrome の実行ファイル> <作業用フォルダ>
"""

import pathlib
import subprocess
import sys

import pymupdf

base = pathlib.Path("category_results").resolve()
out = base / "images"
out.mkdir(exist_ok=True)
pdf = base / "category_report.pdf"
subprocess.run(
    [
        sys.argv[1],
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--user-data-dir={sys.argv[2]}",
        "--virtual-time-budget=8000",
        f"--print-to-pdf={pdf}",
        (base / "category_report.html").as_uri(),
    ],
    check=True,
    capture_output=True,
    timeout=50,
)
doc = pymupdf.open(stream=pdf.read_bytes())
for old in out.glob("*.png"):
    old.unlink()
NAMES = (
    "区分",
    "判定の分布",
    "話題の量",
    "推薦との結び付き",
    "長く遊んだ人",
    "タイトルごと_否定",
    "タイトルごと_肯定",
    "注意",
)
for (i, page), name in zip(enumerate(doc, 1), NAMES, strict=True):
    # 縦に長いページへ 1 項目ずつ印刷してあるので、中身の下端で切る
    bottom = max(b[3] for b in page.get_text("blocks")) + 30
    page.set_cropbox(pymupdf.Rect(0, 0, page.rect.width, min(bottom, page.rect.height)))
    page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).save(out / f"{i:02}_{name}.png")
    print(i, page.rect, page.get_text()[:40].replace("\n", " "))
doc.save(pdf, garbage=4, deflate=True)
