# -*- coding: utf-8 -*-
"""Convert the report to PDF with Aspose and print the bottom of text per page."""

import sys
from pathlib import Path

import aspose.words as aw
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
src = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "report" / "潘佳威_121052024042_期末小组报告.docx")

fs = aw.fonts.FontSettings.default_instance
fs.set_fonts_folder("/System/Library/Fonts/Supplemental", True)
fs.set_fonts_folder("/System/Library/Fonts", True)
tbl = fs.substitution_settings.table_substitution
tbl.add_substitutes("宋体", ["Songti SC"])
tbl.add_substitutes("黑体", ["Heiti SC"])
tbl.add_substitutes("仿宋", ["STFangsong", "FangSong"])

doc = aw.Document(src)
pdf_path = "/tmp/_report_measure.pdf"
doc.save(pdf_path, aw.SaveFormat.PDF)
pdf = pymupdf.open(pdf_path)
print("pages", pdf.page_count)
for i, pg in enumerate(pdf):
    blocks = [b for b in pg.get_text("blocks")
              if "Evaluation" not in b[4] and "Aspose" not in b[4] and "Evaluation Only" not in b[4]]
    bottom = max((b[3] for b in blocks), default=0) / 72.0
    print(f"page {i + 1}: bottom {bottom:.2f} in")
