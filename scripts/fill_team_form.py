"""Fill the course team-division form while keeping the original template layout."""

from __future__ import annotations

from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt

ROOT = Path(__file__).resolve().parents[2]          # .../期末小组作业
SRC = ROOT / "成员分工与小组自评表.docx"
OUT = ROOT / "movielens-sequential-recommendation" / "report" / "潘佳威_121052024042_成员分工与小组自评表.docx"

LEADER = "潘佳威"
CLASS_NAME = "软件工程2班"
MEMBERS = [
    ("121052024042", "潘佳威", "组长：项目统筹与架构设计；数据划分、共享候选集与评测协议；侧信息融合与GAN序列增强实验；报告统稿；GitHub开源整理", "10"),
    ("121052024061", "吴香炬", "1D-CNN模型实现与超参数调整；训练日志与实验记录整理；报告模型方法章节撰写", "10"),
    ("121052024055", "周志泽", "LSTM模型实现；序列样本构造与负采样；模型对比与消融实验数据整理", "10"),
    ("121052024054", "陈龙坤", "MLP基线与Popularity基线实现；AUC/MAP@10/NDCG@10指标实现与Bootstrap检验；结果表核对", "10"),
    ("121052024044", "陈孝游", "数据探索与长尾分析；GAN生成器训练与质量诊断；论文图表制作", "10"),
    ("121052024065", "刘广", "文献调研与引用核对；Jupyter Notebook整理；报告排版与文字校对", "10"),
]


def set_run(run, size=11.0, bold=False):
    run.font.name = "FangSong"
    run.font.size = Pt(size)
    run.font.bold = bold
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        from docx.oxml import OxmlElement
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), "FangSong")
    rfonts.set(qn("w:hAnsi"), "FangSong")
    rfonts.set(qn("w:eastAsia"), "仿宋")
    rfonts.set(qn("w:hint"), "eastAsia")


def fill_cell(cell, text: str, center: bool = False):
    p = cell.paragraphs[0]
    for r in list(p.runs):
        r._element.getparent().remove(r._element)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
    set_run(p.add_run(text), size=10.5)


def main():
    d = docx.Document(str(SRC))
    for p in d.paragraphs:
        if p.text.startswith("组长姓名："):
            for r in list(p.runs):
                r._element.getparent().remove(r._element)
            set_run(p.add_run("组长姓名：" + LEADER), 11)
        elif p.text.strip().startswith("班级："):
            for r in list(p.runs):
                r._element.getparent().remove(r._element)
            set_run(p.add_run("班级：" + CLASS_NAME), 11)

    table = d.tables[0]
    for i, row in enumerate(MEMBERS, start=1):
        cells = table.rows[i].cells
        fill_cell(cells[0], row[0], center=True)
        fill_cell(cells[1], row[1], center=True)
        fill_cell(cells[2], row[2], center=False)
        fill_cell(cells[3], row[3], center=True)

    # Remove unused blank rows (keep header + 6 members).
    for row in list(table.rows)[len(MEMBERS) + 1:]:
        tr = row._tr
        tr.getparent().remove(tr)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.save(str(OUT))
    print("saved", OUT)


if __name__ == "__main__":
    main()
